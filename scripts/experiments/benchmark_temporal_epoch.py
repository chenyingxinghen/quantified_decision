"""2014 fold, real every4 blocks. Independent performance archives only."""
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
import torch
from scripts.experiments import train_market_frequency as ref
from core.eval.temporal_fast import CountedMarketBuffer, market_counts, measure_buffered
from core.eval.fold_archive import file_sha, write_json


def clock():
    torch.cuda.synchronize()
    return perf_counter()


def main():
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    device = torch.device('cuda')
    folder = ref.OUT.parent/'temporal_perf_v1'/'epoch_2014'
    folder.mkdir(exist_ok=False)
    start = clock()
    cal = pd.Index(ref.trading_calendar()); cal = cal[cal <= '2014-12-31']
    signal, label = ref.split_boundary(cal, 2014)
    cols = ref.feature_columns()
    raw = [ref.load_annual_panel(cal, y, cols) for y in range(2010, 2015)]
    limits = [p.days_through(signal) for p in raw[:-1]]
    norms = ref.fit_annual_norms(raw[:-1], limits)
    limits.append(len(raw[-1].raw.parts))
    panels = [ref.TrainingPanel(p, norms['rank'].transform(p.raw.rank[:p.rows_through(n)]), n)
              for p, n in zip(raw, limits)]
    labels = []
    for i, p in enumerate(panels):
        cut = label if i < 4 else raw[-1].quote_end
        e, _ = ref.load_mature_energy(p, cut)
        path, market, _ = ref.load_path_targets(p, cal, cut)
        labels.append((e/.05, path, market))
    loaded = clock()
    banks = [ref.HistoryBank(p, norms, device) for p in panels]
    targets = [tuple(torch.as_tensor(t, dtype=torch.float32, device=device) for t in group) for group in labels]
    ready = clock()
    counts = [market_counts(t[2]) for t in targets]
    report = dict(load=loaded-start, bank_and_transfer=ready-loaded, count_setup=clock()-ready,
                  sources={str(p):file_sha(p) for p in [Path(__file__), Path(ref.__file__), ref.cfg.ROOT/'core/eval/temporal_fast.py']}, runs=[])
    work = [(i, ds) for i, p in enumerate(panels[:-1]) for ds in p.blocks()]
    report['blocks'] = len(work)
    print(report, flush=True)

    def run(fast, name, warm=False):
        model = ref.make_temporal_model('temporal_multi', 7).to(device).train()
        buf = (CountedMarketBuffer if fast else ref.MarketGradientBuffer)(model)
        opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001, fused=True)
        rng = np.random.default_rng(7)
        order = rng.permutation(len(work))
        if warm:
            order = order[:8]
        trace = []
        t0 = clock()
        for pos, j in enumerate(order, 1):
            i, ds = work[j]; p = panels[i]; bank = banks[i]; rs = p.rows(ds)
            e, path, market = targets[i]
            de = torch.isfinite(e[rs]).sum()
            dp = torch.isfinite(path[rs]-market[bank.day[rs]]).sum()
            opt.zero_grad(set_to_none=True)
            for d in range(ds.start, ds.stop):
                one = slice(d, d+1); rr = p.rows(one)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    out = model.block_outputs(torch.as_tensor(p.rank[rr], device=device), *bank.inputs(one, rr))
                if fast:
                    buf.accumulate_counted(out['market'], market[one], counts[i][d])
                else:
                    buf.accumulate(out['market'], market[one])
                loss = ref._term(out['score'], e[rr], de)+.2*ref._term(out['residual'], path[rr]-market[one], dp)
                if not torch.isfinite(loss): raise ValueError('nonfinite objective')
                loss.backward()
            if fast: buf.check_block()
            if pos%4 == 0 or pos == len(order): buf.flush()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5, foreach=True)
            opt.step()
            if warm:
                trace.append(torch.nn.utils.parameters_to_vector(model.parameters()).detach().cpu())
        if warm: return torch.stack(trace)
        t1 = clock()
        ck = folder/f'{name}.pt'
        torch.save(dict(state_dict={k:v.cpu() for k,v in model.state_dict().items()},
                        norms={k:v.to_dict() for k,v in norms.items()}, optimizer=opt.state_dict(),
                        rng=rng.bit_generator.state, epoch=1, seed=7, frequency=4, sources=report['sources']), ck.with_suffix('.partial'))
        ck.with_suffix('.partial').rename(ck)
        write_json(ck.with_suffix('.json'), {'sha': file_sha(ck)})
        t2 = clock()
        measure = measure_buffered if fast else ref.measure
        measure(model, panels[3], banks[3], targets[3], device, np.unique(np.linspace(0, panels[3].days-12, 32, dtype=int)))
        t3 = clock()
        metrics = measure(model, panels[4], banks[4], targets[4], device, range(panels[4].days))
        end = clock()
        row = dict(name=name, train=t1-t0, archive=t2-t1, recent=t3-t2, validation=end-t3, total=end-t0, metrics=metrics)
        report['runs'].append(row); print(row, flush=True)
        write_json(folder/'profile.json', report)

    baseline = run(False, '', True)
    for fast in [False, True]:
        report['fast_delta' if fast else 'replay_delta'] = (baseline-run(fast, '', True)).abs().amax(1).tolist()
    for name in ['ref1', 'fast1', 'fast2', 'ref2']:
        run(name.startswith('fast'), name)


if __name__ == '__main__':
    main()
