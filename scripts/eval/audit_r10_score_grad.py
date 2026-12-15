"""Read-only replay of the last K20H5 epoch. Store descent signals before clipping."""
import gc
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
import torch
from core.eval.fold_archive import exclusive_run, file_sha, read_json, write_json
from scripts.eval import audit_r10_tail_refs as refs
from scripts.experiments import train_r10_settled as train

rep, f, combo, head = train.rep, train.f, train.combo, train.head
OUT = refs.ROOT/'r10_score_grad_v1'
PLAN = rep.cfg.ROOT/'docs/当前工作计划/R10极端波动股可学习性与梯度诊断.md'


def descent(score, energy, den, rows, pairs, targets, days):
    # Differentiate independent score leaves to avoid intervening in the training graph.
    x = score.detach().float().requires_grad_()
    def signal(loss):
        return -1e6 * torch.autograd.grad(loss, x)[0]
    a,b,s,w = pairs
    weight = f.RECIPE['pair_weight']
    k = weight * (1-combo.SHARE)
    e = signal(f._term(x,energy,den))
    p = signal(k*f.pair_term(x,rows,pairs))
    h = signal(weight*combo.SHARE*head.head_loss(x,rows,targets,days))
    uniform = signal(k*f.pair_term(x,rows,(a,b,s,np.ones_like(w))))
    return torch.stack([x.detach(),energy,e,p,h,uniform],1)


def replay(fold, data, folder, seed, meta, fixed=False):
    digest = file_sha(folder/'binding.json')
    def load(e):
        return rep.restore(rep.checkpoint(folder,combo.ARM,seed,e),digest)
    init, final = load(7),load(8)
    run = f.base.Run('fixed',seed,False)
    run.model = f.ref.trial.Context('live').cuda()
    run.model.load_state_dict((final if fixed else init)['state_dict'])
    run.opt = torch.optim.AdamW(run.model.parameters(),lr=.001,weight_decay=.0001,fused=True)
    run.opt.load_state_dict(init['optimizer'])
    rng = np.random.default_rng()
    run.rng.bit_generator.state, rng.bit_generator.state = init['rng'],init['pair_rng']
    run.model.train()
    totals = np.zeros(4,dtype=np.int64)
    buffers = [np.empty((len(y),7),dtype=np.float32) for y,*_ in data]
    for j in run.rng.permutation(len(fold.work)):
        i, ds = fold.work[j]
        panel, bank = fold.panels[i], fold.banks[i]
        energy, path, market = fold.targets[i]
        y, ids, focus, targets = data[i]
        pairs, counts = f.make_pairs(y, ids[ds], focus, rng)
        totals += counts
        rows = panel.rows(ds)
        den = [torch.isfinite(x).sum() for x in (energy[rows], path[rows]-market[bank.day[rows]], market[ds])]
        run.opt.zero_grad(set_to_none=True)
        losses, stats = [], []
        for d in range(ds.start, ds.stop, 2):
            one = slice(d, min(d+2, ds.stop))
            rr = panel.rows(one)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = run.model.block_outputs(torch.as_tensor(panel.rank[rr], device='cuda'), *bank.inputs(one, rr))
            rank = combo.mix_loss(out['score'], rr, pairs, targets[one], ds.stop - ds.start)
            loss = (f._term(out['score'], energy[rr], den[0])
                    + .2 * f._term(out['residual'], path[rr]-market[bank.day[rr]], den[1])
                    + .2 * f._term(out['market'], market[one], den[2]) + f.RECIPE['pair_weight'] * rank)
            losses.append(loss.detach())
            if not fixed:
                loss.backward()
            g = descent(out['score'],energy[rr],den[0],rr,pairs,targets[one],ds.stop-ds.start)
            delta = path[rr,9]-market[bank.day[rr],9]-out['residual'].detach()[:,9].float()
            stats.append(torch.cat((g, (.4e6*delta.nan_to_num()/den[1].clamp_min(1))[:,None]),1))
        if not fixed and not torch.isfinite(torch.cat((torch.stack(losses), run.model.clip()))).all():
            raise ValueError('nonfinite objective/gradient')
        if not fixed:
            run.opt.step()
        buffers[i][rows] = torch.cat(stats).cpu().numpy()
    if totals.tolist()!=final['counts'] or final['rng']!=run.rng.bit_generator.state or final['pair_rng']!=rng.bit_generator.state:
        raise ValueError('draws')
    err = max((v.cpu()-final['state_dict'][k]).abs().max().item() for k,v in run.model.state_dict().items())
    print('epoch replay',fold.year,seed,'max weight error',err,flush=True)
    if fixed and err != 0:
        raise ValueError('replay diverged')
    frames = []
    for b, info in zip(buffers,meta,strict=True):
        rank = pd.Series(b[:,0]).groupby(info.date).rank(ascending=False,method='first')
        keep = (info.extreme | (rank<=5) | info.best | info.worst).to_numpy()
        frame = info.loc[keep].copy()
        frame['pred_rank'] = rank[keep]
        frame[['score','energy','e','k','h','uniform','path10']] = b[keep]
        frames.append(frame)
    df = pd.concat(frames,ignore_index=True)
    df['total'] = df.e+df.k+df.h
    df['group'] = np.select([df.gone,df.y<=-.1,df.y>=.1,df.y.isna()],['delist','loss','gain','missing'],'middle')
    df = df.assign(year=fold.year,seed=seed)
    print(df[df.extreme].groupby('group')[['e','k','h','total','path10']].mean(),flush=True)
    label = 'fixed' if fixed else 'replay'
    df.to_parquet(OUT/f'{label}_{fold.year}_{seed}.parquet',index=False)
    return err


def run(year,bars,tmp):
    folder = refs.panel(year)
    rep.coverage.verify(folder)
    for p,h in read_json(folder/'binding.json')['hashes'].items():
        if file_sha(Path(p)) != h:
            raise ValueError(p)
    print('Preparing',year,flush=True)
    fold = f.base.Fold(year,tmp)
    if file_sha(tmp/'norms.json') != file_sha(folder/'norms.json'):
        raise ValueError('norms')
    cal = pd.Index(rep.trading_calendar())
    cap = cal[cal.searchsorted(f'{year}-01-01')-1]
    audit = read_json(folder/'label_audit.json')
    meta, full = [], []
    for i,p in enumerate(fold.panels[:-1]):
        keys = p.panel.raw.keys.iloc[:len(p.rank)][refs.KEY].reset_index(drop=True)
        lab = train.r10.load_r10(keys,cal,cap)
        if lab.r10_reason.value_counts().to_dict()!=audit[i]['path']['r10_reasons']:
            raise ValueError('label mismatch')
        y,_ = train.replace_endpoint(fold.targets[i],lab)
        ids = [np.flatnonzero(np.isfinite(y[s]))+s.start for s in p.panel.raw.parts[:p.days]]
        full.append((y,ids))
        info = keys.merge(bars[2010+i],on=refs.KEY,how='left',validate='1:1')
        info['extreme'] = info.groupby('date').vol.rank(pct=True).gt(.99)
        info['gone'] = lab.r10_reason.eq('delisted')
        info['y'] = y
        info['best'] = f.attention(y,ids,20)>0
        info['worst'] = f.attention(-y,ids,20)>0
        meta.append(info)
    data = combo.prepare(fold,full)
    return {str(seed):[replay(fold,data,folder,seed,meta,fixed) for fixed in (False,True)] for seed in rep.SEEDS}


if __name__ == '__main__':
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    with exclusive_run(f.ref.LOCK):
        OUT.mkdir(exist_ok=True)
        if (OUT/'complete.json').exists():
            rep.coverage.verify(OUT)
            sys.exit(0)
        raw = refs.volatility()
        bars = {int(y):d for y,d in raw.groupby(raw.date.str[:4])}
        del raw
        results = {}
        for year in (2020,2022):
            with TemporaryDirectory() as tmp:
                results[str(year)] = run(year,bars,Path(tmp))
            gc.collect()
            torch.cuda.empty_cache()
        inputs = [PLAN,Path(__file__),Path(refs.__file__),*(refs.panel(y)/'complete.json' for y in (2020,2022))]
        write_json(OUT/'complete.json',dict(complete=True,max_errors=results,inputs={str(p):file_sha(p) for p in inputs},
                  outputs={p.name:file_sha(p) for p in OUT.glob('*.parquet')}))
