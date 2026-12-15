"""Frozen calibration plus four-target residual, development replay only."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch
import pyarrow as pa
from config.research import DIAGNOSTIC_SEEDS, KEY
from core.eval.fold_archive import file_sha, read_json, write_json
from core.eval.four_target_returns import evaluate
from core.models.calibration_residual import STRENGTHS, fit_calibration, calibrated_score, compose, choose
from core.models.four_target_fusion import fit_scale, fusion_inputs, fit_fusion, score_parts
from scripts.experiments.fit_four_target_fusion import ROOT, OUT as SOURCE, FIT_END, get_signals, read_bars, training_target

OUT = ROOT/'calibration_residual_v1'


def main():
    if (OUT/'summary.json').exists():
        summary = read_json(OUT/'summary.json')
        for name, digest in summary['files'].items():
            if file_sha(OUT/name) != digest:
                raise ValueError(f'archive changed: {name}')
        print('Verified', OUT/'summary.json', flush=True)
        return
    # Check every prior experiment archive without changing it.
    comparisons = {}
    for name in ('readout_v1', 'residual_fine_v1', 'rank_anchor_v1'):
        archive = ROOT/name
        record = read_json(archive/'summary.json')
        for path, digest in record['files'].items():
            if file_sha(archive/path) != digest:
                raise ValueError(f'prior archive changed: {name}/{path}')
        comparisons[name] = dict(summary_sha256=file_sha(archive/'summary.json'), results=record)
    contract = read_json(SOURCE/'protocol.json')['execution']
    OUT.mkdir(exist_ok=False)
    code = [Path(__file__), Path(__file__).parents[2]/'core/models/calibration_residual.py',
            Path(__file__).parents[2]/'core/models/four_target_fusion.py',
            Path(__file__).parents[2]/'core/eval/four_target_returns.py']
    write_json(OUT/'protocol.json', dict(strengths=STRENGTHS, seeds=list(DIAGNOSTIC_SEEDS),
        calibration='20 fixed percentile bins; count-weighted increasing isotonic; linear interpolation; endpoint clipping; +1e-8*p',
        target='R10 daily excess / .05; mature quotes through 2023-06-30 only',
        residual='fit_fusion(y-calibrated); additive + interaction is entire residual',
        selection='2023H2 mean seed net return, ties smaller; write choice before 2024',
        zero='original rank exactly', scope='adaptive development, not independent OOS', execution=contract,
        code_sha256={str(p): file_sha(p) for p in code}))
    write_json(OUT/'comparisons.json', comparisons)
    torch.set_num_threads(3)
    pa.set_cpu_count(4)
    pa.set_io_thread_count(2)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    fitted, results, bindings = {}, {}, {}
    for year, window in ((2023, 'tune_2023H2'), (2024, 'replay_2024')):
        if year == 2024 and not (OUT/'choice.json').is_file():
            raise ValueError('choice must precede replay')
        bars = read_bars(year)
        metrics = {str(s): {} for s in STRENGTHS}
        for seed in DIAGNOSTIC_SEEDS:
            print(window, seed, 'loading frozen signals', flush=True)
            frame, binding = get_signals(year, seed, device)
            bindings[f'{year}_s{seed}'] = binding
            percentile = frame.groupby('date', sort=False)['rank'].rank(method='average', pct=True).to_numpy()
            if year == 2023:
                mask = frame.date.le(FIT_END).to_numpy()
                train = frame.loc[mask].reset_index(drop=True)
                y = training_target(train[KEY], bars, FIT_END)
                cal = fit_calibration(percentile[mask], y)
                base = calibrated_score(percentile[mask], cal)
                scale = fit_scale(train)
                model, history = fit_fusion(fusion_inputs(train, scale), y-base, train.date, seed, device)
                folder = OUT/f's{seed}'
                folder.mkdir()
                torch.save(model.state_dict(), folder/'residual.pt')
                write_json(folder/'fit.json', dict(calibration=cal, scale=scale, history=history,
                    mature_rows=int(np.isfinite(y).sum()), fit_start=str(train.date.min()), fit_end=FIT_END,
                    native_binding=binding, weight_sha256=file_sha(folder/'residual.pt')))
                fitted[seed] = model, scale, cal
                frame, percentile = frame.loc[~mask].reset_index(drop=True), percentile[~mask]
                subset = bars.loc[bars.date.gt(FIT_END)]
            else:
                model, scale, cal = fitted[seed]
                subset = bars
            main, cross = score_parts(model, fusion_inputs(frame, scale), device)
            residual = main.astype(float)+cross.astype(float)
            folder = OUT/f's{seed}'/window
            folder.mkdir()
            frame[KEY].assign(rank_only=frame['rank'].to_numpy(), percentile=percentile,
                calibrated=calibrated_score(percentile, cal), residual=residual).to_parquet(folder/'scores.parquet', index=False)
            for strength in STRENGTHS:
                scores = compose(frame['rank'], percentile, residual, cal, strength)
                values, daily, trades = evaluate(subset, sorted(subset.date.unique()), frame[KEY], scores, contract)
                daily.to_parquet(folder/f'{strength}_daily.parquet', index=False)
                trades.to_parquet(folder/f'{strength}_trades.parquet', index=False)
                metrics[str(strength)][str(seed)] = values
                print(window, seed, strength, values, flush=True)
        results[window] = metrics
        if year == 2023:
            write_json(OUT/'choice.json', dict(strength=choose(metrics), tune=metrics))
            print('FROZEN', read_json(OUT/'choice.json')['strength'], flush=True)
    files = {p.relative_to(OUT).as_posix(): file_sha(p) for p in OUT.rglob('*') if p.is_file()}
    write_json(OUT/'summary.json', dict(selected=read_json(OUT/'choice.json')['strength'], results=results,
        native_bindings=bindings, files=files))
    print('Completed', OUT/'summary.json', flush=True)

if __name__ == '__main__':
    main()
