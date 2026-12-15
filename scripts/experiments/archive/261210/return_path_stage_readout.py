"""§40: test the R1-specific effect of replacing the stage 10-day mean with its last valid encoding."""
from __future__ import annotations

import argparse
import gc
import json
import os
from dataclasses import asdict
from pathlib import Path
import shutil
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import psutil
import torch
from torch.nn import functional as F

from config import pipeline as cfg
from core.models.norm import NormStats
from scripts.experiments import return_path_horizon as fit
from scripts.experiments import return_path_sweep as sweep
from scripts.experiments.return_path_controls_data import _load_segment, fold_ranges
from scripts.experiments.return_path_controls_loss import BINS, PAIR_COUNT, _sample_pairs, step
from scripts.experiments.return_path_joint import configure_cuda, optimizer, predict
from scripts.experiments.return_path_joint_archive import features, load_best
from scripts.experiments.return_path_joint_data import DeviceWindow, feature_columns
from scripts.experiments.return_path_joint_full import train_axis
from scripts.experiments.return_path_joint_model import JointRank, historical_readout, masked_mean
from scripts.experiments.return_path_joint_protocol import GRAD_NORM, KEY, LR, PATH_WEIGHT, ROOT, WEIGHT_DECAY, sha256
from scripts.experiments.return_path_metrics import BLOCK_DAYS, BOOT_REPS, BOOT_SEED, block_interval
from scripts.experiments.return_path_sweep_data import DEST as CONTROL
from scripts.experiments.return_path_sweep_data import PROTOCOL as CONTROL_PROTOCOL
from scripts.experiments.return_path_sweep_data import SEEDS, YEARS, common_targets, input_snapshot
from scripts.experiments.return_path_sweep_report import aligned_window, read

DEST = ROOT / 'data/experiments/nn_diagnostics/stage_readout40/attempt01'
FORMAT = 'return_path_stage_latest10_v1'
HORIZONS, SPLITS = (1, 7), ('select', 'test')
STEPS, EPOCHS, MAX_SECONDS = 138, 8, 570
UPDATES = len(HORIZONS) * len(SEEDS) * len(YEARS) * STEPS * EPOCHS
EVAL_SEED, EVAL_DRAWS, SCORE_STD = 42, (9, 10, 11, 12), .10
METRICS = ('hit', 'std_loss', 'std')


def latest_ten(encoded, mask):
    recent = encoded[..., -10:]
    pos = torch.arange(recent.shape[-1], device=recent.device)
    last = torch.where(mask[..., -10:].bool(), pos, -1).amax(dim=-1, keepdim=True)
    index = last.clamp_min(0).expand(-1, recent.shape[1], -1)
    return torch.where(last.squeeze(-1) >= 0, recent.gather(-1, index).squeeze(-1), 0.)


class LatestStageRank(JointRank):
    def forward(self, rank, stage, industry, member, market):
        r = self.rank(rank)
        h = self.stage['conv'](stage.transpose(1, 2))
        mask = stage[..., -1].unsqueeze(1)
        s = self.stage['out'](torch.cat((latest_ten(h, mask), masked_mean(h, mask, 20), masked_mean(h, mask, 40)), dim=1))
        s = s * mask.any(dim=-1)
        stock = torch.cat((r, s), dim=1)
        g = industry.shape[0]
        if g:
            indicator = F.one_hot(member, num_classes=g + 1).to(dtype=stock.dtype)[:, :g]
            peer = (indicator.T @ stock) / indicator.sum(dim=0).clamp_min(1).unsqueeze(1)
            i = historical_readout(self.industry['conv'], industry)
            i = self.industry['out'](torch.cat((i, peer), dim=1))
            i = F.pad(i, (0, 0, 0, 1))[member]
        else:
            i = stock.new_zeros((len(stock), 16))
        m = self.market['conv'](market.T.unsqueeze(0))
        m = 0.5 * (m[..., -20:].mean(dim=-1) + m.mean(dim=-1))
        gate = 1 + 0.1 * torch.tanh(self.market['gate'](m))
        return self.heads(self.fusion(torch.cat((stock, i), dim=1) * gate))


def pair_metrics(scores, left, right, delta):
    w = np.abs(delta)
    margin = np.sign(delta)[:, None] * (scores[left] - scores[right])
    sd = scores.std(axis=0)
    scale = np.divide(SCORE_STD, sd, out=np.zeros_like(sd), where=sd > 0)
    mass = w.sum()
    hit = (w[:, None] * ((margin > 0) + .5 * (margin == 0))).sum(axis=0) / mass
    loss = (w[:, None] * np.logaddexp(0., -margin * scale)).sum(axis=0) / mass
    return np.stack((hit, loss, sd))


def daily_metrics(raw, truth, scores):
    names = [f'{readout}_r{h}_s{seed}_{metric}' for h, seed in scores
             for metric in METRICS for readout in ('avg', 'latest')]
    result = np.full((len(raw.dates), len(names)), np.nan)
    for i, (date, part) in enumerate(zip(raw.dates, raw.parts, strict=True)):
        y = truth[part]
        common = np.isfinite(y).all(axis=1)
        n = int(common.sum())
        if n < 2:
            continue
        left, right = np.concatenate([_sample_pairs(n, int(date.replace('-', '')), EVAL_SEED, epoch)
                                      for epoch in EVAL_DRAWS], axis=1)
        deltas = {}
        for h in HORIZONS:
            rank2 = (2 * pd.Series(y[common, h - 1]).rank().to_numpy()).astype(np.int64)
            bins = (rank2 * BINS - 1) // (2 * n)
            deltas[h] = bins[left] - bins[right]
        if not all(v.any() for v in deltas.values()):
            continue
        result[i] = np.concatenate([pair_metrics(s[part][common], left, right, deltas[h]).ravel()
                                    for (h, _), s in scores.items()])
    return pd.DataFrame(result, columns=names, index=raw.dates).rename_axis('date')


def summarize(daily):
    out = {}
    for metric in METRICS:
        parts = {'r1': [], 'r7': [], 'interaction': []}
        cells, folds = {}, {}
        for year, frame in daily.items():
            a = np.stack([[[frame[f'{arm}_r{h}_s{s}_{metric}'].to_numpy() for arm in ('avg', 'latest')]
                           for h in HORIZONS] for s in SEEDS])
            common = np.isfinite(a).all(axis=(0, 1, 2))
            if common.sum() < 20:
                raise ValueError(f'{year} 共同有效日期不足20日')
            for j, seed in enumerate(SEEDS):
                cells[f'{year}/s{seed}'] = {f'r{h}': a[j, k][:, common].mean(axis=1).tolist()
                                            for k, h in enumerate(HORIZONS)}
            diff = np.where(common, (a[:, :, 1] - a[:, :, 0]).mean(axis=0), np.nan)
            day = {'r1': diff[0], 'r7': diff[1], 'interaction': diff[0] - diff[1]}
            folds[str(year)] = {'days': int(common.sum()), **{k: float(np.nanmean(v)) for k, v in day.items()}}
            for key, values in day.items():
                parts[key].append(values)
        out[metric] = {'cells_avg_then_latest': cells, 'folds': folds,
                       **{k: {'delta': float(np.nanmean(np.concatenate(v))), 'ci95': block_interval(v)}
                          for k, v in parts.items()}}
    hit = out['hit']
    checks = {k: hit[k]['ci95'][0] > 0 and all(f[k] > 0 for f in hit['folds'].values())
              for k in ('r1', 'interaction')}
    out['checks'] = checks
    out['decision'] = 'supports_r1_specific_readout' if all(checks.values()) else 'not_supported'
    return out


def check(deadline):
    if time.perf_counter() >= deadline:
        raise TimeoutError('§40 超过冻结墙钟预算')
    if psutil.Process().memory_info().rss > 11 * fit.GIB or torch.cuda.max_memory_reserved() > 3 * fit.GIB:
        raise MemoryError('§40 超过 RSS 或 CUDA 内存预算')


def checkpoint(path, model, norms, cols, spec):
    data = {'format': FORMAT, 'columns': features(cols), 'norms': {k: n.to_dict() for k, n in norms.items()},
            'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()}, 'fit': spec}
    with tempfile.TemporaryDirectory(dir=path.parent, prefix='.checkpoint-') as tmp:
        temp = Path(tmp) / 'latest.pt'
        torch.save(data, temp)
        os.link(temp, path)
    return sha256(path)


def load_checkpoint(path, digest, cols, device='cpu'):
    if sha256(path) != digest:
        raise ValueError('短时读出权重指纹不符')
    data = torch.load(path, weights_only=True, map_location='cpu')
    if data['format'] != FORMAT or data['columns'] != features(cols):
        raise ValueError('短时读出格式或特征顺序不符')
    model = LatestStageRank()
    model.load_state_dict(data['state_dict'], strict=True)
    return model.to(device).eval(), {k: NormStats.from_dict(v) for k, v in data['norms'].items()}, data['fit']


def controls():
    complete = read(CONTROL / 'complete.json')
    for filename in ('protocol.json', 'locked.json', 'scores.json'):
        if sha256(CONTROL / filename) != complete[filename]:
            raise ValueError('§39 对照的冻结清单不符')
    spec = read(CONTROL / 'protocol.json')
    if spec['protocol'] != CONTROL_PROTOCOL or spec['source'] != sweep.sources():
        raise ValueError('§39 原训练协议或源码已变化')
    return spec, sweep.verify_lock(CONTROL), read(CONTROL / 'scores.json')


def frozen_table(files, year, filename, columns=None):
    key = f'wf{year}/{filename}'
    path = CONTROL / key
    if sha256(path) != files[key]:
        raise ValueError(f'§39 对照文件哈希不符：{key}')
    return pd.read_parquet(path, columns=columns)


def prepare(axis, ranges, year, cols, control, device, deadline):
    raw, truth = _load_segment(axis, 'fit', ranges['fit'], cols)
    _, targets, counts = common_targets(raw, truth, device)
    steps = [i for i, part in enumerate(raw.parts) if np.isfinite(truth[part]).any()]
    if counts != read(CONTROL / f'wf{year}/fit.json')['audit']['rank_rows_by_day'] or len(steps) != STEPS:
        raise ValueError('训练日或共同排序行偏离 §39')
    ref = control['r1_s7']
    _, norms = load_best(CONTROL / f'wf{year}' / ref['file'], rank_columns=cols,
                         expected_sha256=ref['sha256'], architecture='joint')
    norm_hash = fit.json_hash({k: v.to_dict() for k, v in norms.items()})
    if any(item['fit']['normalization_sha256'] != norm_hash for item in control.values()):
        raise ValueError('对照权重未共享同一归一化')
    dat = DeviceWindow(raw, norms, device)
    check(deadline)
    return dat, targets, steps, norms, counts


def new_candidate(seed, baseline):
    torch.manual_seed(seed)
    model = LatestStageRank()
    if fit.state_hash(model) != baseline['initial_state_sha256']:
        raise ValueError('改变读出意外改变了初始化')
    return model


def pilot(root, fits, axis, ranges, cols, ref, device, deadline, load_seconds, snapshot_seconds):
    size, year, largest = max((d.raw.parts[i].stop - d.raw.parts[i].start, y, i)
                              for y, (d, _, _, _, counts) in fits.items() for i, v in enumerate(counts) if v)
    dat, tg, steps, norms, _ = fits[year]
    raw, truth = _load_segment(axis, 'select', ranges[year]['select'], cols)
    select = DeviceWindow(raw, norms, device)
    timing = {}
    for h in HORIZONS:
        model = new_candidate(7, ref[year][f'r{h}_s7']['fit']).to(device)
        opt = optimizer(model)
        def update(i):
            return step(model, opt, dat, tg[h], int(i), arch='joint', loss='binned_gain', pair_seed=7, epoch=1)
        for _ in range(3):
            update(largest)
        arm = timing[str(h)] = {}
        for label, order in (('largest', [largest] * 20), ('shuffled', np.random.default_rng(7).permutation(steps)[:20])):
            torch.cuda.synchronize()
            start = time.perf_counter()
            accum = torch.zeros(6, device=device)
            for i in order:
                accum += update(i)
                check(deadline)
            torch.cuda.synchronize()
            arm[label] = (time.perf_counter() - start) / 20
            if not torch.isfinite(accum).all().item():
                raise ValueError('pilot 梯度或损失非有限')
        start = time.perf_counter()
        path = root / f'pilot_r{h}.pt'
        digest = checkpoint(path, model, norms, cols, {'pilot_only': True})
        restored, _, _ = load_checkpoint(path, digest, cols, device)
        if fit.state_hash(restored) != fit.state_hash(model):
            raise ValueError('pilot 权重回读不一致')
        values = predict(restored, select, 'joint', deadline)
        same_model = np.column_stack((values[:, 0], values[:, 0])).astype(float)
        daily_metrics(raw, truth, {(k, s): same_model for k in HORIZONS for s in SEEDS})
        with tempfile.TemporaryFile(dir=root) as stream:
            frame = sweep.scores_frame(raw, values, 7)
            frame.to_parquet(stream, index=False)
            stream.seek(0)
            if not pd.read_parquet(stream).equals(frame):
                raise ValueError('pilot 完整分数回读不一致')
        arm['score_eval_io'] = time.perf_counter() - start
        del opt, model, restored
        check(deadline)
    slow = max(max(v['largest'], v['shuffled']) for v in timing.values())
    work = UPDATES * slow + 8 * (92 / 44) * max(v['score_eval_io'] for v in timing.values())
    projected = 1.3 * (work + 4 * load_seconds + 2 * snapshot_seconds) + 90
    record = {'year': year, 'date': str(dat.raw.dates[largest]), 'candidates': int(size), 'timings': timing,
              'projected_remaining_seconds': projected, 'remaining_seconds': deadline - time.perf_counter()}
    fit.dump(root / 'pilot.json', record)
    print('[pilot]', json.dumps(record), flush=True)
    if record['remaining_seconds'] < projected:
        raise TimeoutError('整日 pilot 超过剩余预算，未启动正式拟合')


def train_model(folder, prepared, h, seed, cols, base, device, deadline):
    dat, targets, steps, norms, _ = prepared
    model = new_candidate(seed, base['fit']).to(device)
    opt, rng = optimizer(model), np.random.default_rng(seed)
    schedule, curve = [], []
    for epoch in range(1, EPOCHS + 1):
        order = rng.permutation(steps)
        schedule.append([str(dat.raw.dates[i]) for i in order])
        stats = torch.zeros(6, device=device)
        for i in order:
            check(deadline)
            stats += step(model, opt, dat, targets[h], int(i), arch='joint', loss='binned_gain', pair_seed=seed, epoch=epoch)
        mean = (stats / STEPS).cpu().tolist()
        if not np.isfinite(mean).all():
            raise ValueError('正式模型梯度或损失非有限')
        curve.append(mean)
    spec = base['fit']
    if fit.json_hash(schedule) != spec['schedule_sha256'] or spec['updates'] != STEPS * EPOCHS:
        raise ValueError('日序或更新预算偏离对照')
    path = folder / f'r{h}_s{seed}.pt'
    digest = checkpoint(path, model, norms, cols, spec)
    restored, ns, saved_spec = load_checkpoint(path, digest, cols, device)
    if (fit.state_hash(restored) != fit.state_hash(model) or saved_spec != spec or
            fit.json_hash({k: v.to_dict() for k, v in ns.items()}) != spec['normalization_sha256']):
        raise ValueError('短时读出正式归档回读不一致')
    model.eval()
    with torch.inference_mode():
        x = dat.inputs(steps[0], 'joint')
        if not all(torch.equal(a, b) for a, b in zip(model(*x), restored(*x), strict=True)):
            raise ValueError('短时读出双头回读不一致')
    print(f'[locked] {folder.name}/{path.stem} updates={STEPS * EPOCHS}', flush=True)
    return {'sha256': digest, 'baseline_sha256': base['sha256'], 'paired_fit': spec, 'curve': curve}


def locked(root, control):
    lock = read(root / 'locked.json')
    if lock != {str(y): sha256(root / f'wf{y}/fit.json') for y in YEARS}:
        raise ValueError('两折拟合清单尚未封存或哈希不符')
    result = {}
    for y in YEARS:
        folder = root / f'wf{y}'
        items = read(folder / 'fit.json')
        if set(items) != {f'r{h}_s{s}' for h in HORIZONS for s in SEEDS}:
            raise ValueError('候选没有完整的两期限双 seed 权重')
        for key, item in items.items():
            if (item['sha256'] != sha256(folder / f'{key}.pt') or item['baseline_sha256'] != control[y][key]['sha256'] or
                    item['paired_fit'] != control[y][key]['fit'] or len(item['curve']) != EPOCHS):
                raise ValueError(f'{y}/{key} 候选与基线配方或指纹不符')
        result[y] = items
    return result


def checked_score(table, raw, seed):
    if (not table[KEY].equals(raw.keys) or not table['seed'].eq(seed).all() or
            not np.isfinite(table[['score', *(f'pred_r{k}' for k in range(1, 8))]].to_numpy()).all()):
        raise ValueError('候选键、seed 或分数不符')
    return table['score'].to_numpy()


def compare(root, control, score_files, *, score_new=None):
    spec, ref, ctrl_files = control
    items = locked(root, ref)
    result = {}
    for split in SPLITS:
        daily = {}
        for y in YEARS:
            folder = root / f'wf{y}'
            label_table = frozen_table(ctrl_files, y, f'{split}_truth.parquet')
            raw, truth = aligned_window(label_table, spec['ranges'][str(y)][split])
            pairs = {}
            for h in HORIZONS:
                for seed in SEEDS:
                    name = f'r{h}_s{seed}'
                    filename = f'{name}_{split}.parquet'
                    relative = f'wf{y}/{filename}'
                    path = folder / filename
                    baseline = frozen_table(ctrl_files, y, filename)
                    if score_new is not None:
                        sweep.write_parquet(path, score_new(y, split, name, items[y][name], raw, truth, seed))
                        score_files[relative] = sha256(path)
                    if sha256(path) != score_files[relative]:
                        raise ValueError(f'候选分数哈希不符：{relative}')
                    pairs[h, seed] = np.column_stack((checked_score(baseline, raw, seed),
                                                      checked_score(pd.read_parquet(path), raw, seed))).astype(float)
            frame = daily_metrics(raw, truth, pairs)
            if frame.notna().all(axis=1).sum() != len(raw.dates) - 8:
                raise ValueError('R1/R7 共同成熟日数与报价截断不符')
            daily[y] = frame
        result[split] = summarize(daily)
    return result


def run(root, start):
    deadline = start + MAX_SECONDS
    device, hardware = configure_cuda()
    ctrl = controls()
    spec, ref, _ = ctrl
    cols = feature_columns()
    axis = train_axis()
    ranges = {y: fold_ranges(axis, y) for y in YEARS}
    if ({str(y): {k: asdict(v) for k, v in ranges[y].items()} for y in YEARS} != spec['ranges'] or cols != spec['columns'] or
            (LR, WEIGHT_DECAY, GRAD_NORM, PATH_WEIGHT, BINS, PAIR_COUNT, UPDATES) != (.001, .0001, 1., .2, 20, 8192, 8832)):
        raise ValueError('训练配方或数据范围偏离 §39')
    initial = time.perf_counter()
    snapshots = input_snapshot(ranges)
    snapshot_time = time.perf_counter() - initial
    if snapshots != spec['inputs']:
        raise ValueError('现役 Train 输入指纹不同于 §39')
    source = sha256(Path(__file__))
    control_hash = sha256(CONTROL / 'complete.json')
    fit.dump(root / 'protocol.json', {
        'format': FORMAT, 'baseline_complete': control_hash, 'source': source, 'hardware': hardware, 'ranges': spec['ranges'],
        'horizons': HORIZONS, 'seeds': SEEDS, 'epochs': EPOCHS, 'fit_updates': UPDATES,
        'change': 'stage mean over last 10 -> latest valid encoding within last 10; absent -> zero; retain 20/40 means',
        'training': 'fixed eight epochs; identical §39 start, dates, pair sampler, candidates, norms and seven path targets',
        'score_scale': SCORE_STD, 'pair_seed': EVAL_SEED, 'pair_draw_epochs': EVAL_DRAWS,
        'bootstrap': {'days': BLOCK_DAYS, 'reps': BOOT_REPS, 'seed': BOOT_SEED},
        'gate': 'test only: lower paired 95% bound >0 and both folds >0 for R1 hit delta and R1 minus R7 hit-delta interaction',
        'scope': 'Train-only exploratory mechanism test; no trading, Val, OOS, or promotion', 'wall_seconds': MAX_SECONDS,
    })
    initial = time.perf_counter()
    fits = {y: prepare(axis, ranges[y], y, cols, ref[y], device, deadline) for y in YEARS}
    pilot(root, fits, axis, ranges, cols, ref, device, deadline, (time.perf_counter() - initial) / 2, snapshot_time)
    for y in YEARS:
        folder = root / f'wf{y}'
        folder.mkdir()
        data = fits.pop(y)
        models = {f'r{h}_s{s}': train_model(folder, data, h, s, cols, ref[y][f'r{h}_s{s}'], device, deadline)
                  for h in HORIZONS for s in SEEDS}
        fit.dump(folder / 'fit.json', models)
        del data
        gc.collect()
        torch.cuda.empty_cache()
    fit.dump(root / 'locked.json', {str(y): sha256(root / f'wf{y}/fit.json') for y in YEARS})
    if input_snapshot(ranges) != snapshots or sha256(Path(__file__)) != source:
        raise ValueError('封存后、评分前输入或代码变化')
    cached, current = None, None
    def score_new(y, split, name, item, expected, truth, seed):
        nonlocal cached, current
        model, norms, _ = load_checkpoint(root / f'wf{y}/{name}.pt', item['sha256'], cols, device)
        if current != (y, split):
            cached = None
            raw, path = _load_segment(axis, split, ranges[y][split], cols)
            if not raw.keys.equals(expected.keys) or not np.array_equal(path, truth, equal_nan=True):
                raise ValueError('重建输入的候选与标签偏离封存 §39')
            cached, current = DeviceWindow(raw, norms, device), (y, split)
        out = sweep.scores_frame(cached.raw, predict(model, cached, 'joint', deadline), seed)
        check(deadline)
        return out
    scores = {}
    result = compare(root, ctrl, scores, score_new=score_new)
    if (input_snapshot(ranges) != snapshots or sha256(Path(__file__)) != source or
            sha256(CONTROL / 'complete.json') != control_hash or sweep.sources() != spec['source']):
        raise ValueError('发布前输入、对照片段或代码指纹变化')
    check(deadline)
    result.update(seconds=time.perf_counter() - start, cuda_peak_gib=torch.cuda.max_memory_reserved() / fit.GIB)
    fit.dump(root / 'scores.json', scores)
    fit.dump(root / 'summary.json', result)
    fit.dump(root / 'complete.json', {name: sha256(root / name) for name in
                                      ('protocol.json', 'pilot.json', 'locked.json', 'scores.json', 'summary.json')})
    print('[complete]', result['test']['decision'], round(result['seconds'], 1), flush=True)


def report(root):
    expected = ('protocol.json', 'pilot.json', 'locked.json', 'scores.json', 'summary.json')
    if read(root / 'complete.json') != {k: sha256(root / k) for k in expected}:
        raise ValueError('完成清单不符')
    recipe = read(root / 'protocol.json')
    if recipe['source'] != sha256(Path(__file__)) or recipe['baseline_complete'] != sha256(CONTROL / 'complete.json'):
        raise ValueError('待复算的源码或对照指纹不符')
    fresh = compare(root, controls(), read(root / 'scores.json'))
    saved = read(root / 'summary.json')
    if any(fresh[s] != saved[s] for s in SPLITS):
        raise ValueError('已封存统计与逐日结果不一致')
    return saved


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run', action='store_true')
    mode.add_argument('--report', action='store_true')
    args = p.parse_args()
    if args.report:
        print(json.dumps(report(DEST), ensure_ascii=False, indent=2, allow_nan=False))
        return
    if cfg.DATA_DIR != cfg.ACTIVE_DATA_DIR or DEST.resolve() != DEST:
        raise ValueError('只允许现役 Train 派生文件和未重定向的实验目录')
    if psutil.virtual_memory().available < 8 * fit.GIB or shutil.disk_usage(ROOT).free < 2 * fit.GIB:
        raise MemoryError('需要至少 8 GiB 可用 RAM 和 2 GiB 磁盘')
    start = time.perf_counter()
    DEST.mkdir(parents=True, exist_ok=False)
    try:
        run(DEST, start)
    except Exception as exc:
        fit.dump(DEST / 'stopped.json', {'error': type(exc).__name__, 'message': str(exc), 'seconds': time.perf_counter() - start})
        raise


if __name__ == '__main__':
    main()
