"""§33 有界全历史输入；先截日历、构造标签，再拟合归一化。"""
from __future__ import annotations

import gc
import time
from dataclasses import replace

import numpy as np
import psutil
import torch

from config import pipeline as cfg
from scripts.experiments.return_path_joint_protocol import ROOT, sha256
from scripts.experiments.return_path_controls_loss import make_day_targets
from scripts.experiments.return_path_joint_full import (
    FullBank, full_norms, load_shard, train_axis, train_ranges,
)
from scripts.experiments.return_path_joint_protocol import PATH_UNIT

GIB = 2 ** 30
FOLDS = ((2021, '2021-08-16', '2021-08-17', '2021-10-26'),
         (2022, '2022-08-16', '2022-08-17', '2022-10-25'))


def check(deadline):
    if time.perf_counter() >= deadline:
        raise TimeoutError('§33 超过预登记墙钟预算')
    if psutil.Process().memory_info().rss > 11 * GIB:
        raise MemoryError('§33 工作集超过11 GiB')
    if torch.cuda.is_available() and torch.cuda.max_memory_reserved() > 3 * GIB:
        raise MemoryError('§33 CUDA reserved峰值超过3 GiB')


def bounded_axis(axis, end):
    if end > '2022-12-31':
        raise ValueError('§33 拟合/校准不能越过Train')
    result = axis[axis <= end]
    if len(result) < 60:
        raise ValueError('没有足够暖机历史')
    return result


def load_fit(end, cols, device, deadline):
    start_time = time.perf_counter()
    axis = bounded_axis(train_axis(), end)
    shards = []
    for lo, hi in train_ranges(axis):
        shards.append(load_shard(axis, lo, hi, cols, keep_truth=True))
        print(f'fit shard {axis[lo]}..{axis[hi-1]} rows={len(shards[-1].raw.keys):,}', flush=True)
        check(deadline)
    inputs = [cfg.MARKET_FEATURE_PANEL, ROOT/'data/_meta/feature_whitelist.csv']
    for year in range(2009, int(end[:4])+1):
        inputs.extend([cfg.CLEAN_DIR/f'daily_{year}.parquet', cfg.FEATURES_DIR/f'features_{year}.parquet'])
    fingerprints = {}
    for path in inputs:
        check(deadline)
        before = path.stat()
        digest = sha256(path)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f'读取期间输入文件变化: {path}')
        fingerprints[path.relative_to(ROOT).as_posix()] = {'sha256': digest, 'bytes': after.st_size,
                                                         'mtime_ns': after.st_mtime_ns}
    norms = full_norms(shards)
    # CPU日目标避免把全历史pairwise标签再驻留一份GPU；当前日按需搬运。
    days = []
    for shard in shards:
        days.extend(make_day_targets(shard.raw, shard.truth, 'cpu'))
        shard.truth = None
    max_day = max(len(s.raw.keys.iloc[p]) for s in shards for p in s.raw.parts)
    if max_day > 5200:
        raise ValueError('全历史每日候选超过5200')
    bank = FullBank(shards, norms, device, deadline)
    bank.day_targets = days
    info = {'end': str(axis[-1]), 'signal_start': bank.raw.dates[0],
            'days': len(bank.steps), 'rank_days': len(bank.rank_steps),
            'rows': sum(p.stop-p.start for p in bank.raw.parts), 'max_day': max_day,
            'input_fingerprints': fingerprints}
    del shards
    gc.collect()
    torch.cuda.empty_cache()
    check(deadline)
    info['load_seconds'] = time.perf_counter() - start_time
    bank.fit_info = info
    return bank, norms, info


def load_select(start, end, cols, norms, device, deadline):
    axis = bounded_axis(train_axis(), end)
    lo = int(axis.searchsorted(start))
    shard = load_shard(axis, lo, len(axis), cols, keep_truth=True)
    bank = FullBank([shard], norms, device, deadline)
    keys = shard.raw.keys.copy()
    truth = shard.truth
    check(deadline)
    return bank, keys, truth


class DayTargets:
    """只暴露当前日目标，兼容controls_loss.step的索引接口。"""
    def __init__(self, bank, device):
        self.bank, self.device = bank, device

    def __getitem__(self, i):
        day = self.bank.day_targets[i]
        return replace(day, **{k: getattr(day, k).to(self.device) for k in ('rows', 'rank2', 'bins', 'y', 'mask')})
