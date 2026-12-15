"""§31 的训练日调度和跨存储分块的成熟标签。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import pipeline as cfg
from scripts.experiments.return_path_controls_data import SegmentRange, _load_segment, fold_ranges
from scripts.experiments.return_path_joint_full import train_read
from scripts.experiments.return_path_joint_protocol import HISTORY, KEY, MAX_DAILY
from scripts.experiments.return_path_labels import BAR_COLUMNS, HORIZON, build_return_paths, return_columns

MATURE, SLOTS, BLOCKS, ROUNDS = 132, 138, 4, 8
LAG = HORIZON + 1


def schedule(seed):
    """保留短窗的槽位重排；只把成熟槽对应到四个历史块。"""
    offsets = np.random.default_rng(42).permutation(np.tile(np.arange(BLOCKS), MATURE // BLOCKS))
    rng = np.random.default_rng(seed)
    for e in range(ROUNDS):
        slots = rng.permutation(SLOTS)
        block = np.full(SLOTS, BLOCKS - 1, dtype=np.int64)
        mature = slots < MATURE
        block[mature] = (offsets[slots[mature]] + e) % BLOCKS
        yield list(zip(block.tolist(), slots.tolist(), strict=True))


def spans(axis, year):
    fit = fold_ranges(axis, year)['fit']
    first = axis.get_loc(fit.start) - (BLOCKS - 1) * MATURE
    if first < HISTORY - 1 or axis.get_loc(fit.end) != first + BLOCKS * MATURE + LAG - 1:
        raise ValueError('训练池缺历史或成熟截止日错位')
    for b in range(BLOCKS - 1):
        start = first + b * MATURE
        stop = start + MATURE
        yield SegmentRange(axis[start - HISTORY + 1], axis[start], axis[stop - 1], MATURE), axis[stop + LAG - 1]
    yield fit, fit.end


def extend_tail(raw, truth, quotes, days):
    """只补最后八个信号日的标签；不把后八日的行情传回特征构造。"""
    days = pd.Index(days)
    if (len(days) != 2 * LAG or not days[:LAG].equals(raw.dates[-LAG:]) or not days.is_unique
            or not days.is_monotonic_increasing or set(quotes['date']) != set(days)
            or quotes['date'].value_counts().max() > MAX_DAILY):
        raise ValueError('跨块报价轴或规模不符')
    labels = build_return_paths(quotes, days, start=days[0], end=days[LAG - 1], label_end=days[-1])
    start = raw.parts[-LAG].start
    keys = raw.keys.iloc[start:].reset_index(drop=True)
    aligned = keys.merge(labels, how='left', on=KEY, validate='one_to_one', indicator=True)
    if not aligned[KEY].equals(keys) or not aligned['_merge'].eq('both').all():
        raise ValueError('跨块标签没有精确覆盖候选')
    extended = aligned[return_columns()].to_numpy(dtype=np.float64)
    for i, sl in enumerate(raw.parts[-LAG:]):
        n = max(0, LAG - 2 - i)  # 已在本块成熟的期限（含个股缺价）须完全一致。
        if not np.array_equal(truth[sl, :n], extended[sl.start-start:sl.stop-start, :n], equal_nan=True):
            raise ValueError('延长报价上界改变了本来已成熟的标签')
    truth[start:] = extended


def load_blocks(axis, year, cols):
    end = fold_ranges(axis, year)['fit'].end
    fit_axis = axis[:axis.get_loc(end) + 1]
    for span, cap in spans(axis, year):
        if not span.end <= cap <= end:
            raise ValueError('训练标签试图越过 fit')
        raw, truth = _load_segment(fit_axis, 'coverage-fit', span, cols)
        if cap > span.end:
            tail = fit_axis[fit_axis.slice_indexer(raw.dates[-LAG], cap)]
            quotes = train_read(cfg.CLEAN_DIR, 'daily', BAR_COLUMNS, tail[0], cap)
            extend_tail(raw, truth, quotes, tail)
        yield raw, truth, cap
