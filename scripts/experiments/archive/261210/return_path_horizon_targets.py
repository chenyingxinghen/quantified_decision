"""§35 期限配对目标；只改排序监督，不改七点路径标签或完整候选输入。"""
from dataclasses import replace

import numpy as np
import pandas as pd
import torch

from scripts.experiments.return_path_controls_loss import BINS, make_day_targets


def paired_targets(raw, truth, device):
    truth = np.asarray(truth, dtype=np.float64)
    original = make_day_targets(raw, truth, device)
    matched = np.isfinite(truth[:, 0]) & np.isfinite(truth[:, -1])
    result = {}
    for horizon in (7, 1):
        days = []
        for day, sl in zip(original, raw.parts, strict=True):
            rows = np.flatnonzero(matched[sl])
            rank2 = (2 * pd.Series(truth[sl, horizon - 1][rows]).rank(method='average').to_numpy()).astype(np.int64)
            bins = (rank2 * BINS - 1) // (2 * len(rows)) if len(rows) else rank2
            a, r, b = torch.as_tensor(np.stack((rows, rank2, bins)), device=device)
            days.append(replace(day, rows=a, rank2=r, bins=b))
        result[f'r{horizon}'] = tuple(days)
    return result, {'r7_finite_rows': int(np.isfinite(truth[:, -1]).sum()),
                    'matched_rows': int(matched.sum()),
                    'r7_rows_without_r1': int((np.isfinite(truth[:, -1]) & ~matched).sum()),
                    'rank_days': sum(bool(matched[sl].any()) for sl in raw.parts)}
