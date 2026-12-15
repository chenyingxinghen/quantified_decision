"""开发期按市场日配对的统计量，可在两个项目的隔离进程中共用。"""
from __future__ import annotations

import numpy as np

BLOCK_DAYS = 10
BOOT_REPS = 2_000
BOOT_SEED = 42


def block_interval(parts: list[np.ndarray], *, block: int = BLOCK_DAYS, reps: int = BOOT_REPS) -> list[float] | None:
    """重抽连续市场日上的均值差，不压缩缺失日期、不跨折拼接。"""
    if any(np.isfinite(part).sum() < 2 * block for part in parts):
        return None
    rng = np.random.default_rng(BOOT_SEED)
    totals, counts = np.zeros(reps), np.zeros(reps, dtype=int)
    offsets = np.arange(block)
    for part in parts:
        n = len(part)
        starts = rng.integers(n - block + 1, size=(reps, (n + block - 1) // block))
        idx = (starts[..., None] + offsets).reshape(reps, -1)[:, :n]
        sampled = part[idx]
        valid = np.isfinite(sampled)
        totals += np.where(valid, sampled, 0).sum(axis=1)
        counts += valid.sum(axis=1)
    ok = counts > 0
    return np.quantile(totals[ok] / counts[ok], [0.025, 0.975]).tolist() if ok.any() else None
