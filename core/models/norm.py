"""归一化统计量：训练集拟合，训练/推理共用同一份（02 §2.3-16）。

口径（01 §5）：robust median/IQR → clip ±10 → sigmoid → 全局 mean/std。
NaN 先填训练集 median（等价于 robust 空间的 0），不新增缺失指示列；
各列缺失率由调用方记录到报告里。

rank head 的输入已是 `_cs` 截面分位列，market/industry/stage 是原始量，
两者走同一套变换。

**内存**：逐票面板 train 有一千万行，`astype(float64)` 单次就是 3 GB。
`fit` 因此按固定步长抽 ≤ `FIT_MAX_ROWS` 行（统计量对抽样不敏感），
`transform` 按 `BLOCK` 行分块算，峰值与行数解耦（日志 43 §8）。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CLIP = 10.0
FIT_MAX_ROWS = 2_000_000      # fit 用的抽样子数：median/IQR/mean/std 到这个量级已稳定
BLOCK = 500_000               # transform 分块行数：500k×37×8B ≈ 148 MB/块


@dataclass
class NormStats:
    median: np.ndarray
    iqr: np.ndarray
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray) -> "NormStats":
        X = np.asarray(X, dtype=np.float32)
        if len(X) > FIT_MAX_ROWS:
            # 等间距抽取而非取头部：面板按 (code, date) 排序，取头部会把统计量
            # 锁死在最早的几只票上。
            idx = np.linspace(0, len(X) - 1, FIT_MAX_ROWS).astype(np.int64)
            X = X[idx]
        Xd = X.astype(np.float64)
        med = np.nanmedian(Xd, axis=0)
        q75 = np.nanpercentile(Xd, 75, axis=0)
        q25 = np.nanpercentile(Xd, 25, axis=0)
        iqr = q75 - q25
        iqr[~np.isfinite(iqr) | (iqr == 0)] = 1.0
        z = cls._robust(Xd, med, iqr)
        return cls(median=med, iqr=iqr, mean=z.mean(axis=0),
                   std=np.where(z.std(axis=0) > 0, z.std(axis=0), 1.0))

    @staticmethod
    def _robust(X: np.ndarray, med: np.ndarray, iqr: np.ndarray) -> np.ndarray:
        Z = (X - med) / iqr
        Z = np.where(np.isfinite(Z), Z, 0.0)          # NaN → 训练集 median
        Z = np.clip(Z, -CLIP, CLIP)
        return 1.0 / (1.0 + np.exp(-Z))               # sigmoid

    def transform(self, X: np.ndarray, block: int = BLOCK) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        out = np.empty(X.shape, dtype=np.float32)
        for s in range(0, len(X), block):
            Z = self._robust(X[s:s + block].astype(np.float64), self.median, self.iqr)
            out[s:s + block] = (Z - self.mean) / self.std
        return out

    @classmethod
    def from_dict(cls, stats: dict) -> "NormStats":
        if stats["clip"] != CLIP:
            raise ValueError("归一化 clip 与训练不一致")
        return cls(*(np.asarray(stats[k], dtype=np.float64) for k in ("median", "iqr", "mean", "std")))

    def to_dict(self) -> dict:
        return {"median": self.median.tolist(), "iqr": self.iqr.tolist(),
                "mean": self.mean.tolist(), "std": self.std.tolist(), "clip": CLIP}
