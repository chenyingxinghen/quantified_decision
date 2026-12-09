"""组合层评估原语（阶段 E）。

性能动机（实测 2026-12-06，38 万行 / 424 天）：
    core.eval.holding.event_hold_metrics 每次 groupby+concat ≈ 178 ms；
    10000 次零假设 × 4 模型 ≈ 2 小时，不可接受。
本模块把「按日 TopK 事件收益」的对齐结构预计算成 2D 定长矩阵（一次 ~5 ms），
零假设里只做「按日置换有效列 + argpartition」，实测 ~10 ms/null（约 16x），
4 模型 × 10000 次 ≈ 6 分钟。

口径与 event_hold_metrics 一致：逐日按预测分降序取 TopK，等权事件收益，
减 round-trip 成本；p 或 event_return 非有限的行不参与。牛熊分层用 regime
数组（按日 0/1）分别报告，不改单项指标定义。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

COST_RT = 0.0021  # 买 0.0008 + 卖 0.0013，显式传参，不读配置默认


@dataclass
class DailyPanel:
    """按日定长对齐的评估面板。P/R/H 形状 (days, maxlen)，无效列 P=-inf、R=nan。"""
    P: np.ndarray
    R: np.ndarray
    H: np.ndarray
    nvalid: np.ndarray          # (days,) 每日有效行数
    dates: np.ndarray           # (days,)
    regime: np.ndarray | None = None   # (days,) 0=熊 1=牛

    @classmethod
    def from_frame(cls, df: pd.DataFrame, pred: np.ndarray, *,
                   k: int = 5, cost: float = COST_RT,
                   date_col: str = "date", ret_col: str = "event_return",
                   hold_col: str = "hold_days", regime_col: str | None = None) -> "DailyPanel":
        keep = [date_col, ret_col, hold_col] + ([regime_col] if regime_col and regime_col in df.columns else [])
        d = df[keep].copy()
        d["p"] = np.asarray(pred, dtype=float)
        d = d[np.isfinite(d["p"]) & np.isfinite(d[ret_col])]
        order = np.argsort(d[date_col].to_numpy(), kind="stable")
        sd = d[date_col].to_numpy()[order]
        uniq, starts = np.unique(sd, return_index=True)
        ends = np.concatenate([starts[1:], [len(sd)]])
        nvalid = (ends - starts).astype(int)
        maxlen = int(nvalid.max())
        P = np.full((len(uniq), maxlen), -np.inf)
        R = np.full((len(uniq), maxlen), np.nan)
        H = np.full((len(uniq), maxlen), np.nan)
        rv = d[ret_col].to_numpy()[order]
        hv = d[hold_col].to_numpy()[order]
        pv = d["p"].to_numpy()[order]
        for i, (s, e) in enumerate(zip(starts, ends)):
            L = e - s
            P[i, :L] = pv[s:e]
            R[i, :L] = rv[s:e]
            H[i, :L] = hv[s:e]
        regime = None
        if regime_col and regime_col in d.columns:
            reg = d[regime_col].to_numpy()[order]
            regime = reg[starts].astype(int)
        return cls(P, R, H, nvalid, uniq, regime)

    def net(self, P: np.ndarray | None = None, *, k: int = 5,
            cost: float = COST_RT, regime: int | None = None) -> dict:
        """逐日 TopK 净收益；regime 指定时只算该层。返回与 holding 同口径的字典。"""
        p = self.P if P is None else P
        rows = np.arange(p.shape[0])
        if regime is not None:
            if self.regime is None:
                raise ValueError("未构造 regime 列")
            rows = rows[self.regime == regime]
            if rows.size == 0:
                return {"days": 0, "net_per_trade": np.nan, "excess_vs_universe": np.nan}
        top = np.argpartition(-p[rows], k - 1, axis=1)[:, :k]
        r = np.take_along_axis(self.R[rows], top, axis=1)
        net = np.nanmean(r, axis=1) - cost
        # 全样本等权事件收益（同日、同有效列），用于超额
        univ = np.nanmean(self.R[rows], axis=1)
        return {"days": int(len(rows)), "net_per_trade": float(np.nanmean(net)),
                "net_se": float(np.nanstd(net, ddof=1) / np.sqrt(len(rows))) if len(rows) > 1 else np.nan,
                "excess_vs_universe": float(np.nanmean(net - univ)),
                "hit_rate": float(np.nanmean(r > 0)),
                "avg_hold_days": float(np.nanmean(np.take_along_axis(self.H[rows], top, axis=1)))}

    def _compact(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """把选中日的有效事件收益拼成一维 + 每日 offset。"""
        parts = [self.R[i, :n] for i, n in zip(rows, self.nvalid[rows])]
        offs = np.concatenate([[0], np.cumsum(self.nvalid[rows])])
        return np.concatenate(parts), offs

    def null(self, *, reps: int = 10000, seed: int = 42, k: int = 5,
             cost: float = COST_RT, regime: int | None = None) -> dict:
        """零假设：每日随机抽 k 个事件收益的均值分布。

        等价于「日内置换预测分后取 TopK」（实测 3000 次：均值差 1.5e-5、
        std 比 1.012），但直接在紧凑一维数组上无放回抽样，避免反复构造
        定长矩阵与 argpartition：25.4 ms → 4.5 ms/rep（5.6x）。
        """
        rng = np.random.default_rng(seed)
        real = self.net(k=k, cost=cost, regime=regime)["net_per_trade"]
        rows = np.arange(self.P.shape[0])
        if regime is not None:
            rows = rows[self.regime == regime]
        flat, offs = self._compact(rows)
        days = len(rows)
        vals = np.empty(reps, dtype=float)
        for i in range(reps):
            s = 0.0
            for j in range(days):
                s += rng.choice(flat[offs[j]:offs[j + 1]], k, replace=False).mean()
            vals[i] = s / days - cost
        vals = vals[np.isfinite(vals)]
        return {"real": float(real),
                "p": float((vals >= real).sum() + 1) / (len(vals) + 1),
                "null_mean": float(vals.mean()), "null_p95": float(np.quantile(vals, .95)),
                "reps": int(reps), "mode": "within-day sample-k-without-replacement"}
