"""固定持有前瞻收益：T+1 收盘买入、持有 k 个交易日后卖出。

口径与 `scripts/pipeline/45_rank_target_vs_return.py` 的 `_forward_returns` 完全一致：
- 收益用 pctChg 的对数累乘差（等价于后复权净值比），停牌填 0；
- 可执行性硬约束：T+1 必须 `is_buyable`，T+1+k 必须 `is_sellable`，否则置 NaN；
- 只用 T 之后的数据，因此是标签侧量，不得进特征。

用途：rank head 训练前的标签单调性硬约束（02 §2.2-14）需要「标签 vs 未来收益」。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_HORIZONS = (5, 10)


def forward_returns(df: pd.DataFrame, horizons: tuple[int, ...] = DEFAULT_HORIZONS,
                    ret_col: str = "pctChg", buy_col: str = "is_buyable",
                    sell_col: str = "is_sellable") -> pd.DataFrame:
    """返回 date/code + fwd{k} 列。

    df 须含 date/code/ret_col/buy_col/sell_col；内部按 (code, date) 排序，
    调用方负责传入覆盖到 T+1+k 的窗口（跨年时把下一年拼进来）。
    """
    d = df[["date", "code", ret_col, buy_col, sell_col]].copy()
    d["date"] = d["date"].astype(str)
    d = d.sort_values(["code", "date"], kind="stable").reset_index(drop=True)

    d["_day"] = pd.factorize(d["date"], sort=True)[0]
    ret = pd.to_numeric(d[ret_col], errors="coerce").fillna(0.0) / 100.0
    lr = np.log1p(ret.clip(lower=-0.99)).to_numpy(dtype="float64")
    g = d.groupby("code", sort=False)
    d["_cum"] = pd.Series(lr).groupby(d["code"].to_numpy(), sort=False).cumsum().to_numpy()

    out = d[["date", "code"]].copy()
    buy_ok = g[buy_col].shift(-1).eq(1) & g["_day"].shift(-1).eq(d["_day"] + 1)
    l1 = g["_cum"].shift(-1).to_numpy()
    for k in horizons:
        lk = g["_cum"].shift(-(1 + k)).to_numpy()
        sell_ok = g[sell_col].shift(-(1 + k)).eq(1) & g["_day"].shift(-(1 + k)).eq(d["_day"] + 1 + k)
        out[f"fwd{k}"] = np.where(buy_ok & sell_ok, np.expm1(lk - l1), np.nan)
    return out
