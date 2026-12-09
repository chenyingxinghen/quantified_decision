"""行业大类超额收益标签（industry head 的监督目标）。"""
from __future__ import annotations

import pandas as pd


def industry_excess_return(industry_daily: pd.DataFrame, market: pd.Series, horizon: int = 5) -> pd.DataFrame:
    returns = industry_daily.pivot(index="date", columns="industry", values="industry_return").reindex(market.index)
    future = pd.DataFrame(1.0, index=returns.index, columns=returns.columns)
    benchmark = pd.Series(1.0, index=returns.index)
    for step in range(1, horizon + 1):
        future *= 1.0 + returns.shift(-step)
        benchmark *= 1.0 + market.shift(-step)
    return (future.sub(benchmark, axis=0).stack(future_stack=True).rename("label")
            .dropna().reset_index())
