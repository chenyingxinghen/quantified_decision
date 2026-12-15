from __future__ import annotations

import numpy as np
import pandas as pd

from config import pipeline as cfg


FAMILY_SPECS = {
    "I": {
        "name": "趋势质量（路径形态）",
        "mechanism": "描述价格怎么变的：平滑推进（信息渐进扩散）vs 跳空震荡（情绪堆积）。"
                     "条件有效：低拥挤区为正、高拥挤区退化。",
        "new": ["up_ratio_20", "ret20_over_vol20", "body20", "vol_ratio_20_60"],
        "reuse": ["r2_20", "dist_high20", "slope20"],
        "definitions": {
            "r2_20": "20 日 nav 对时间 OLS 的 R²（趋势平滑度）[A 族已产出]",
            "up_ratio_20": "近 20 日 ret>0 的天数占比",
            "ret20_over_vol20": "20 日对数累计收益 / (20 日收益标准差 × √20)（幅度效率）",
            "dist_high20": "nav_t / max(nav_{t-19..t}) − 1（距高点比例）[A 族已产出]",
            "body20": "|close−open|/(high−low) 的 20 日均值（K 线实体占比）",
            "slope20": "20 日 nav 对时间 OLS 斜率 ÷ 窗口 nav 均值（归一化）[A 族已产出]",
            "vol_ratio_20_60": "20 日收益标准差 / 60 日收益标准差（波动收缩）",
        },
        "window": 60,
    },
    "J": {
        "name": "拥挤度（参与强度）",
        "mechanism": "描述多少人同时在做：换手放大、涨停密集、振幅扩张、残差波动。"
                     "跨动量组单调最稳，角色是门控/剔除维度。",
        "new": ["turn_ratio_5_20", "turn_z60", "amt_ratio_5_20", "limitup_cnt60",
                "amp_expand", "upper20", "lower20"],
        "reuse": ["resid_vol20", "beta_ind_60"],
        "definitions": {
            "resid_vol20": "剥市场+行业 beta 后残差收益的 20 日标准差 [A′ 族已产出]",
            "beta_ind_60": "剥市场后对行业等权收益的 60 日 OLS beta [A′ 族已产出]",
            "turn_ratio_5_20": "换手率 5 日均值 / 20 日均值",
            "turn_z60": "当日换手率 / 过去 60 日换手率中位数",
            "amt_ratio_5_20": "成交额 5 日均值 / 20 日均值",
            "limitup_cnt60": "近 60 交易日涨停次数（min_periods=20）",
            "amp_expand": "振幅 5 日均值 / 20 日均值，振幅=(high−low)/close",
            "upper20": "上影线 (high−max(open,close))/close 的 20 日均值",
            "lower20": "下影线 (min(open,close)−low)/close 的 20 日均值",
        },
        "window": 60,
    },
}
ALL_NEW = [c for s in FAMILY_SPECS.values() for c in s["new"]]

SRC_COLS = ["code", "date", "pctChg", "turnover_rate", "amount",
            "is_limit_up", "open", "high", "low", "close", "preclose",
            "is_suspended"]


def compute_new_columns(df: pd.DataFrame) -> pd.DataFrame:
    """在按 (code,date) 升序的面板上计算新增列。逻辑与 13/15 号脚本一致。"""
    g = df.groupby("code", sort=False)
    df["ret_1"] = df["pctChg"] / 100.0
    # 估计用收益：停牌日置 NaN（旧年份记 0、新年份记 NaN，两者不可混用）
    _susp = (df["is_suspended"].fillna(0).astype(bool) | df["pctChg"].isna()).to_numpy()
    df["_ret_est"] = np.where(_susp, np.nan, df["ret_1"].to_numpy())

    # ---- I 族新增 ----
    # min_periods 取窗口的 80%：窗口内一次停牌不应让整列出现 20 个空值
    df["_up"] = np.where(_susp, np.nan, (df["ret_1"] > 0).astype(float))
    df["up_ratio_20"] = g["_up"].transform(
        lambda s: s.rolling(20, min_periods=16).mean())
    vol20 = g["_ret_est"].transform(lambda s: s.rolling(20, min_periods=16).std(ddof=0))
    vol60 = g["_ret_est"].transform(lambda s: s.rolling(60, min_periods=48).std(ddof=0))
    df["vol_ratio_20_60"] = vol20 / vol60.replace(0, np.nan)
    logc = np.log1p(df["ret_1"].fillna(0.0).clip(lower=-0.5)).groupby(df["code"], sort=False).cumsum()
    d20 = logc.groupby(df["code"], sort=False).diff(20)
    df["ret20_over_vol20"] = d20 / (vol20.replace(0, np.nan) * np.sqrt(20))

    # ---- J 族新增 ----
    tr5 = g["turnover_rate"].transform(lambda s: s.rolling(5, min_periods=4).mean())
    tr20 = g["turnover_rate"].transform(lambda s: s.rolling(20, min_periods=16).mean())
    df["turn_ratio_5_20"] = tr5 / tr20.replace(0, np.nan)
    tr_med60 = g["turnover_rate"].transform(lambda s: s.rolling(60, min_periods=24).median())
    df["turn_z60"] = df["turnover_rate"] / tr_med60.replace(0, np.nan)
    am5 = g["amount"].transform(lambda s: s.rolling(5, min_periods=4).mean())
    am20 = g["amount"].transform(lambda s: s.rolling(20, min_periods=16).mean())
    df["amt_ratio_5_20"] = am5 / am20.replace(0, np.nan)
    df["limitup_cnt60"] = g["is_limit_up"].transform(
        lambda s: s.rolling(60, min_periods=20).sum())

    rng = (df["high"] - df["low"]) / df["close"].replace(0, np.nan)
    upper = (df["high"] - df[["open", "close"]].max(axis=1)) / df["close"].replace(0, np.nan)
    lower = (df[["open", "close"]].min(axis=1) - df["low"]) / df["close"].replace(0, np.nan)
    body = (df["close"] - df["open"]).abs() / (df["high"] - df["low"]).replace(0, np.nan)

    def roll20(s: pd.Series) -> np.ndarray:
        return s.groupby(df["code"], sort=False).rolling(
            20, min_periods=16).mean().reset_index(level=0, drop=True).to_numpy()

    def roll5(s: pd.Series) -> np.ndarray:
        return s.groupby(df["code"], sort=False).rolling(
            5, min_periods=4).mean().reset_index(level=0, drop=True).to_numpy()

    amp20 = roll20(rng)
    amp5 = roll5(rng)
    df["amp_expand"] = amp5 / np.where(amp20 == 0, np.nan, amp20)
    df["upper20"] = roll20(upper)
    df["lower20"] = roll20(lower)
    df["body20"] = roll20(body)
    return df


def check_scale_invariance(sample: pd.DataFrame) -> dict:
    """价格整体缩放 c 后新特征不变。amount 同量纲比值也不变。"""
    a = compute_new_columns(sample.copy())[ALL_NEW]
    b = sample.copy()
    for c in ["open", "high", "low", "close", "preclose", "amount"]:
        b[c] = b[c] * 7.3
    b = compute_new_columns(b)[ALL_NEW]
    rel = {}
    for c in ALL_NEW:
        da, db = a[c].to_numpy(dtype=float), b[c].to_numpy(dtype=float)
        denom = float(np.nanmax(np.abs(da))) or 1.0
        diff = float(np.nanmax(np.abs(da - db)))
        rel[c] = diff / denom
        if rel[c] > 1e-8:
            raise AssertionError(f"尺度不变校验失败 {c}: {rel[c]:.3e}")
    return {c: float(f"{v:.2e}") for c, v in rel.items()}


