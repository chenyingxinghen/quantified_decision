"""baostock 源可重建的补充因子（rank / stage 共用个股层）。

口径与既有 features 面板一致（01 §4.2）：
1. 价格类全部经 `nav`（pctChg 累乘）的比值/分位形式，禁止绝对价格水平；
2. 停牌双轨：收益按 0 计，估计量置 NaN，`min_periods = 窗口 80%`；
3. 只用 T 日及之前数据；财务与业绩预告按 `pub_date` as-of 合并；
4. 宽表（date × code）向量化滚动，避免逐 code groupby 的 Python 开销。

因子来源与构造依据见 `docs/work_log/41_因子调研与筛选强度实验.md` §1。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import pipeline as cfg
from core.data.io import ro_connect
from .rolling import min_periods

# ---------------------------------------------------------------- 因子清单
# rank：个股截面（异常/流动性/彩票/隔夜-日内/基本面动量）
STOCK_FACTORS = [
    "max20",            # 过去 20 日最大单日收益（彩票偏好，Bali et al. 2011）
    "ivol60",           # 60 日相对全池等权的残差波动（Ang et al. 2006）
    "illiq20",          # Amihud 非流动性：|r|/amount 20 日均值（Amihud 2002）
    "turn_abn20",       # 换手率 / 60 日均值（异常换手，Lee & Swaminathan 2000）
    "overnight20",      # 20 日隔夜复利（Lou et al. 2019；A 股隔夜溢价）
    "intraday20",       # 20 日日内复利（同上，资金属性相反）
    "tug20",            # 隔夜 − 日内（拉锯；券商 TOI 因子的简化版）
    "near_high250",     # nav / 250 日最高（52 周高点邻近度，George & Hwang 2004）
    "mom250_20",        # 12-1 动量（Jegadeesh & Titman 1993）
    "ret1",             # 1 日反转
    "amp20",            # 20 日平均振幅
    "close_pos20",      # 收盘在当日区间的位置（20 日均值）
    "upvol_ratio20",    # 上涨日成交量 / 下跌日成交量
    "downbeta60",       # 下行 beta（Ang, Chen & Xing 2006）
    "skew60",           # 60 日收益偏度（彩票偏好）
    "maxdd60",          # 距 60 日高点的回撤
    "gap_vol20",        # 隔夜收益波动
    "liq_shock20",      # 成交额 / 60 日均额（流动性冲击）
    "limit_cnt250",     # 250 日涨停次数（涨停基因）
    "asset_growth",     # 总资产同比（Cooper, Gulen & Schill 2008）
    "debt_growth",      # 负债同比（A 股 factor zoo 中显著，Luck duels 2026）
    "earn_consistency", # 近 8 个季度 YOYNI 为正的占比（盈利持续性）
    "fc_score",         # 业绩预告类型打分 × 时效衰减
    "fc_revision",      # 业绩预告变动幅度中值 × 时效衰减
]

# stage：个股时序（趋势位置）
STAGE_FACTORS = [
    "s_atr14",          # ATR/收盘（波动单位化的趋势尺度）
    "s_adx14",          # Wilder ADX（趋势强度）
    "s_pctb20",         # 布林带 %B（位置）
    "s_squeeze20",      # 布林带宽 / 250 日均宽（挤压）
    "s_donchian55",     # 55 日通道位置
    "s_dd120",          # 距 120 日高点回撤
    "s_vol_regime",     # 20 日波动 / 250 日波动（波动状态）
    "s_up_days20",      # 20 日上涨日占比
    "s_slope60",        # 60 日对数斜率（日均）
    "s_range_exp",      # 5 日真实波幅 / 20 日真实波幅（振幅扩张）
]

ALL_FACTORS = STOCK_FACTORS + STAGE_FACTORS

SRC_COLS = ["date", "code", "nav", "open", "high", "low", "close", "preclose",
            "volume", "amount", "turnover_rate", "pctChg", "is_suspended",
            "is_tradable", "is_limit_up", "peTTM", "pbMRQ",
            "fin_YOYAsset", "fin_YOYLiability"]

FC_TYPE_SCORE = {
    "预增": 1.0, "略增": 0.5, "续盈": 0.3, "扭亏": 1.0, "减亏": 0.5,
    "略减": -0.5, "预减": -1.0, "首亏": -1.0, "增亏": -1.0, "续亏": -1.0,
    "不确定": 0.0,
}
FC_HALF_LIFE = 90.0
FC_MAX_AGE = 200


def _pivot(df: pd.DataFrame, col: str) -> pd.DataFrame:
    return df.pivot(index="date", columns="code", values=col)


def _roll(w: pd.DataFrame, win: int, fn: str = "mean") -> pd.DataFrame:
    return getattr(w.rolling(win, min_periods=min_periods(win)), fn)()


def stock_factor_wide(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """输入 clean 日频面板（含 warmup），返回 {因子名: 宽表 date × code}。"""
    d = df[SRC_COLS].copy()
    d["date"] = d["date"].astype(str)
    d = d.sort_values(["code", "date"], kind="stable").reset_index(drop=True)

    nav = _pivot(d, "nav")
    r = nav.pct_change(fill_method=None)
    active = ~_pivot(d, "is_suspended").astype(bool)
    tradable = _pivot(d, "is_tradable").astype(bool)
    valid = active & tradable

    close = _pivot(d, "close")
    open_ = _pivot(d, "open")
    high = _pivot(d, "high")
    low = _pivot(d, "low")
    preclose = _pivot(d, "preclose")
    amount = _pivot(d, "amount").where(valid)
    volume = _pivot(d, "volume").where(valid)
    turn = _pivot(d, "turnover_rate").where(valid)
    limit_up = _pivot(d, "is_limit_up").astype(float).where(valid)

    r = r.where(valid)
    mkt = r.mean(axis=1)                       # 全池等权日收益（T 日收盘已知）
    mkt_w = pd.DataFrame(np.repeat(mkt.to_numpy()[:, None], r.shape[1], axis=1),
                         index=r.index, columns=r.columns)

    # 隔夜 / 日内：只用同日 open/close/preclose
    on = (open_ / preclose.replace(0, np.nan) - 1.0).where(valid)
    intra = (close / open_.replace(0, np.nan) - 1.0).where(valid)

    f: dict[str, pd.DataFrame] = {}
    f["max20"] = _roll(r, 20, "max")
    f["ivol60"] = _roll(r.sub(mkt, axis=0), 60, "std")
    f["illiq20"] = _roll((r.abs() / amount.replace(0, np.nan)) * 1e8, 20)
    f["turn_abn20"] = turn / _roll(turn, 60).replace(0, np.nan)
    f["overnight20"] = (1.0 + on.fillna(0.0)).rolling(20, min_periods=16).apply(np.prod, raw=True) - 1.0
    f["intraday20"] = (1.0 + intra.fillna(0.0)).rolling(20, min_periods=16).apply(np.prod, raw=True) - 1.0
    f["tug20"] = f["overnight20"] - f["intraday20"]
    f["near_high250"] = nav / _roll(nav, 250, "max").replace(0, np.nan)
    f["mom250_20"] = nav.shift(20) / nav.shift(250) - 1.0
    f["ret1"] = r
    f["amp20"] = _roll((high - low) / preclose.replace(0, np.nan), 20)
    rng = (high - low).replace(0, np.nan)
    f["close_pos20"] = _roll(((close - low) / rng).clip(0.0, 1.0), 20)
    vol_up, vol_dn = volume.where(r > 0, 0.0), volume.where(r < 0, 0.0)
    f["upvol_ratio20"] = (_roll(vol_up, 20, "sum") /
                          _roll(vol_dn, 20, "sum").replace(0, np.nan))
    down = mkt_w < 0
    cov = r.where(down).rolling(60, min_periods=20).cov(mkt_w.where(down))
    var = mkt_w.where(down).rolling(60, min_periods=20).var()
    f["downbeta60"] = cov / var.replace(0, np.nan)
    f["skew60"] = _roll(r, 60, "skew")
    f["maxdd60"] = nav / _roll(nav, 60, "max") - 1.0
    f["gap_vol20"] = _roll(on, 20, "std")
    f["liq_shock20"] = amount / _roll(amount, 60).replace(0, np.nan)
    f["limit_cnt250"] = _roll(limit_up.fillna(0.0), 250, "sum")

    # ---- stage：趋势位置
    tr = np.maximum(np.maximum((high - low), (high - preclose).abs()),
                    (low - preclose).abs()).where(valid)
    atr14 = _roll(tr, 14)
    f["s_atr14"] = atr14 / close.replace(0, np.nan)

    up_move, dn_move = high.diff(), -low.diff()
    plus_dm = up_move.where((up_move > dn_move) & (up_move > 0), 0.0)
    minus_dm = dn_move.where((dn_move > up_move) & (dn_move > 0), 0.0)
    atr_w = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    di_plus = 100.0 * plus_dm.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean() / atr_w.replace(0, np.nan)
    di_minus = 100.0 * minus_dm.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean() / atr_w.replace(0, np.nan)
    dx = 100.0 * (di_plus - di_minus).abs() / (di_plus + di_minus).replace(0, np.nan)
    f["s_adx14"] = dx.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()

    ma20 = _roll(nav, 20)
    sd20 = _roll(nav, 20, "std")
    upper, lower = ma20 + 2.0 * sd20, ma20 - 2.0 * sd20
    f["s_pctb20"] = ((nav - lower) / (upper - lower).replace(0, np.nan)).clip(-0.5, 1.5)
    bw = (upper - lower) / ma20.replace(0, np.nan)
    bw = bw.where(bw > 1e-6)                      # 常数窗：宽度→0，比值不可识别
    f["s_squeeze20"] = bw / _roll(bw, 250).replace(0, np.nan)
    lo55, hi55 = _roll(nav, 55, "min"), _roll(nav, 55, "max")
    span55 = hi55 - lo55
    span55 = span55.where(span55 / nav.abs().replace(0, np.nan) > 1e-6)
    pos55 = ((nav - lo55) / span55).clip(0.0, 1.0)
    f["s_donchian55"] = pos55.where(pos55.abs() > 1e-6, 0.0)
    f["s_dd120"] = nav / _roll(nav, 120, "max") - 1.0
    f["s_vol_regime"] = _roll(r, 20, "std") / _roll(r, 250, "std").replace(0, np.nan)
    f["s_up_days20"] = _roll((r > 0).astype(float).where(valid), 20)
    f["s_slope60"] = np.log(nav / nav.shift(60)) / 60.0
    f["s_range_exp"] = _roll(tr, 5) / _roll(tr, 20).replace(0, np.nan)
    return f


def wide_to_long(f: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """{因子: 宽表} → 长表 date/code + 因子列。"""
    frames = []
    for name, w in f.items():
        s = w.stack(future_stack=True)
        s.name = name
        frames.append(s)
    long = pd.concat(frames, axis=1)
    long.index.names = ["date", "code"]
    return long.reset_index()


# ---------------------------------------------------------------- 基本面（as-of）
def _finance_asof() -> pd.DataFrame:
    """盈利持续性（8 季正增长占比），按 pub_date 滚动、只在 pub_date 当日可知。"""
    con = ro_connect("finance")
    g = pd.read_sql_query(
        "select code, pub_date, stat_date, YOYNI from growth_ability "
        "where YOYNI is not null order by code, pub_date", con)
    con.close()
    g["pub_date"] = pd.to_datetime(g["pub_date"])
    g["YOYNI"] = pd.to_numeric(g["YOYNI"], errors="coerce")
    g = g.dropna(subset=["YOYNI"]).sort_values(["code", "pub_date"], kind="stable")
    pos = (g["YOYNI"] > 0).astype(float)
    g["earn_consistency"] = (pos.groupby(g["code"], sort=False)
                             .rolling(8, min_periods=4).mean()
                             .reset_index(level=0, drop=True))
    return g[["code", "pub_date", "earn_consistency"]]


def forecast_panel() -> pd.DataFrame:
    """业绩预告：baostock 历史 + 东财补充（data/supplement/forecast_eastmoney.parquet）。

    同一 (code, stat_date) 取最早公告版本（首次披露），避免用修订后的信息。
    """
    con = ro_connect("finance")
    f = pd.read_sql_query(
        "select code, pub_date, stat_date, profitForcastType as ftype, "
        "profitForcastChgPctUp as chg_up, profitForcastChgPctDwn as chg_dn "
        "from performance_forecast", con)
    con.close()
    f["pub_date"] = pd.to_datetime(f["pub_date"])
    f["stat_date"] = pd.to_datetime(f["stat_date"])
    supp = cfg.ROOT / "data" / "supplement" / "forecast_eastmoney.parquet"
    if supp.exists():
        s = pd.read_parquet(supp)
        s["pub_date"] = pd.to_datetime(s["pub_date"])
        s["stat_date"] = pd.to_datetime(s["stat_date"])
        f = pd.concat([f[["code", "pub_date", "stat_date", "ftype", "chg_up", "chg_dn"]],
                       s[["code", "pub_date", "stat_date", "ftype", "chg_up", "chg_dn"]]],
                      ignore_index=True)
    f = f.dropna(subset=["pub_date", "stat_date"])
    f = f.sort_values(["code", "stat_date", "pub_date", "ftype"], kind="stable")
    f = f.drop_duplicates(["code", "stat_date"], keep="first")
    f["fc_score_raw"] = f["ftype"].map(FC_TYPE_SCORE).fillna(0.0)
    mag = (pd.to_numeric(f["chg_up"], errors="coerce") +
           pd.to_numeric(f["chg_dn"], errors="coerce")) / 2.0
    f["fc_rev_raw"] = mag.clip(-300.0, 300.0) / 100.0
    return f[["code", "pub_date", "fc_score_raw", "fc_rev_raw"]].sort_values(
        ["pub_date", "code"], kind="stable")


def attach_fundamentals(daily: pd.DataFrame) -> pd.DataFrame:
    """把财务/预告 as-of 因子按 (code, date) 合并到长表。"""
    feat = daily[["date", "code"]].copy()
    feat["date"] = pd.to_datetime(feat["date"])
    feat = feat.sort_values(["date", "code"], kind="stable")

    ea = _finance_asof().sort_values(["pub_date"], kind="stable")
    feat = pd.merge_asof(feat, ea, left_on="date", right_on="pub_date", by="code",
                         direction="backward", allow_exact_matches=True)
    feat = feat.drop(columns=["pub_date"])

    fp = forecast_panel()
    feat = pd.merge_asof(feat, fp, left_on="date", right_on="pub_date", by="code",
                         direction="backward", allow_exact_matches=True)
    age = (feat["date"] - feat["pub_date"]).dt.days
    decay = np.exp(-age / FC_HALF_LIFE)
    feat["fc_score"] = (feat["fc_score_raw"] * decay).where(age <= FC_MAX_AGE)
    feat["fc_revision"] = (feat["fc_rev_raw"] * decay).where(age <= FC_MAX_AGE)

    base = daily[["date", "code", "fin_YOYAsset", "fin_YOYLiability"]].copy()
    base["date"] = base["date"].astype(str)
    feat["date"] = feat["date"].dt.strftime("%Y-%m-%d")
    out = base.merge(feat, on=["date", "code"], how="left")
    out = out.rename(columns={"fin_YOYAsset": "asset_growth",
                              "fin_YOYLiability": "debt_growth"})
    return out[["date", "code", "asset_growth", "debt_growth",
                "earn_consistency", "fc_score", "fc_revision"]]
