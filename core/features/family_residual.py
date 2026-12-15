from __future__ import annotations

import numpy as np
import pandas as pd

from config import pipeline as cfg


FEATS = ["beta_mkt_60", "beta_ind_60", "mom5_resid_bi", "mom20_resid_bi",
         "mom60_resid_bi", "mom20_resid_mkt", "resid_vol20"]
BETA_WIN = 60
# 60 日窗口内至少 40 个有效观测（停牌日屏蔽后窗口内会有缺口）
BETA_MIN_OBS = 40
WARMUP_DAYS = 150          # beta 60 + 动量 60 + 缓冲


def load_market_ret() -> pd.Series:
    m = pd.read_parquet(cfg.CLEAN_DIR / "market_daily.parquet", columns=["date", "mkt_ret_ew"])
    return m.set_index("date")["mkt_ret_ew"].sort_index()


def load_industry_ret() -> pd.DataFrame:
    rows = []
    for f in sorted(cfg.CLEAN_DIR.glob("daily_*.parquet")):
        c = pd.read_parquet(f, columns=["date", "pctChg", "industry_name", "is_tradable"])
        c = c[c["is_tradable"] == 1]
        rows.append(c.groupby(["date", "industry_name"], sort=False)["pctChg"].mean() / 100.0)
    s = pd.concat(rows).sort_index()
    return s.unstack("industry_name").sort_index().fillna(0.0)


def rolling_mom_on_log(logc: pd.Series, code: pd.Series, k: int) -> pd.Series:
    """按 code 对对数累加序列做 k 期差分 → 等价于 (1+r) 的 k 期比值。"""
    d = logc.groupby(code, sort=False).diff(k)
    return np.expm1(d)


def _roll_mean(s: pd.Series, code: pd.Series, win: int, minp: int) -> np.ndarray:
    """按 code 的滚动均值，结果按原 index 对齐（groupby.rolling 会重排，需 sort_index）。"""
    out = (s.groupby(code, sort=False).rolling(win, min_periods=minp).mean()
           .reset_index(level=0, drop=True).sort_index())
    return out.to_numpy(dtype="float64")


def _roll_std(s: pd.Series, code: pd.Series, win: int, minp: int) -> np.ndarray:
    out = (s.groupby(code, sort=False).rolling(win, min_periods=minp).std(ddof=0)
           .reset_index(level=0, drop=True).sort_index())
    return out.to_numpy(dtype="float64")


def compute(df: pd.DataFrame) -> pd.DataFrame:
    """df 需含 code/date/ret/ret_est/rm/ri/rm_est/ri_est（按 code,date 升序）。

    `*_est` 为**屏蔽停牌日**后的序列，用于 beta 估计；`ret/rm/ri` 为停牌记 0 的
    连续序列，用于残差与累计。beta 的分子与分母取自**同一个 60 日样本**：
    旧实现分子用个股时序、分母用行业自身的滚动方差，行业切换时（600645
    2012-12-31）β 会算到 1e6。
    """
    code = df["code"]
    ret = df["ret"]
    rm, ri = df["rm"], df["ri"]
    win, minp = BETA_WIN, BETA_MIN_OBS

    # ---- step1 市场 beta（同样本矩公式）----
    m_r = _roll_mean(df["ret_est"], code, win, minp)
    m_rm = _roll_mean(df["rm_est"], code, win, minp)
    m_rrm = _roll_mean(df["ret_est"] * df["rm_est"], code, win, minp)
    m_rm2 = _roll_mean(df["rm_est"] ** 2, code, win, minp)
    cov_m = m_rrm - m_r * m_rm
    var_m = m_rm2 - m_rm ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        df["beta_mkt_60"] = np.where(var_m > 1e-10,
                                      cov_m / np.where(var_m > 1e-10, var_m, np.nan), np.nan)
    e1 = ret - df["beta_mkt_60"] * rm
    e1_est = pd.Series(np.where(df["ret_est"].isna(), np.nan, e1), index=df.index)

    # ---- step2 行业 beta（同一样本，行业切换不再错配）----
    m_e = _roll_mean(e1_est, code, win, minp)
    ri_est = df["ri_est"].where(e1_est.notna())
    m_ri = _roll_mean(ri_est, code, win, minp)
    m_eri = _roll_mean(e1_est * ri_est, code, win, minp)
    m_ri2 = _roll_mean(ri_est ** 2, code, win, minp)
    cov_i = m_eri - m_e * m_ri
    var_i = m_ri2 - m_ri ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        df["beta_ind_60"] = np.where(var_i > 1e-10,
                                      cov_i / np.where(var_i > 1e-10, var_i, np.nan), np.nan)
    e2 = e1 - df["beta_ind_60"] * ri

    # 残差序列：停牌日记 0 残差（保持累计连续），波动率则把这些日排除
    e2_eff = np.where(df["ret_est"].isna(), 0.0, np.nan_to_num(e2, nan=0.0))
    e1_eff = np.where(df["ret_est"].isna(), 0.0, np.nan_to_num(e1, nan=0.0))

    # ---- 残差动量（对数累加差分）----
    logc_bi = np.log1p(np.clip(e2_eff, -0.5, None))
    logc_bi = pd.Series(logc_bi, index=df.index).groupby(code, sort=False).cumsum()
    for k in (5, 20, 60):
        df[f"mom{k}_resid_bi"] = np.expm1(logc_bi.groupby(code, sort=False).diff(k))

    logc_m = np.log1p(np.clip(e1_eff, -0.5, None))
    logc_m = pd.Series(logc_m, index=df.index).groupby(code, sort=False).cumsum()
    df["mom20_resid_mkt"] = np.expm1(logc_m.groupby(code, sort=False).diff(20))

    # ---- 残差波动：只用非停牌日 ----
    e2_est = pd.Series(np.where(df["ret_est"].isna(), np.nan, e2_eff), index=df.index)
    df["resid_vol20"] = _roll_std(e2_est, code, 20, 15)
    return df


def daily_stats(mat: pd.DataFrame) -> pd.DataFrame:
    """列级滚动统计（每列一条独立序列，不跨列滚动）。"""
    mean = mat.rolling(BETA_WIN, min_periods=BETA_WIN).mean().stack(future_stack=True)
    var = mat.rolling(BETA_WIN, min_periods=BETA_WIN).var(ddof=0).stack(future_stack=True)
    st = pd.DataFrame({"mean": mean, "var": var}).reset_index()
    st.columns = ["date", "industry_name", "mean", "var"]
    return st


def check_scale_invariance(sample: pd.DataFrame) -> dict:
    """尺度不变硬约束的**链路级**验证。

    A′ 族特征建立在 pctChg 之上。nav 乘常数 c 后，nav 的 pct_change 不变
    （(c·nav).diff()/(c·nav).shift() = nav.diff()/nav.shift()），因此特征不变。
    这里构造 nav' = 7.3·nav 重算收益序列，验证特征确实不依赖 nav 的绝对水平。
    """
    s = sample.copy()
    nav = (1.0 + s["ret"]).groupby(s["code"], sort=False).cumprod()
    nav2 = 7.3 * nav
    ret2 = nav2.groupby(s["code"], sort=False).pct_change()
    # 每组首行 pct_change 无定义（cumprod 起点），用原值回填后应逐行一致
    first_idx = s.groupby("code", sort=False).head(1).index
    ret2 = ret2.copy()
    ret2.loc[first_idx] = s.loc[first_idx, "ret"].to_numpy()
    dmax = float((ret2 - s["ret"]).abs().max())
    if dmax > 1e-9:
        raise AssertionError(f"nav 缩放后收益序列发生变化：{dmax:.3e}")
    s2 = s.copy()
    s2["ret"] = ret2
    s2["ret_est"] = np.where(s2["susp"], np.nan, ret2)
    a = compute(s)[FEATS]
    b = compute(s2)[FEATS]
    rel = {}
    for c in FEATS:
        da = a[c].to_numpy(dtype=float)
        db = b[c].to_numpy(dtype=float)
        denom = float(np.nanmax(np.abs(da)))
        if not np.isfinite(denom) or denom == 0:
            denom = 1.0
        rel[c] = float(np.nanmax(np.abs(da - db)) / denom)
        if rel[c] > 1e-8:
            raise AssertionError(f"尺度不变校验失败 {c}: {rel[c]:.3e}")
    return {c: float(f"{v:.2e}") for c, v in rel.items()}


