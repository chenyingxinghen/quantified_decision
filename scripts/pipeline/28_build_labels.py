"""构建事件标签层（01 §2.2 定案口径；2026-12-03 四处偏差修正）。

标签定义
--------
- 信号日 T：只用 T 日及之前信息，T 日收盘产生信号。
- 入场：T+1 日收盘，要求 `is_tradable & is_buyable`（一字涨停不可买）。
- 持有期：T+1 ~ T+7（最多 7 个交易日，D3 删失上限）。
- **A 股 T+1 制度**：T+1 收盘买入当日不可卖出，最早 T+2 卖出；出场检查从 k=2 开始。
- 出场触发（任一，按日序首个命中）：
  - R1：个股 nav 由上向下穿越自身 MA20；
  - R2：连续 3 日相对所属交易块超额为负；
  - R3：持有满 7 个交易日（删失）。
- **不可卖顺延**：触发日 `is_sellable=0`（停牌/一字跌停）时冻结持仓，顺延到最近可卖日；
  T+7 仍不可卖 → `is_stuck=1`、`is_censored=1`、`exit_reason=R3_STUCK`（按 T+7 估值，训练时剔除）。
- `event_return` = nav_exit / nav_entry − 1（T+1 收盘入场，收益覆盖 T+2..exit）。
- `event_return_resid` = event_return − β_mkt(T)·市场持有期收益 − **β_blk(T)**·块持有期收益。
  - β_blk 为**个股对所属交易块收益**的 60 日滚动 OLS beta（与本标签同一基准，T 日及之前估计）；
  - 市场/块持有期收益窗口 = T+2..exit，与个股收益窗口**严格对齐**（不含 T+1 当日）。
- `is_censored`、`hold_days`、`exit_reason`、`entry_date`、`exit_date`。

时点纪律
--------
- 所有前移按**全市场交易日历**推进（个股缺行先补齐），不使用个股行号数天；
- 输出行要求 T+7 完整可观测（末尾不足 7 日的信号丢弃，不猜）；
- 出场只用 T+1..T+7 已实现价格，属训练标签，绝不进特征。

Stage 1 口径
------------
事件入场触发含「阶段=启动/延续 且 趋势强度>阈值」，阶段标注器（§2.3）未实现。
Stage 1 采用全截面候选池：每个交易日、每只可交易股票都是潜在样本。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("G:/ai_proj/quantified_research")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import pipeline as cfg  # noqa: E402
from scripts import common  # noqa: E402

LOG = common.get_logger("build_labels", "build_labels.log")

MAX_HOLD = 7          # D3
MA_WIN = 20           # R1 的 MA20
BETA_WIN = 60         # β 估计窗口
BLOCK_NEG_DAYS = 3    # R2 连续负超额天数

CLEAN_COLS = ["code", "date", "nav", "pctChg", "is_tradable", "is_buyable",
              "is_sellable", "is_suspended", "is_new", "is_outlier", "industry_name"]


def _read_window(year: int) -> pd.DataFrame:
    """读 year-1 / year / year+1 三年 clean + 市场 beta，保证 MA20 与未来 7 日连续。"""
    parts = []
    for y in (year - 1, year, year + 1):
        p = cfg.CLEAN_DIR / f"daily_{y}.parquet"
        if p.exists():
            parts.append(pd.read_parquet(p, columns=CLEAN_COLS))
    df = pd.concat(parts, ignore_index=True)
    df = df.drop_duplicates(["code", "date"], keep="last").sort_values(["code", "date"])
    return df


def _reindex_gaps(df: pd.DataFrame) -> pd.DataFrame:
    """把个别缺行的个股补齐到全市场交易日历，使 shift(-k) 严格等于第 k 个交易日。

    只对存在跳日的 code 补行（绝大多数 code 连续，不动）。补行原则：
    nav / industry_name / beta 前向填充；pctChg 填 0（停牌）；交易标志填 False。
    """
    df = df.sort_values(["code", "date"]).reset_index(drop=True)
    cal = np.array(sorted(df["date"].unique()))
    pos = {d: i for i, d in enumerate(cal)}
    df["_p"] = df["date"].map(pos).astype("int32")
    df["_gap"] = df.groupby("code", sort=False)["_p"].diff()
    bad = df.loc[df["_gap"] > 1, "code"].unique()
    if len(bad) == 0:
        return df.drop(columns=["_gap"])

    LOG.info("  补齐跳日个股 %d 只 / 共 %d 只", len(bad), df["code"].nunique())
    parts = [df[~df["code"].isin(bad)].drop(columns=["_gap"])]
    for code, g in df[df["code"].isin(bad)].groupby("code", sort=False):
        g = g.sort_values("_p").drop(columns=["_gap"])
        lo, hi = int(g["_p"].min()), int(g["_p"].max())
        full = pd.DataFrame({"_p": np.arange(lo, hi + 1, dtype="int32")})
        g2 = full.merge(g, on="_p", how="left")
        g2["code"] = code
        g2["date"] = [cal[p] for p in g2["_p"]]
        for c in ["nav", "industry_name"]:
            g2[c] = g2[c].ffill()
        g2["pctChg"] = g2["pctChg"].fillna(0.0)
        for c in ["is_tradable", "is_buyable", "is_sellable", "is_suspended",
                  "is_new", "is_outlier"]:
            g2[c] = g2[c].fillna(False).astype(bool)
        parts.append(g2)
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(["code", "_p"]).reset_index(drop=True)


def _attach_block(df: pd.DataFrame) -> pd.DataFrame:
    """周频行业→块归属 as-of 前向填充到日频；块收益由**块内个股等权**自算。

    不用 `block_ret.parquet`：该表只覆盖当日活跃块，缺失经填充后会退化成 `−市场`，
    使块 β 系统性为负。自算块收益与个股收益同源、无缺失，且与 β 估计同一基准。
    """
    ib = pd.read_parquet(cfg.BLOCKS_DIR / "industry_block.parquet")
    ib["block_id"] = ib["block_id"].astype("int64")

    cal = pd.Index(sorted(df["date"].unique()))
    wide = (ib.pivot_table(index="date", columns="industry_name", values="block_id", aggfunc="last")
              .reindex(cal).ffill())
    daily_ib = (wide.stack().rename("block_id").reset_index()
                    .rename(columns={"level_0": "date", "level_1": "industry_name"}))
    daily_ib = daily_ib.dropna(subset=["block_id"])
    daily_ib["block_id"] = daily_ib["block_id"].astype("int64")

    df = df.merge(daily_ib, on=["date", "industry_name"], how="left")
    # 块内等权日收益（leave-one-out）。两个稳健性约束：
    #  ① 剔除次新股与异常值（否则单只 70% 日波动的次新股会污染块均值与 β）；
    #  ② 块内有效样本 <10 时 LOO 方差趋零、β 会爆炸 → 置 NaN，β 退化为只用市场剥离。
    pc = df["pctChg"].clip(-21.0, 21.0).fillna(0.0)
    keep = ~df["is_new"].fillna(False).to_numpy() & ~df["is_outlier"].fillna(False).to_numpy()
    pcm = pd.Series(np.where(keep, pc, np.nan), index=df.index)
    gb = pcm.groupby([df["date"], df["block_id"]])
    s, c = gb.transform("sum"), gb.transform("count")
    loo = (s - pcm) / (c - 1).clip(lower=1) / 100.0
    # 退化块（覆盖 >50% 当日市场，块收益≈市场收益）不提供增量信息 → 置 NaN
    tot = df.groupby("date")["code"].transform("size")
    blk = np.where((c >= 10) & (c / tot <= 0.5), loo, np.nan)

    # 回退：交易块退化时用**同行业等权收益**（R2 与 β 仍共用同一基准列）
    gi = pcm.groupby([df["date"], df["industry_name"]])
    si, ci = gi.transform("sum"), gi.transform("count")
    ind = np.where(ci >= 10, (si - pcm) / (ci - 1).clip(lower=1) / 100.0, np.nan)

    df["block_ret"] = np.where(np.isfinite(blk), blk, ind)
    df["block_src"] = np.where(np.isfinite(blk), "block",
                               np.where(np.isfinite(ind), "industry", "none"))
    mk = pd.read_parquet(cfg.CLEAN_DIR / "market_daily.parquet", columns=["date", "mkt_ret_ew"])
    df = df.merge(mk, on="date", how="left")
    return df.sort_values(["code", "date"]).reset_index(drop=True)


def _rolling_beta_joint(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """个股对【市场 + 所属交易块超额】的 60 日滚动 beta（T 日及之前）。

    为什么用块**超额**而非块绝对收益：块绝对收益与市场相关 0.656，直接两因子分解
    会把市场成分扣两次（实测两系数相关 −0.98、量级爆炸）。块超额 `b − m` 与市场
    相关仅 −0.066，近似正交，单变量估计稳定。

      β_mkt = cov(y, m) / var(m)
      β_blk = cov(y, b−m) / var(b−m)
      resid = y − β_mkt·m − β_blk·(b−m) = y − (β_mkt−β_blk)·m − β_blk·b

    因此输出 coef_m = β_mkt − β_blk、coef_b = β_blk，使
    `resid = ret − coef_m·mkt_hold − coef_b·block_hold`（与设计公式同形）。
    """
    # 收益缩尾 + 剔除次新/异常观测：β 是训练目标的构成，必须稳健
    y = df["pctChg"].clip(-21.0, 21.0).fillna(0.0).to_numpy(dtype="float64") / 100.0
    m = df["mkt_ret_ew"].to_numpy(dtype="float64")
    b = df["block_ret"].to_numpy(dtype="float64")
    ex = b - m
    obs_ok = (~df["is_new"].fillna(False).to_numpy()
              & ~df["is_outlier"].fillna(False).to_numpy())
    valid = np.isfinite(ex) & np.isfinite(m) & obs_ok
    n = len(df)
    out_m = np.full(n, np.nan)
    out_b = np.full(n, np.nan)
    codes = df["code"].to_numpy()
    idx = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1], True])
    w = BETA_WIN

    def _roll_sum(x: np.ndarray) -> np.ndarray:
        c = np.concatenate([[0.0], np.cumsum(x)])
        out = np.full(len(x), np.nan)
        out[w - 1:] = c[w:] - c[:-w]
        return out

    for a, e in zip(idx[:-1], idx[1:]):
        if e - a < w:
            continue
        yy = y[a:e]
        mm = np.nan_to_num(m[a:e])
        ee = np.nan_to_num(ex[a:e])
        vv = valid[a:e].astype("float64")
        n_eff = _roll_sum(vv)
        smm = _roll_sum(mm * mm * vv)
        see = _roll_sum(ee * ee * vv)
        smy = _roll_sum(mm * yy * vv)
        sey = _roll_sum(ee * yy * vv)
        with np.errstate(invalid="ignore", divide="ignore"):
            b_mkt = smy / smm
            b_blk = sey / see
            coef_m = b_mkt - b_blk
        # 块超额日波动 < 0.1%（see/n_eff < 1e-6）时 β 不可识别，置 NaN（退化为只用市场剥离）
        bad = (~np.isfinite(b_mkt) | ~np.isfinite(b_blk) | (n_eff < 40)
               | (smm <= 0) | (see / np.maximum(n_eff, 1) < 1e-6))
        b_blk = np.where(bad, np.nan, b_blk)
        coef_m = np.where(bad, np.nan, coef_m)
        out_m[a:e] = coef_m
        out_b[a:e] = b_blk
    return out_m, out_b


def _forward(df: pd.DataFrame, col: str, kmax: int) -> list[pd.Series]:
    """按 code 分组取未来第 0..kmax 行（reindex 后行号 = 交易日）。"""
    g = df.groupby("code", sort=False)[col]
    out = [df[col]]
    for k in range(1, kmax + 1):
        out.append(g.shift(-k))
    return out


def build_year(year: int) -> pd.DataFrame:
    df = _read_window(year)
    df = _reindex_gaps(df)
    df = _attach_block(df)

    df["ma20"] = (df.groupby("code", sort=False)["nav"]
                    .transform(lambda s: s.rolling(MA_WIN, min_periods=MA_WIN).mean()))
    df["beta_mkt_60"], df["beta_blk_60"] = _rolling_beta_joint(df)
    df["excess"] = df["pctChg"] / 100.0 - df["block_ret"]

    nav1_7 = _forward(df, "nav", MAX_HOLD)[1:]
    ma1_7 = _forward(df, "ma20", MAX_HOLD)[1:]
    ex1_7 = _forward(df, "excess", MAX_HOLD)[1:]
    sell1_7 = _forward(df, "is_sellable", MAX_HOLD)[1:]
    # 残差基准与个股收益窗口对齐：个股收益 = T+2..exit，故基准也从 T+2 起
    mkt2_7 = _forward(df, "mkt_ret_ew", MAX_HOLD)[2:]
    blk2_7 = _forward(df, "block_ret", MAX_HOLD)[2:]

    n = len(df)
    nav_mat = np.column_stack([s.to_numpy(dtype="float64") for s in nav1_7])
    ma_mat = np.column_stack([s.to_numpy(dtype="float64") for s in ma1_7])
    ex_mat = np.column_stack([s.to_numpy(dtype="float64") for s in ex1_7])
    sell_mat = np.column_stack([s.fillna(False).to_numpy(dtype=bool) for s in sell1_7])

    # 触发矩阵（k=1 不可卖，恒 False）
    trig = np.zeros((n, MAX_HOLD), dtype=bool)
    for k in range(2, MAX_HOLD + 1):
        prev_nav, prev_ma = nav_mat[:, k - 2], ma_mat[:, k - 2]
        cur_nav, cur_ma = nav_mat[:, k - 1], ma_mat[:, k - 1]
        r1 = (prev_nav >= prev_ma) & (cur_nav < cur_ma) & np.isfinite(prev_ma) & np.isfinite(cur_ma)
        r2 = ((ex_mat[:, k - 3] < 0) & (ex_mat[:, k - 2] < 0) & (ex_mat[:, k - 1] < 0)
              if k >= BLOCK_NEG_DAYS else np.zeros(n, dtype=bool))
        trig[:, k - 1] = r1 | r2

    has = trig.any(axis=1)
    raw = np.where(has, trig.argmax(axis=1) + 1, MAX_HOLD)   # 触发日 or T+7

    # 不可卖顺延：next_sell[k] = 最小的 j>=k 且可卖，否则 -1
    next_sell = np.full((n, MAX_HOLD + 2), -1, dtype="int16")
    for k in range(MAX_HOLD, 0, -1):
        ok = sell_mat[:, k - 1]
        next_sell[:, k] = np.where(ok, k, next_sell[:, k + 1])
    exit_k = next_sell[np.arange(n), raw]
    stuck = exit_k < 0
    exit_k = np.where(stuck, MAX_HOLD, exit_k)

    rows = np.arange(n)
    exit_nav = nav_mat[rows, exit_k - 1]
    # 完整窗口：T+7 必须可观测
    valid = (np.isfinite(nav_mat[:, MAX_HOLD - 1]) & np.isfinite(nav_mat[:, 0])
             & (nav_mat[:, 0] > 0))
    event_return = exit_nav / nav_mat[:, 0] - 1.0

    def _hold_ret(mats: list[pd.Series]) -> np.ndarray:
        """mats = T+2..T+7；exit_k=2 时取第 1 个（T+2）。"""
        m = np.column_stack([s.to_numpy(dtype="float64") for s in mats])
        m = np.where(np.isfinite(m), m, 0.0)
        cp = np.cumprod(1.0 + m, axis=1)
        return cp[rows, np.clip(exit_k - 2, 0, MAX_HOLD - 2)] - 1.0

    mkt_hold = _hold_ret(mkt2_7)
    blk_hold = _hold_ret(blk2_7)
    beta_m = np.nan_to_num(df["beta_mkt_60"].to_numpy(dtype="float64"), nan=0.0)
    beta_b = np.nan_to_num(df["beta_blk_60"].to_numpy(dtype="float64"), nan=0.0)
    resid = event_return - beta_m * mkt_hold - beta_b * blk_hold

    # 出场原因
    r1_hit = np.zeros(n, dtype=bool)
    r2_hit = np.zeros(n, dtype=bool)
    for k in range(2, MAX_HOLD + 1):
        prev_nav, prev_ma = nav_mat[:, k - 2], ma_mat[:, k - 2]
        r1 = (prev_nav >= prev_ma) & (nav_mat[:, k - 1] < ma_mat[:, k - 1])
        r2 = ((ex_mat[:, k - 3] < 0) & (ex_mat[:, k - 2] < 0) & (ex_mat[:, k - 1] < 0)) \
            if k >= BLOCK_NEG_DAYS else np.zeros(n, bool)
        hit = (raw == k) & has
        r1_hit |= hit & r1
        r2_hit |= hit & r2 & ~r1
    reason = np.where(stuck, "R3_STUCK",
                      np.where(~has, "R3", np.where(r1_hit, "R1", np.where(r2_hit, "R2", "R1/R2"))))

    # 入场可交易性取 T+1
    trad1 = _forward(df, "is_tradable", 1)[1].fillna(False).to_numpy(dtype=bool)
    buy1 = _forward(df, "is_buyable", 1)[1].fillna(False).to_numpy(dtype=bool)

    dts = df.groupby("code", sort=False)["date"]
    date_mat = np.column_stack([dts.shift(-k).to_numpy(dtype=object)
                                for k in range(1, MAX_HOLD + 1)])

    out = pd.DataFrame({
        "code": df["code"].to_numpy(), "date": df["date"].to_numpy(),
        "entry_date": dts.shift(-1).to_numpy(dtype=object),
        "exit_date": date_mat[rows, exit_k - 1],
        "hold_days": exit_k,
        "event_return": event_return,
        "event_return_resid": resid,
        "is_censored": ((~has) | stuck).astype("int8"),
        "is_stuck": stuck.astype("int8"),
        "exit_reason": reason,
        "beta_mkt_60": beta_m,
        "beta_blk_60": beta_b,
        "mkt_ret_hold": mkt_hold,
        "block_ret_hold": blk_hold,
        "block_src": df["block_src"].to_numpy(dtype=object),
        "can_enter": trad1 & buy1,
    })
    out = out[valid & out["can_enter"].to_numpy()]
    out = out[out["date"].str[:4] == str(year)].reset_index(drop=True)
    return out


def main() -> int:
    t0 = time.time()
    cfg.LABELS_DIR.mkdir(parents=True, exist_ok=True)
    years = [int(p.stem.split("_")[1]) for p in sorted(cfg.CLEAN_DIR.glob("daily_*.parquet"))]
    total = 0
    stats = {}
    for y in years:
        d = build_year(y)
        d.to_parquet(cfg.LABELS_DIR / f"labels_{y}.parquet", engine="pyarrow",
                     compression="zstd", index=False)
        total += len(d)
        stats[y] = {
            "rows": int(len(d)),
            "censored_rate": round(float(d["is_censored"].mean()), 6) if len(d) else None,
            "stuck_rate": round(float(d["is_stuck"].mean()), 6) if len(d) else None,
            "mean_event_return": round(float(d["event_return"].mean()), 6) if len(d) else None,
            "mean_hold_days": round(float(d["hold_days"].mean()), 3) if len(d) else None,
        }
        LOG.info("%d: %d 行 | 删失 %.1f%% | 卡死 %.2f%% | 平均持有 %.2f 日 | 均收益 %.4f%%",
                 y, len(d), 100 * (d["is_censored"].mean() if len(d) else 0),
                 100 * (d["is_stuck"].mean() if len(d) else 0),
                 d["hold_days"].mean() if len(d) else 0,
                 100 * (d["event_return"].mean() if len(d) else 0))

    common.write_manifest("labels", {
        "definition": {
            "signal": "T 日收盘", "entry": "T+1 收盘（is_tradable & is_buyable）",
            "t_plus_1_rule": "T+1 买入当日不可卖，最早 T+2 卖出",
            "max_hold": MAX_HOLD,
            "exit_rules": ["R1: nav 下穿自身 MA20", "R2: 连续3日块超额<0",
                           "R3: 满7日删失"],
            "unsellable_policy": "触发日不可卖则顺延至最近可卖日；T+7 仍不可卖 → is_stuck=1",
            "target": "event_return / event_return_resid",
            "resid_benchmark": "市场/块收益窗口与个股收益对齐（T+2..exit）；β_blk 为对交易块的 60 日滚动 beta",
        },
        "stage1_scope": "全截面候选池（L1 阶段标注器未实现，入场未按 stage 收窄）",
        "purge_note": "标签最长 7 个交易日；按信号日切分时需按 exit_date 过滤，避免跨 split 泄漏",
        "years": years, "total_rows": int(total), "per_year": stats,
    })
    LOG.info("完成：%d 年 / %d 行 / %.1fs → %s", len(years), total, time.time() - t0, cfg.LABELS_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
