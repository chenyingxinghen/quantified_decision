from __future__ import annotations

import numpy as np
import pandas as pd

from config import labels as lb, pipeline as cfg

CLEAN_COLS = [
    "code", "date", "open", "high", "low", "close", "preclose", "pctChg",
    "nav", "is_tradable", "is_buyable", "is_sellable", "is_suspended",
    "is_new", "is_outlier", "industry_name",
]
STAGE_CODE = {s: i for i, s in enumerate(lb.STAGES)}


def read_event_window(year: int, end: str | None = None) -> pd.DataFrame:
    parts = []
    for y in (year - 1, year, year + 1):
        if end is not None and y > int(end[:4]):
            break
        p = cfg.CLEAN_DIR / f"daily_{y}.parquet"
        if p.exists():
            parts.append(pd.read_parquet(p, columns=CLEAN_COLS,
                                         filters=None if end is None else [("date", "<=", end)]))
    if not parts:
        return pd.DataFrame()
    return (pd.concat(parts, ignore_index=True)
            .drop_duplicates(["code", "date"], keep="last")
            .sort_values(["code", "date"]).reset_index(drop=True))


def reindex_gaps(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["code", "date"]).reset_index(drop=True)
    cal = np.array(sorted(df["date"].unique()))
    pos = {d: i for i, d in enumerate(cal)}
    df["_p"] = df["date"].map(pos).astype("int32")
    gap = df.groupby("code", sort=False)["_p"].diff()
    bad = df.loc[gap > 1, "code"].unique()
    if len(bad) == 0:
        return df
    parts = [df[~df["code"].isin(bad)]]
    for code, g in df[df["code"].isin(bad)].groupby("code", sort=False):
        g = g.sort_values("_p")
        full = pd.DataFrame({"_p": np.arange(int(g["_p"].min()), int(g["_p"].max()) + 1)})
        g2 = full.merge(g, on="_p", how="left")
        g2["code"] = code
        g2["date"] = [cal[p] for p in g2["_p"]]
        for c in ["nav", "close", "high", "low", "preclose", "industry_name"]:
            g2[c] = g2[c].ffill()
        g2["is_suspended"] = g2["is_suspended"].fillna(True).astype("int8")
        g2["pctChg"] = g2["pctChg"].where(~g2["is_suspended"].astype(bool))
        for c in ["is_tradable", "is_buyable", "is_sellable", "is_new", "is_outlier"]:
            g2[c] = g2[c].fillna(False).astype("int8")
        parts.append(g2)
    return (pd.concat(parts, ignore_index=True)
            .sort_values(["code", "_p"]).drop(columns=["_p"]).reset_index(drop=True))


def attach_block(df: pd.DataFrame) -> pd.DataFrame:
    horizon = str(df["date"].max())
    ib = pd.read_parquet(cfg.BLOCKS_DIR / "industry_block.parquet", filters=[("date", "<=", horizon)])
    ib["block_id"] = ib["block_id"].astype("int64")
    cal = pd.Index(sorted(df["date"].unique()))
    wide = (ib.pivot_table(index="date", columns="industry_name", values="block_id",
                           aggfunc="last").reindex(cal).ffill())
    daily = (wide.stack().rename("block_id").reset_index()
             .rename(columns={"level_0": "date", "level_1": "industry_name"}))
    daily = daily.dropna(subset=["block_id"])
    daily["block_id"] = daily["block_id"].astype("int64")
    df = df.merge(daily, on=["date", "industry_name"], how="left")

    pc = df["pctChg"].clip(-21.0, 21.0).fillna(0.0)
    keep = (~df["is_new"].fillna(False).to_numpy(dtype=bool)
            & ~df["is_outlier"].fillna(False).to_numpy(dtype=bool)
            & ~df["is_suspended"].fillna(True).to_numpy(dtype=bool) & df["pctChg"].notna().to_numpy())
    pcm = pd.Series(np.where(keep, pc, np.nan), index=df.index)
    gb = pcm.groupby([df["date"], df["block_id"]])
    s, c = gb.transform("sum"), gb.transform("count")
    loo = (s - pcm) / (c - 1).clip(lower=1) / 100.0
    tot = df.groupby("date")["code"].transform("size")
    blk = np.where((c >= 10) & (c / tot <= 0.5), loo, np.nan)

    gi = pcm.groupby([df["date"], df["industry_name"]])
    si, ci = gi.transform("sum"), gi.transform("count")
    ind = np.where(ci >= 10, (si - pcm) / (ci - 1).clip(lower=1) / 100.0, np.nan)
    df["block_ret"] = np.where(np.isfinite(blk), blk, ind)
    df["block_src"] = np.where(np.isfinite(blk), "block",
                               np.where(np.isfinite(ind), "industry", "none"))
    mk = pd.read_parquet(cfg.CLEAN_DIR / "market_daily.parquet", columns=["date", "mkt_ret_ew"],
                         filters=[("date", "<=", horizon)])
    return df.merge(mk, on="date", how="left").sort_values(["code", "date"]).reset_index(drop=True)


def rolling_beta_joint(g: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    y = g["pctChg"].clip(-21.0, 21.0).to_numpy(float) / 100.0
    m = g["mkt_ret_ew"].to_numpy(float)
    b = g["block_ret"].to_numpy(float)
    ex = b - m
    ok = (~g["is_new"].fillna(False).to_numpy(dtype=bool)
          & ~g["is_outlier"].fillna(False).to_numpy(dtype=bool))
    valid = (np.isfinite(y) & np.isfinite(ex) & np.isfinite(m) & ok
             & ~g["is_suspended"].fillna(True).to_numpy(dtype=bool))
    y, m, ex = (np.where(valid, a, 0.0) for a in (y, m, ex))
    n = len(g)
    out_m = np.full(n, np.nan)
    out_b = np.full(n, np.nan)
    w = lb.BETA_WIN

    def roll_sum(x: np.ndarray) -> np.ndarray:
        c = np.concatenate([[0.0], np.cumsum(x)])
        out = np.full(len(x), np.nan)
        out[w - 1:] = c[w:] - c[:-w]
        return out

    vv = valid.astype(float)
    smm = roll_sum(np.nan_to_num(m) ** 2 * vv)
    see = roll_sum(np.nan_to_num(ex) ** 2 * vv)
    smy = roll_sum(np.nan_to_num(m) * y * vv)
    sey = roll_sum(np.nan_to_num(ex) * y * vv)
    neff = roll_sum(vv)
    with np.errstate(invalid="ignore", divide="ignore"):
        bm = smy / smm
        bb = sey / see
        coef_m = bm - bb
    bad = (~np.isfinite(bm) | ~np.isfinite(bb) | (neff < lb.BETA_MIN_OBS)
           | (smm <= 0) | (see / np.maximum(neff, 1) < 1e-6))
    out_m = np.where(bad, np.nan, coef_m)
    out_b = np.where(bad, np.nan, bb)
    return out_m, out_b


def zigzag_stages(g: pd.DataFrame) -> np.ndarray:
    """事后趋势段标注，输出 lb.STAGES 的整数编码。"""
    nav = g["nav"].to_numpy(float)
    close = g["close"].to_numpy(float)
    high = g["high"].to_numpy(float)
    low = g["low"].to_numpy(float)
    pre = g["preclose"].to_numpy(float)
    n = len(g)
    stages = np.zeros(n, dtype=np.int8)  # FLAT

    tr = np.maximum.reduce([high - low, np.abs(high - pre), np.abs(low - pre)])
    atr = pd.Series(tr).rolling(lb.ATR_WIN, min_periods=int(lb.ATR_WIN * 0.8)).mean().to_numpy()
    thr = np.where(np.isfinite(atr) & (close > 0), lb.ZIGZAG_ATR_MULT * atr / close, np.nan)
    thr = np.clip(thr, lb.ZIGZAG_THR_MIN, lb.ZIGZAG_THR_MAX)

    valid = np.isfinite(nav) & np.isfinite(thr) & (nav > 0)
    idx0 = int(np.flatnonzero(valid)[0]) if valid.any() else -1
    if idx0 < 0 or n - idx0 < 3:
        return stages

    pivots: list[tuple[int, float]] = [(idx0, float(nav[idx0]))]
    trend = 0
    hi_i = lo_i = idx0
    hi_v = lo_v = float(nav[idx0])
    ext_i, ext_v = idx0, float(nav[idx0])

    for i in range(idx0 + 1, n):
        x = nav[i]
        t = thr[i]
        if not np.isfinite(x) or not np.isfinite(t) or x <= 0:
            continue
        if trend == 0:
            if x > hi_v:
                hi_i, hi_v = i, float(x)
            if x < lo_v:
                lo_i, lo_v = i, float(x)
            if x >= lo_v * (1.0 + t):
                pivots.append((lo_i, lo_v))
                trend = 1
                ext_i, ext_v = hi_i, hi_v
            elif x <= hi_v * (1.0 - t):
                pivots.append((hi_i, hi_v))
                trend = -1
                ext_i, ext_v = lo_i, lo_v
        elif trend == 1:
            if x > ext_v:
                ext_i, ext_v = i, float(x)
            elif x <= ext_v * (1.0 - t):
                pivots.append((ext_i, ext_v))
                trend = -1
                ext_i, ext_v = i, float(x)
        else:
            if x < ext_v:
                ext_i, ext_v = i, float(x)
            elif x >= ext_v * (1.0 + t):
                pivots.append((ext_i, ext_v))
                trend = 1
                ext_i, ext_v = i, float(x)

    # 末端未确认段用最后一个有效点作为终点，确保目标年最后一段也有阶段标签。
    last = n - 1
    if np.isfinite(nav[last]) and nav[last] > 0 and (not pivots or pivots[-1][0] != last):
        pivots.append((last, float(nav[last])))
    pivots = sorted(set(pivots))

    for (a_i, a_v), (b_i, b_v) in zip(pivots[:-1], pivots[1:]):
        if b_i <= a_i:
            continue
        amp = abs(b_v / a_v - 1.0) if a_v > 0 else 0.0
        if amp < lb.STAGE_MIN_AMP:
            continue
        up = b_v > a_v
        span = (b_v - a_v) if up else (a_v - b_v)
        for i in range(a_i, b_i + 1):
            x = nav[i]
            if not np.isfinite(x) or span <= 0:
                continue
            prog = (x - a_v) / span if up else (a_v - x) / span
            prog = float(np.clip(prog, 0.0, 1.0))
            if up:
                stages[i] = (STAGE_CODE["UP_START"] if prog < 0.3 else
                             STAGE_CODE["UP_CONT"] if prog < 0.7 else
                             STAGE_CODE["UP_LATE"])
            else:
                stages[i] = (STAGE_CODE["DOWN_START"] if prog < 0.3 else
                             STAGE_CODE["DOWN_CONT"] if prog < 0.7 else
                             STAGE_CODE["DOWN_LATE"])
    return stages


def event_for_signal(
    i: int, nav: np.ndarray, ma: np.ndarray, ex: np.ndarray, sell: np.ndarray,
    stage: np.ndarray, pct: np.ndarray, mkt: np.ndarray, blk: np.ndarray,
    beta_m: float, beta_b: float, dates: np.ndarray,
) -> dict:
    entry = i + 1
    if entry >= len(nav) or not np.isfinite(nav[entry]) or nav[entry] <= 0:
        return {}
    last = min(len(nav) - 1, i + lb.OBS_MAX)
    reason = "R3_CENSOR"
    trigger = None
    for j in range(i + 2, last + 1):
        r1 = (np.isfinite(ma[j - 1]) and np.isfinite(ma[j])
              and nav[j - 1] >= ma[j - 1] and nav[j] < ma[j])
        r2 = (j >= i + 3 and np.isfinite(ex[j]) and np.isfinite(ex[j - 1])
              and np.isfinite(ex[j - 2]) and ex[j] < 0 and ex[j - 1] < 0 and ex[j - 2] < 0)
        se = int(stage[j]) in {STAGE_CODE[x] for x in lb.EXIT_STAGES}
        if r1 or r2 or se:
            trigger = j
            reason = "R1" if r1 else ("R2" if r2 else "STAGE_EXIT")
            break

    out = {
        "entry_date": dates[entry],
        "exit_date": None,
        "hold_days": np.nan,
        "event_return": np.nan,
        "event_return_resid": np.nan,
        "mkt_ret_hold": np.nan,
        "block_ret_hold": np.nan,
        "daily_resid_sum_abs": np.nan,
        "path_eff": np.nan,
        "energy_label": np.nan,
        "eval_energy": np.nan,
        "duration": last - entry,
        "event_observed": 0,
        "is_censored": 1,
        "is_stuck": 0,
        "exit_reason": reason,
    }
    if trigger is None:
        # 右删失的评估下界：只到观察边界，不进训练梯度。
        if np.isfinite(nav[last]) and nav[last] > 0:
            eval_ret = float(nav[last] / nav[entry] - 1.0)
            di = np.arange(entry + 1, last + 1)
            em = float(np.prod(1.0 + np.nan_to_num(mkt[di])) - 1.0) if len(di) else 0.0
            eb = float(np.prod(1.0 + np.nan_to_num(blk[di])) - 1.0) if len(di) else 0.0
            er = eval_ret - beta_m * em - beta_b * eb
            ed = pct[di] / 100.0 - beta_m * mkt[di] - beta_b * blk[di]
            ep = abs(er) / (float(np.nansum(np.abs(ed))) + lb.EPS) if len(di) else 0.0
            ep = float(np.clip(ep, 0.0, 1.0))
            eh = last - entry
            if eh > 0:
                out["eval_energy"] = float(
                    np.sign(er) * np.clip(abs(er / eh) * ep, 0, lb.ENERGY_CLIP))
        return out

    exit_pos = trigger
    while exit_pos <= last and not bool(sell[exit_pos]):
        exit_pos += 1
    if exit_pos > last:
        out["is_stuck"] = 1
        out["exit_reason"] = "STUCK"
        return out

    hold = exit_pos - entry
    if hold < 1 or not np.isfinite(nav[exit_pos]) or nav[exit_pos] <= 0:
        return out

    event_ret = float(nav[exit_pos] / nav[entry] - 1.0)
    d_idx = np.arange(entry + 1, exit_pos + 1)
    mkt_hold = float(np.nansum(mkt[d_idx])) if len(d_idx) else 0.0
    blk_hold = float(np.nansum(blk[d_idx])) if len(d_idx) else 0.0
    # mkt_ret/block_ret 已是日收益；用复利更一致。
    mkt_hold = float(np.prod(1.0 + np.nan_to_num(mkt[d_idx])) - 1.0) if len(d_idx) else 0.0
    blk_hold = float(np.prod(1.0 + np.nan_to_num(blk[d_idx])) - 1.0) if len(d_idx) else 0.0
    resid = event_ret - beta_m * mkt_hold - beta_b * blk_hold
    daily = pct[d_idx] / 100.0 - beta_m * mkt[d_idx] - beta_b * blk[d_idx]
    sum_abs = float(np.nansum(np.abs(daily))) if len(daily) else 0.0
    path_eff = float(np.clip(abs(resid) / (sum_abs + lb.EPS), 0.0, 1.0))
    per_day = resid / hold
    energy = np.sign(resid) * np.clip(abs(per_day) * path_eff, 0, lb.ENERGY_CLIP)

    out.update({
        "exit_date": dates[exit_pos],
        "hold_days": hold,
        "event_return": event_ret,
        "event_return_resid": resid,
        "mkt_ret_hold": mkt_hold,
        "block_ret_hold": blk_hold,
        "daily_resid_sum_abs": sum_abs,
        "path_eff": path_eff,
        "energy_label": energy,
        "eval_energy": energy,
        "duration": hold,
        "event_observed": 1,
        "is_censored": 0,
        "exit_reason": reason,
    })
    return out


def build_year(year: int, *, end: str | None = None) -> pd.DataFrame:
    df = read_event_window(year, end)
    if df.empty:
        return pd.DataFrame()
    df = reindex_gaps(df)
    df = attach_block(df)
    df["ma20"] = (df.groupby("code", sort=False)["nav"]
                    .transform(lambda s: s.rolling(lb.MA_WIN, min_periods=lb.MA_WIN).mean()))

    rows: list[dict] = []
    for code, g in df.groupby("code", sort=False):
        g = g.sort_values("date")
        dates = g["date"].to_numpy(dtype=object)
        mask_year = np.array([str(d)[:4] == str(year) for d in dates])
        if not mask_year.any():
            continue
        nav = g["nav"].to_numpy(float)
        pct = g["pctChg"].mask(g["is_suspended"].astype(bool), 0.0).fillna(0.0).to_numpy(float)
        ma = g["ma20"].to_numpy(float)
        ex = pct / 100.0 - g["block_ret"].to_numpy(float)
        sell = g["is_sellable"].fillna(False).to_numpy(dtype=bool)
        trad = g["is_tradable"].fillna(False).to_numpy(dtype=bool)
        buy = g["is_buyable"].fillna(False).to_numpy(dtype=bool)
        mkt = g["mkt_ret_ew"].fillna(0.0).to_numpy(float)
        blk = g["block_ret"].fillna(0.0).to_numpy(float)
        beta_m_arr, beta_b_arr = rolling_beta_joint(g)
        stage = zigzag_stages(g)
        strength = nav / ma - 1.0

        valid_codes = {STAGE_CODE[x] for x in lb.VALID_ENTRY_STAGES}
        for i in np.flatnonzero(mask_year):
            if not bool(trad[i]) or not np.isfinite(nav[i]) or nav[i] <= 0:
                continue
            can = (int(stage[i]) in valid_codes
                   and np.isfinite(strength[i]) and strength[i] > lb.TREND_STRENGTH_MIN
                   and i + 1 < len(nav) and bool(trad[i + 1]) and bool(buy[i + 1]))
            row = {
                "code": code, "date": dates[i],
                "stage_label": int(stage[i]),
                "trend_strength": float(strength[i]) if np.isfinite(strength[i]) else np.nan,
                "beta_mkt_60": float(beta_m_arr[i]) if np.isfinite(beta_m_arr[i]) else np.nan,
                "beta_blk_60": float(beta_b_arr[i]) if np.isfinite(beta_b_arr[i]) else np.nan,
                "block_src": g["block_src"].iloc[i],
                "can_enter": int(can),
            }
            if can:
                bm = float(beta_m_arr[i]) if np.isfinite(beta_m_arr[i]) else 0.0
                bb = float(beta_b_arr[i]) if np.isfinite(beta_b_arr[i]) else 0.0
                row.update(event_for_signal(i, nav, ma, ex, sell, stage, pct, mkt, blk,
                                             bm, bb, dates))
            else:
                row.update({
                    "entry_date": None, "exit_date": None, "hold_days": np.nan,
                    "event_return": np.nan, "event_return_resid": np.nan,
                    "daily_resid_sum_abs": np.nan, "path_eff": np.nan,
                    "energy_label": np.nan, "eval_energy": 0.0, "duration": np.nan,
                    "event_observed": 0, "is_censored": 0, "is_stuck": 0,
                    "exit_reason": "NOT_EVENT",
                })
            rows.append(row)

    cols = [
        "code", "date", "stage_label", "trend_strength", "can_enter",
        "entry_date", "exit_date", "hold_days", "event_return", "event_return_resid",
        "mkt_ret_hold", "block_ret_hold", "daily_resid_sum_abs", "path_eff",
        "energy_label", "eval_energy", "duration", "event_observed", "is_censored", "is_stuck",
        "exit_reason", "beta_mkt_60", "beta_blk_60", "block_src",
    ]
    return pd.DataFrame(rows, columns=cols)
