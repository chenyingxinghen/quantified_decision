from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from config import labels as lb, pipeline as cfg
from core.labels import events_v2 as V2

OUT_COLS = ["code", "date", "theta", "trend", "up_conf", "retr", "trend_strength",
            "can_enter", "entry_date", "exit_date", "hold_days", "event_return",
            "event_return_resid", "mkt_ret_hold", "block_ret_hold", "daily_resid_sum_abs",
            "path_eff", "energy_label", "eval_energy", "duration", "event_observed",
            "is_censored", "is_stuck", "exit_reason", "beta_mkt_60", "beta_blk_60", "block_src"]


# ---------------------------------------------------------------------------
# 因果状态机
# ---------------------------------------------------------------------------
def _causal_state(g: pd.DataFrame) -> dict[str, np.ndarray]:
    """逐 bar 计算只依赖 t 及以前的状态量。

    返回：
      theta      θ_t = clip(2·ATR20/close, 1%, 20%)
      pivot_v    最近**已确认**枢轴（低点或高点）的值；确认 = 事后从该点移动 ≥ θ
      pivot_dir  该枢轴方向：+1 = 低点（之后上行确认），−1 = 高点（之后下行确认）
      trend      当前趋势状态：+1 上行 / −1 下行 / 0 未定
      run_max    自最近已确认枢轴低以来的运行最高 nav
      up_conf    上行是否已确认（nav ≥ pivot_v·(1+θ) 且 pivot_dir==+1）
      retr       自运行最高回撤比例 (run_max − nav)/run_max
    """
    nav = g["nav"].to_numpy(float)
    close = g["close"].to_numpy(float)
    high = g["high"].to_numpy(float)
    low = g["low"].to_numpy(float)
    pre = g["preclose"].to_numpy(float)
    n = len(nav)

    tr = np.maximum.reduce([high - low, np.abs(high - pre), np.abs(low - pre)])
    atr = (pd.Series(tr).rolling(lb.ATR_WIN, min_periods=int(lb.ATR_WIN * 0.8))
           .mean().to_numpy())
    theta = np.where(np.isfinite(atr) & (close > 0),
                     lb.ZIGZAG_ATR_MULT * atr / close, np.nan)
    theta = np.clip(theta, lb.ZIGZAG_THR_MIN, lb.ZIGZAG_THR_MAX)

    out_theta = theta.copy()
    pivot_v = np.full(n, np.nan)
    pivot_dir = np.zeros(n, dtype=np.int8)
    trend = np.zeros(n, dtype=np.int8)
    run_max = np.full(n, np.nan)
    up_conf = np.zeros(n, dtype=np.int8)
    retr = np.full(n, np.nan)

    # 状态变量（严格因果：第 i 步只读 i 及以前）
    cur_pivot_v = np.nan
    cur_pivot_dir = 0
    cur_trend = 0
    ext_v = np.nan       # 当前趋势内的运行极值
    ext_i = -1
    lo_v = np.nan        # 未定状态下的窗口极值
    lo_i = -1
    hi_v = np.nan
    hi_i = -1

    for i in range(n):
        x = nav[i]
        t = theta[i]
        if not np.isfinite(x) or x <= 0 or not np.isfinite(t):
            pivot_v[i] = cur_pivot_v
            pivot_dir[i] = cur_pivot_dir
            trend[i] = cur_trend
            run_max[i] = ext_v
            up_conf[i] = int(cur_trend == 1 and cur_pivot_dir == 1)
            continue

        if cur_trend == 0:
            if not np.isfinite(lo_v) or x < lo_v:
                lo_v, lo_i = x, i
            if not np.isfinite(hi_v) or x > hi_v:
                hi_v, hi_i = x, i
            if np.isfinite(lo_v) and x >= lo_v * (1.0 + t):
                # 低点被上行确认 → 此刻起进入上行趋势
                cur_pivot_v, cur_pivot_dir = lo_v, 1
                cur_trend = 1
                ext_v, ext_i = x, i
            elif np.isfinite(hi_v) and x <= hi_v * (1.0 - t):
                cur_pivot_v, cur_pivot_dir = hi_v, -1
                cur_trend = -1
                ext_v, ext_i = x, i
        elif cur_trend == 1:
            if x > ext_v:
                ext_v, ext_i = x, i
            elif x <= ext_v * (1.0 - t):
                # 从运行最高回撤 ≥ θ → 上行趋势结束，高点被确认
                cur_pivot_v, cur_pivot_dir = ext_v, -1
                cur_trend = -1
                ext_v, ext_i = x, i
                lo_v, lo_i = x, i
        else:
            if x < ext_v:
                ext_v, ext_i = x, i
            elif x >= ext_v * (1.0 + t):
                cur_pivot_v, cur_pivot_dir = ext_v, 1
                cur_trend = 1
                ext_v, ext_i = x, i
                hi_v, hi_i = x, i

        pivot_v[i] = cur_pivot_v
        pivot_dir[i] = cur_pivot_dir
        trend[i] = cur_trend
        run_max[i] = ext_v if cur_trend == 1 else np.nan
        up_conf[i] = int(cur_trend == 1 and cur_pivot_dir == 1 and np.isfinite(cur_pivot_v)
                         and x >= cur_pivot_v * (1.0 + t))
        if cur_trend == 1 and np.isfinite(ext_v) and ext_v > 0:
            retr[i] = (ext_v - x) / ext_v

    return {"theta": out_theta, "pivot_v": pivot_v, "pivot_dir": pivot_dir,
            "trend": trend, "run_max": run_max, "up_conf": up_conf, "retr": retr}


# ---------------------------------------------------------------------------
# 因果事件
# ---------------------------------------------------------------------------
def _event_causal(i: int, nav, ma, ex, sell, theta, pct, mkt, blk,
                  beta_m: float, beta_b: float, dates) -> dict:
    """从信号日 i 出发，按纯因果规则走出场。entry = i+1（T+1 收盘买）。"""
    entry = i + 1
    if entry >= len(nav) or not np.isfinite(nav[entry]) or nav[entry] <= 0:
        return {}
    last = min(len(nav) - 1, i + lb.OBS_MAX)
    reason = "R3_CENSOR"
    trigger = None
    run_hi = nav[entry]
    for j in range(entry + 1, last + 1):
        if np.isfinite(nav[j]) and nav[j] > run_hi:
            run_hi = nav[j]
        r1 = (np.isfinite(ma[j - 1]) and np.isfinite(ma[j])
              and nav[j - 1] >= ma[j - 1] and nav[j] < ma[j])
        r2 = (j >= i + 3 and np.isfinite(ex[j]) and np.isfinite(ex[j - 1])
              and np.isfinite(ex[j - 2]) and ex[j] < 0 and ex[j - 1] < 0 and ex[j - 2] < 0)
        th = theta[j] if np.isfinite(theta[j]) else lb.ZIGZAG_THR_MIN
        rt = (np.isfinite(run_hi) and run_hi > 0 and np.isfinite(nav[j])
              and nav[j] <= run_hi * (1.0 - th))
        if r1 or r2 or rt:
            trigger = j
            reason = "TRAIL" if rt else ("R1" if r1 else "R2")
            break

    out = {"entry_date": dates[entry], "exit_date": None, "hold_days": np.nan,
           "event_return": np.nan, "event_return_resid": np.nan,
           "mkt_ret_hold": np.nan, "block_ret_hold": np.nan,
           "daily_resid_sum_abs": np.nan, "path_eff": np.nan,
           "energy_label": np.nan, "eval_energy": np.nan,
           "duration": last - entry, "event_observed": 0, "is_censored": 1,
           "is_stuck": 0, "exit_reason": reason}
    if trigger is None:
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
    mkt_hold = float(np.prod(1.0 + np.nan_to_num(mkt[d_idx])) - 1.0) if len(d_idx) else 0.0
    blk_hold = float(np.prod(1.0 + np.nan_to_num(blk[d_idx])) - 1.0) if len(d_idx) else 0.0
    resid = event_ret - beta_m * mkt_hold - beta_b * blk_hold
    daily = pct[d_idx] / 100.0 - beta_m * mkt[d_idx] - beta_b * blk[d_idx]
    sum_abs = float(np.nansum(np.abs(daily))) if len(daily) else 0.0
    path_eff = float(np.clip(abs(resid) / (sum_abs + lb.EPS), 0.0, 1.0))
    energy = np.sign(resid) * np.clip(abs(resid / hold) * path_eff, 0, lb.ENERGY_CLIP)

    out.update({"exit_date": dates[exit_pos], "hold_days": hold,
                "event_return": event_ret, "event_return_resid": resid,
                "mkt_ret_hold": mkt_hold, "block_ret_hold": blk_hold,
                "daily_resid_sum_abs": sum_abs, "path_eff": path_eff,
                "energy_label": energy, "eval_energy": energy,
                "duration": hold, "event_observed": 1, "is_censored": 0,
                "exit_reason": reason})
    return out


def _build_year_one(df: pd.DataFrame, year: int) -> pd.DataFrame:
    """在已准备好的面板（含 ma20/block_ret）上跑单年事件循环。

    df 必须已按 code,date 排序。多进程时由调用方切片后传入。
    """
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
        beta_m_arr, beta_b_arr = V2.rolling_beta_joint(g)
        st = _causal_state(g)
        theta = st["theta"]
        up_conf = st["up_conf"]
        strength = nav / ma - 1.0

        for i in np.flatnonzero(mask_year):
            if not bool(trad[i]) or not np.isfinite(nav[i]) or nav[i] <= 0:
                continue
            can = (int(up_conf[i]) == 1
                   and np.isfinite(strength[i]) and strength[i] > lb.TREND_STRENGTH_MIN
                   and i + 1 < len(nav) and bool(trad[i + 1]) and bool(buy[i + 1]))
            row = {"code": code, "date": dates[i],
                   "theta": float(theta[i]) if np.isfinite(theta[i]) else np.nan,
                   "trend": int(st["trend"][i]),
                   "up_conf": int(up_conf[i]),
                   "retr": float(st["retr"][i]) if np.isfinite(st["retr"][i]) else np.nan,
                   "trend_strength": float(strength[i]) if np.isfinite(strength[i]) else np.nan,
                   "beta_mkt_60": float(beta_m_arr[i]) if np.isfinite(beta_m_arr[i]) else np.nan,
                   "beta_blk_60": float(beta_b_arr[i]) if np.isfinite(beta_b_arr[i]) else np.nan,
                   "block_src": g["block_src"].iloc[i],
                   "can_enter": int(can)}
            if can:
                bm = float(beta_m_arr[i]) if np.isfinite(beta_m_arr[i]) else 0.0
                bb = float(beta_b_arr[i]) if np.isfinite(beta_b_arr[i]) else 0.0
                row.update(_event_causal(i, nav, ma, ex, sell, theta, pct, mkt, blk,
                                         bm, bb, dates))
            else:
                row.update({"entry_date": None, "exit_date": None, "hold_days": np.nan,
                            "event_return": np.nan, "event_return_resid": np.nan,
                            "mkt_ret_hold": np.nan, "block_ret_hold": np.nan,
                            "daily_resid_sum_abs": np.nan, "path_eff": np.nan,
                            "energy_label": np.nan, "eval_energy": 0.0, "duration": np.nan,
                            "event_observed": 0, "is_censored": 0, "is_stuck": 0,
                            "exit_reason": "NOT_EVENT"})
            rows.append(row)
    return pd.DataFrame(rows, columns=OUT_COLS)


def _worker_chunk(codes: list[str], tmp_path: str, year: int) -> pd.DataFrame:
    """读临时面板中属于自己的 code 切片，返回该年事件行。"""
    d = pd.read_parquet(tmp_path, filters=[("code", "in", codes)])
    if d.empty:
        return pd.DataFrame(columns=OUT_COLS)
    return _build_year_one(d, year)


def build_year(year: int, *, end: str | None = None, workers: int = 1) -> pd.DataFrame:
    df = V2.read_event_window(year, end)
    if df.empty:
        return pd.DataFrame()
    df = V2.reindex_gaps(df)
    df = V2.attach_block(df)
    df["ma20"] = (df.groupby("code", sort=False)["nav"]
                    .transform(lambda s: s.rolling(lb.MA_WIN, min_periods=lb.MA_WIN).mean()))

    if workers <= 1:
        return _build_year_one(df, year)

    # 按 code 行数贪心分块（大票单独成块，避免长尾把并行拖成串行）
    sizes = df.groupby("code", sort=False).size().sort_values(ascending=False)
    chunks: list[list[str]] = [[] for _ in range(workers)]
    load = [0] * workers
    for c, n in sizes.items():
        k = int(np.argmin(load))
        chunks[k].append(str(c))
        load[k] += int(n)
    cfg.META_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cfg.META_DIR, prefix=f"causal_{year}_") as staging:
        tmp = Path(staging) / "inputs.parquet"
        df.to_parquet(tmp, engine="pyarrow", compression="snappy", index=False)
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_worker_chunk, ch, str(tmp), year) for ch in chunks if ch]
            parts = [f.result() for f in as_completed(futs)]
        out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=OUT_COLS)
    return out.sort_values(["date", "code"]).reset_index(drop=True)
