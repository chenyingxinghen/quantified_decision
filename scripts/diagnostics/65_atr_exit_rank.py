"""检验用户的质疑：标签含前视，但执行用固定 ATR 止盈止损时，rank 排序是否仍有价值？

逻辑：若 rank 学到的是"最大收益 / 最小损失的可能性排序"，
那么它的分数应与未来 MFE（最大有利偏移）/ MAE（最大不利偏移）相关，
在固定 ATR 轨道（±k·ATR20，因果可算）下应带来正收益，即使不做任何趋势位置判断。

设计（事前定死，不扫描）：
  入场：T 日收盘出分，T+1 收盘买入；两池 = 全市场 / 因果事件池
  出场：固定 ATR 轨道，止盈 +2·ATR20[entry]/close[entry]，止损 −1·ATR20[entry]/close[entry]，
        先触发谁用谁；60 日上限；只用入场日已知的 ATR（因果）
  对比：旧 rank_gbdt / 因果 rank_gbdt_causal / 同日随机（1000 次）
  窗口：2023-01-01 ~ 2024-10-08，成本 0.0021

产出：data/_meta/atr_exit_rank.json
"""
from __future__ import annotations

import sys
import json
import importlib.util
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from config import labels as lb
from config import pipeline as cfg
from core.data.panels import RANK_EXTRA_COLS, rank_pool_columns, load_rank_panel
from core.models.artifact import load_bundle

YEARS = (2023, 2024)
VAL_CUT = "2024-10-08"
COST = 0.0021
TP_K, SL_K = 2.0, 1.0
OBS = 60
REPS = 1000


def build_prices() -> dict:
    """逐票 nav / close / ATR20 字典，用于向量化轨道模拟。"""
    navs, atrs = {}, {}
    for y in YEARS:
        d = pd.read_parquet(cfg.CLEAN_DIR / f"daily_{y}.parquet",
                            columns=["code", "date", "nav", "close", "high", "low",
                                     "preclose", "is_new", "is_outlier",
                                     "is_suspended"]).sort_values(["code", "date"])
        bad = (d["is_new"].fillna(False) | d["is_outlier"].fillna(False)
               | d["is_suspended"].fillna(True)).to_numpy(bool)
        nav = np.where(bad, np.nan, d["nav"].to_numpy(float))
        close = np.where(bad, np.nan, d["close"].to_numpy(float))
        h = np.where(bad, np.nan, d["high"].to_numpy(float))
        lo = np.where(bad, np.nan, d["low"].to_numpy(float))
        pre = np.where(bad, np.nan, d["preclose"].to_numpy(float))
        tr = np.maximum.reduce([h - lo, np.abs(h - pre), np.abs(lo - pre)])
        atr = (pd.Series(tr).rolling(lb.ATR_WIN, min_periods=int(lb.ATR_WIN * 0.8))
               .mean().to_numpy())
        for code, g in d.groupby("code", sort=False):
            idx = g.index.to_numpy()
            navs[str(code)] = (g["date"].astype(str).to_numpy(), nav[idx])
            atrs[str(code)] = atr[idx] / close[idx]  # ATR/close，与 θ 同尺度
    return navs, atrs


def simulate(code, date, navs, atrs):
    """从 T+1 收盘买入、固定 ATR 轨道退出的单笔收益 + MFE/MAE。"""
    ds, nv = navs.get(code, (None, None))
    if ds is None:
        return (np.nan,) * 3
    i = int(np.searchsorted(ds, date))
    entry = i + 1
    if entry >= len(nv) or not np.isfinite(nv[entry]) or nv[entry] <= 0:
        return (np.nan,) * 3
    a = atrs[code][i]
    if not np.isfinite(a) or a <= 0:
        return (np.nan,) * 3
    tp = nv[entry] * (1.0 + TP_K * a)
    sl = nv[entry] * (1.0 - SL_K * a)
    last = min(len(nv) - 1, entry + OBS)
    ret, mfe, mae = np.nan, -np.inf, np.inf
    for j in range(entry + 1, last + 1):
        x = nv[j]
        if not np.isfinite(x) or x <= 0:
            continue
        mfe = max(mfe, x / nv[entry] - 1.0)
        mae = min(mae, x / nv[entry] - 1.0)
        if x >= tp:
            ret = tp / nv[entry] - 1.0
            break
        if x <= sl:
            ret = sl / nv[entry] - 1.0
            break
    if not np.isfinite(ret):
        if np.isfinite(nv[last]) and nv[last] > 0:
            ret = nv[last] / nv[entry] - 1.0
    return ret, mfe, mae


def scores(model, seed):
    panel = load_rank_panel(YEARS, feature_cols=rank_pool_columns(),
                            only_events=False, extra_cols=RANK_EXTRA_COLS)
    b = load_bundle(_latest(model, seed))
    X = b["norm"].transform(panel[b["features"]].to_numpy(float))
    return pd.DataFrame({"date": panel["date"].astype(str),
                         "code": panel["code"].astype(str),
                         "s": b["booster"].predict(X)})


def _latest(model, seed):
    from core.models.artifact import latest
    p = latest(model, seed)
    if p is None:
        raise SystemExit(f"缺 {model} seed={seed}")
    return p


def main():
    navs, atrs = build_prices()
    print(f"价格票 {len(navs)}", flush=True)
    causal = pd.read_parquet(cfg.DATA_DIR / "labels_causal" / "labels_causal_2023.parquet",
                             columns=["date", "code", "can_enter"])
    causal["date"] = causal["date"].astype(str)
    causal["code"] = causal["code"].astype(str)
    causal = set(zip(causal.loc[causal.can_enter == 1, "date"],
                     causal.loc[causal.can_enter == 1, "code"]))

    models = {"old": scores("rank_gbdt", 7), "causal": scores("rank_gbdt_causal", 7)}
    pooled = {}
    for name, d in models.items():
        d = d[(d.date >= "2023-01-01") & (d.date <= VAL_CUT)].copy()
        d = d[d.code.isin([c for _, c in causal])]
        d["in_pool"] = [(dt, c) in causal for dt, c in zip(d.date, d.code)]
        pooled[name] = d

    out = {"tp_k": TP_K, "sl_k": SL_K, "obs": OBS, "cost": COST, "rulers": {}}
    rng = np.random.default_rng(7)
    for scope in ("all", "causal_pool"):
        out["rulers"][scope] = {}
        # 共同候选集：两模型都覆盖的 (date, code)
        common = set(zip(pooled["old"].date, pooled["old"].code)) & \
                 set(zip(pooled["causal"].date, pooled["causal"].code))
        if scope == "causal_pool":
            common = {(dt, c) for dt, c in common if (dt, c) in causal}
        base = pd.DataFrame(sorted(common), columns=["date", "code"])
        print(f"\n[{scope}] 候选 {len(base)} 行", flush=True)
        day_pool = base.groupby("date").size()
        for name, d in pooled.items():
            dd = d[d.code.isin([c for _, c in common])]
            dd = dd.merge(base, on=["date", "code"], how="inner")
            top = (dd.sort_values(["date", "s"], ascending=[True, False])
                     .groupby("date").head(5))
            sims = [simulate(c, dt, navs, atrs) for dt, c in zip(top.date, top.code)]
            arr = np.asarray(sims, dtype=float)
            ret = np.nanmean(arr[:, 0]) - COST
            mfe = np.nanmean(arr[:, 1])
            mae = np.nanmean(arr[:, 2])
            # 分数 vs MFE/MAE 的逐日 Spearman
            m = dd.copy()
            sm = np.asarray([simulate(c, dt, navs, atrs)
                             for dt, c in zip(m.date, m.code)], dtype=float)
            m["mfe"], m["mae"] = sm[:, 1], sm[:, 2]
            rho_mfe = np.nanmean([g["s"].corr(g["mfe"], method="spearman")
                                  for _, g in m.groupby("date") if len(g) >= 20])
            rho_mae = np.nanmean([g["s"].corr(g["mae"], method="spearman")
                                  for _, g in m.groupby("date") if len(g) >= 20])
            # 随机基线：同日从 base 随机抽 5
            flat, offs = [], [0]
            for dt, g in base.groupby("date"):
                flat.extend(g["code"].to_numpy())
                offs.append(len(flat))
            flat = np.asarray(flat)
            offs = np.asarray(offs)
            null = np.empty(REPS)
            for t in range(REPS):
                tot = 0.0
                for i, dt in enumerate(base["date"].unique()):
                    a, b = offs[i], offs[i + 1]
                    k = min(5, b - a)
                    pick = rng.choice(b - a, size=k, replace=False) + a
                    vals = [simulate(c, dt, navs, atrs)[0] for c in flat[pick]]
                    tot += np.nanmean(vals)
                null[t] = tot / base["date"].nunique() - COST
            p = float((null >= ret).mean())
            out["rulers"][scope][name] = {
                "n_picks": int(len(top)), "atr_ret": round(float(ret), 5),
                "mfe": round(float(mfe), 5), "mae": round(float(mae), 5),
                "rho_score_mfe": round(float(rho_mfe), 4),
                "rho_score_mae": round(float(rho_mae), 4),
                "null_mean": round(float(null.mean()), 5),
                "p_vs_random": p}
            print(f"  {name:7s}: ATR收益 {ret:+.4f}  随机 {null.mean():+.4f} p={p:.3f} "
                  f"| MFE {mfe:+.4f} MAE {mae:+.4f} | ρ(s,MFE)={rho_mfe:+.3f} "
                  f"ρ(s,MAE)={rho_mae:+.3f}", flush=True)
    pth = cfg.META_DIR / "atr_exit_rank.json"
    pth.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"-> {pth}")


if __name__ == "__main__":
    main()
