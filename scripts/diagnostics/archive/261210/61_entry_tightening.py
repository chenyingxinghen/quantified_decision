"""B 路：因果入场收紧（按项目设计 06 预注册，只跑 B0/B1/B2/B3）。

评价尺固定 fwd5（不依赖出场规则），窗口 2023-01-01~2024-10-08。
产物：data/_meta/entry_tightening.json
"""
from __future__ import annotations

import sys
import json
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from config import pipeline as cfg

YEARS = (2023, 2024)
VAL_CUT = "2024-10-08"
COST = 0.0021
REPS = 1000


def load() -> pd.DataFrame:
    fs = []
    for y in YEARS:
        d = pd.read_parquet(cfg.DATA_DIR / "labels_causal" / f"labels_causal_{y}.parquet",
                            columns=["date", "code", "can_enter", "trend_strength",
                                     "up_conf", "trend", "retr", "event_observed"])
        d["date"] = d["date"].astype(str)
        d["code"] = d["code"].astype(str)
        fs.append(d)
    return pd.concat(fs, ignore_index=True)


def fwd5(labels: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for y in YEARS:
        d = pd.read_parquet(cfg.CLEAN_DIR / f"daily_{y}.parquet",
                            columns=["code", "date", "nav", "is_new", "is_outlier",
                                     "is_suspended"]).sort_values(["code", "date"])
        bad = (d["is_new"].fillna(False) | d["is_outlier"].fillna(False)
               | d["is_suspended"].fillna(True)).to_numpy(bool)
        nav = np.where(bad, np.nan, d["nav"].to_numpy(float))
        base, tgt = np.roll(nav, -1), np.roll(nav, -6)
        ok = np.isfinite(base) & np.isfinite(tgt) & (base > 0)
        f = np.full(len(d), np.nan)
        f[ok] = np.clip(tgt[ok] / base[ok] - 1.0, -0.6, 0.6)
        rows.append(pd.DataFrame({"date": d["date"].astype(str).to_numpy(),
                                  "code": d["code"].astype(str).to_numpy(), "f5": f}))
    return pd.concat(rows, ignore_index=True)


def evaluate(g: pd.DataFrame, universe_daily: pd.Series, rng: np.random.Generator) -> dict:
    day = g.groupby("date")["f5"].mean()
    real = float(day.mean() - COST)
    excess = real - float(universe_daily.mean() - COST)

    # 同日从方案池随机抽同样数量（这里方案池就是 g 本身，抽等量 → 检验池内构成是否均匀；
    # 真正有意义的是与 B0 池比：从 B0 池抽 g 的同样数量）
    flat, offs = [], [0]
    for dt, sub in g.groupby("date"):
        flat.extend(sub["f5"].to_numpy(float))
        offs.append(len(flat))
    flat = np.asarray(flat, dtype=float)
    offs = np.asarray(offs, dtype=np.int64)
    days = list(g["date"].unique())
    null = np.empty(REPS)
    for t in range(REPS):
        tot = cnt = 0
        for i, dt in enumerate(days):
            a, b = offs[i], offs[i + 1]
            k = min(max(1, int(round((b - a) * 0.30))), b - a)
            pick = rng.choice(b - a, size=k, replace=False) + a
            tot += flat[pick].mean()
            cnt += 1
        null[t] = tot / max(cnt, 1) - COST
    p = float((null >= real).mean())
    return {"days": int(len(day)),
            "avg_stocks_per_day": float(g.groupby("date").size().mean()),
            "fwd5_net": real, "excess_vs_universe": excess,
            "null_mean": float(null.mean()), "p_vs_subset": p,
            "share_days_neg": float((day < COST).mean())}


def main() -> None:
    lab = load()
    lab = lab[(lab["date"] >= "2023-01-01") & (lab["date"] <= VAL_CUT)]
    lab = lab.sort_values(["code", "date"])
    # B2: up_conf 连续天数（因果：只数过去）
    g = lab.groupby("code", sort=False)
    reset = (lab["up_conf"] == 0).astype(np.int32)
    run_id = reset.groupby(lab["code"], sort=False).cumsum()
    lab["up_streak"] = (lab["up_conf"].astype(np.int32)
                        .groupby([lab["code"], run_id], sort=False).cumsum())

    m = lab.merge(fwd5(lab[["date", "code"]].drop_duplicates()),
                  on=["date", "code"], how="left").dropna(subset=["f5"])
    base = m[m["can_enter"] == 1].copy()
    # 日内 trend_strength 分位（当日全市场，含非入场票——因果可算）
    m["ts_pct"] = m.groupby("date")["trend_strength"].rank(pct=True)
    base = base.merge(m[["date", "code", "ts_pct"]], on=["date", "code"], how="left")
    univ = m.groupby("date")["f5"].mean()

    plans = {"B0": base,
             "B1": base[base["ts_pct"] >= 0.70],
             "B2": base[base["up_streak"] >= 3],
             "B3": base[(base["ts_pct"] >= 0.70) & (base["up_streak"] >= 3)]}
    out = {"universe_fwd5": float(univ.mean()), "plans": {}, "gate": {}}
    rng = np.random.default_rng(7)
    for name, g in plans.items():
        if len(g) == 0:
            out["plans"][name] = {"days": 0}
            out["gate"][name] = False
            continue
        r = evaluate(g, univ, rng)
        out["plans"][name] = {k: (round(v, 5) if isinstance(v, float) else v)
                              for k, v in r.items()}
        out["gate"][name] = bool(r["fwd5_net"] > 0 and r["excess_vs_universe"] > 0.005
                                 and r["p_vs_subset"] < 0.05)
        print(f"{name}: n/day={r['avg_stocks_per_day']:.0f} net={r['fwd5_net']:+.4f} "
              f"excess={r['excess_vs_universe']:+.4f} p={r['p_vs_subset']:.3f} "
              f"PASS={out['gate'][name]}", flush=True)
    p = cfg.META_DIR / "entry_tightening.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"-> {p}")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
