"""头部监督门禁：Top5 所在档内是否存在可学的排序信号（诊断，不产出可部署模型）。

只改标签边界：A 用现役 5 等频档，B 用对数边界 `[0.5,0.8,0.93,0.98]`（头部档 = top 2%）。
特征、超参、训练窗、种子、轮数全同，单因素对照。评估按各臂自己的分数前 20% 取子集，
不按标签分层，避免用结果定义评估集。协议见执行计划 §11。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import lightgbm as lgb

from config import pipeline as cfg
from core.data.calendar import trading_calendar
from core.data.panels import RANK_EXTRA_COLS, rank_pool_columns
from core.eval import tilt as tl
from core.models import NormStats
from scripts.models.train_rank_gbdt_causal import build_frame

OUT = cfg.DATA_DIR / "experiments" / "head_supervision"
TRAIN_YEARS = tuple(range(2009, 2023))
FIT_YEARS = (2023, 2024)
WINDOWS = (("2023-07-01", "2023-09-30"), ("2024-10-01", "2024-12-31"))
B_BOUNDS = (0.5, 0.8, 0.93, 0.98)
C_BOUNDS = (0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.98)
PARAMS = {"objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [5],
          "lambdarank_truncation_level": 30, "learning_rate": 0.03, "num_leaves": 15,
          "min_data_in_leaf": 200, "feature_fraction": 0.6, "bagging_fraction": 0.8,
          "bagging_freq": 1, "lambda_l2": 1.0, "verbose": -1, "num_threads": 0}
DEADLINE = 1_500


def log(msg: str) -> None:
    print(f"[{time.perf_counter() - T0:7.1f}s] {msg}", flush=True)


def labels(pct: np.ndarray, arm: str) -> np.ndarray:
    """A=现役 5 等频档；B=对数边界 5 档；C=8 档，低端保持 20% 粒度、头部细分到 top 2%。"""
    if arm == "A":
        return np.minimum((pct * 5).astype(int), 4).clip(0)
    bounds = C_BOUNDS if arm == "C" else B_BOUNDS
    return np.searchsorted(np.asarray(bounds), pct, side="right")


def panel_of(years, feat) -> pd.DataFrame:
    parts = []
    for year in years:
        f = build_frame([year], feat, RANK_EXTRA_COLS)
        f[feat] = f[feat].astype(np.float32)
        parts.append(f[["date", "code", "energy_raw", *feat]])
        log(f"  读入 {year}：{len(f)} 行")
    return pd.concat(parts, ignore_index=True)


def daily_pct(d: pd.DataFrame) -> np.ndarray:
    return pd.Series(d["energy_raw"].to_numpy(float)).groupby(pd.Series(d["date"])).rank(pct=True).to_numpy()


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 20:
        return np.nan
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def boot(x: np.ndarray, block: int = 10, reps: int = 2_000, seed: int = 42):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < block + 2:
        return {"mean": float(x.mean()) if n else None, "ci95": [None, None], "days": int(n)}
    k = int(np.ceil(n / block))
    rng = np.random.default_rng(seed)
    st = rng.integers(0, n - block + 1, size=(reps, k))
    idx = (st[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :n]
    bm = x[idx].mean(1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    return {"mean": round(float(x.mean()), 5), "ci95": [round(float(lo), 5), round(float(hi), 5)],
            "days": int(n)}


def evaluate(scores: pd.DataFrame, rets: pd.DataFrame) -> dict:
    j = scores.merge(rets, on=["date", "code"], how="inner")
    j = j[np.isfinite(j["r1"]) & np.isfinite(j["score"])]
    rows = []
    for dt, g in j.groupby("date"):
        g = g.sort_values("score", ascending=False)
        s = g["score"].to_numpy(float)
        y = g["r1"].to_numpy(float)
        e = g["energy_raw"].to_numpy(float)
        q = np.array_split(np.arange(len(s)), 5)
        head = q[0]
        rows.append({"date": dt,
                     "ic_all": spearman(s, y), "ic_head": spearman(s[head], y[head]),
                     "ic_head_energy": spearman(s[head], e[head]),
                     "top5_minus_head": float(y[:5].mean() - y[head].mean()),
                     "q4": float(y[head].mean()), "q3": float(y[q[1]].mean()),
                     "q1": float(y[q[3]].mean()), "q0": float(y[q[4]].mean())})
    d = pd.DataFrame(rows)
    return {"days": len(d),
            "ic_all": boot(d["ic_all"]), "ic_head": boot(d["ic_head"]),
            "ic_head_energy": boot(d["ic_head_energy"]),
            "top5_minus_head": boot(d["top5_minus_head"]),
            "q4_minus_q3": boot(d["q4"] - d["q3"]),
            "q4_minus_q0": boot(d["q4"] - d["q0"]),
            "q1": round(float(d["q1"].mean()), 5), "q0": round(float(d["q0"].mean()), 5)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", nargs="*", type=int, default=[7, 27])
    ap.add_argument("--rounds", type=int, default=300)
    ap.add_argument("--pilot", action="store_true", help="只跑 seed 7 并打印耗时")
    ap.add_argument("--arms", nargs="*", default=["A", "C"], choices=["A", "B", "C"])
    a = ap.parse_args()
    seeds = [7] if a.pilot else a.seeds
    feat = [*rank_pool_columns(), *RANK_EXTRA_COLS]
    cal = trading_calendar()

    log(f"训练窗 {TRAIN_YEARS[0]}–{TRAIN_YEARS[-1]}，特征 {len(feat)} 列")
    tr = panel_of(TRAIN_YEARS, feat)
    pct = daily_pct(tr)
    order = np.argsort(tr["date"].to_numpy(), kind="stable")
    uniq, counts = np.unique(tr["date"].to_numpy()[order], return_counts=True)
    norm = NormStats.fit(tr[feat].to_numpy(np.float32))
    Xtr = norm.transform(tr[feat].to_numpy(np.float32))
    log(f"训练样 {len(tr)} 行 / {len(uniq)} 日，日均 {len(tr) / len(uniq):.0f}")

    models: dict[str, dict[int, lgb.Booster]] = {}
    for arm in a.arms:
        y = labels(pct, arm)
        ds = lgb.Dataset(Xtr[order], label=y[order], group=counts, free_raw_data=False)
        models[arm] = {}
        for seed in seeds:
            if time.perf_counter() - T0 > DEADLINE:
                raise TimeoutError("超过 1500 秒预算，停止拟合")
            t = time.perf_counter()
            models[arm][seed] = lgb.train(dict(PARAMS, seed=seed, bagging_seed=seed + 1,
                                               feature_fraction_seed=seed + 2), ds, num_boost_round=a.rounds)
            log(f"  拟合 {arm} seed={seed} {time.perf_counter() - t:.1f}s")
    del Xtr, tr
    tr = None

    va = panel_of(FIT_YEARS, feat)
    Xva = norm.transform(va[feat].to_numpy(np.float32))
    report = {"protocol": "head_supervision_gate", "rounds": a.rounds, "seeds": seeds,
              "train_years": list(TRAIN_YEARS), "features": len(feat),
              "label_a": "5 等频档", "label_b_bounds": list(B_BOUNDS),
              "label_c_bounds": list(C_BOUNDS), "arms": a.arms,
              "bootstrap": {"block_days": 10, "reps": 2000, "seed": 42},
              "windows": {}, "params": PARAMS}
    OUT.mkdir(parents=True, exist_ok=True)
    for start, end in WINDOWS:
        pos = int(np.searchsorted(cal, end, side="right")) - 1
        quote_end = str(cal[min(pos + 2, len(cal) - 1)])
        bars = tl.load_bars(start, quote_end)
        rets = tl.next_open_returns(bars, cal, start=start, end=end, quote_end=quote_end)
        rets = rets[np.isfinite(rets["r1"])]
        mask = va["date"].between(start, end).to_numpy()
        keys = va.loc[mask, ["date", "code", "energy_raw"]].reset_index(drop=True)
        Xw = Xva[mask]
        win = {}
        for arm in a.arms:
            for seed in seeds:
                sc = pd.DataFrame({"date": keys["date"].to_numpy(), "code": keys["code"].to_numpy(),
                                   "energy_raw": keys["energy_raw"].to_numpy(float),
                                   "score": models[arm][seed].predict(Xw)})
                win[f"{arm}_s{seed}"] = evaluate(sc, rets)
                sc.to_parquet(OUT / f"scores_{arm}_s{seed}_{start}.parquet", index=False)
                log(f"  {start} {arm} seed={seed} head_IC={win[f'{arm}_s{seed}']['ic_head']['mean']}")
        report["windows"][start] = {"end": end, "quote_end": quote_end, "arms": win}
    text = json.dumps(report, ensure_ascii=False, indent=2)
    path = OUT / f"gate_{''.join(a.arms)}_s{'-'.join(map(str, seeds))}.json"
    if path.exists():
        raise SystemExit(f"拒绝覆盖：{path}")
    path.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    T0 = time.perf_counter()
    raise SystemExit(main())
