"""丙方案：命中率硬约束下，最大化单位时间残差收益。

约束与目标（预注册，见 `docs/工作日志/21_丙方案预注册.md`）：
- 硬约束：Top5 事件命中率 ≥ 45%（池基线 17.94%）；
- 目标：选中事件的**单位时间残差收益** mean(event_return_resid / hold_days) 最大；
- 并列时依次比较：平均持有日、NDCG@5。

网格：臂 {ridge, lightgbm, lgbm_ranker} × w_neg {0.1,0.3,1.0} × 门槛 p_valid {0, 0.3, 0.5} × 种子 5。

产物：data/_meta/opt_gamma_v2.json、logs/opt_gamma_v2.md
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("G:/ai_proj/quantified_research")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import ablation as ab  # noqa: E402
from config import labels as lb  # noqa: E402
from config import pipeline as cfg  # noqa: E402
from scripts import common  # noqa: E402

LOG = common.get_logger("opt_gamma", "opt_gamma_v2.log")
EVAL_YEARS = [2023, 2024]
TRAIN_YEARS = list(range(2009, 2023))
HIT_MIN = 0.45
W_NEG_GRID = [0.1, 0.3, 1.0]
GATE_GRID = [0.0, 0.3, 0.5]
ARMS = ["ridge", "lightgbm", "lgbm_ranker"]
TOPK = 5


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _daily_topk_rows(dates: np.ndarray, score: np.ndarray, k: int = TOPK) -> np.ndarray:
    order = np.lexsort((-score, dates))
    ds = dates[order]
    rows = []
    start = 0
    for i in range(1, len(ds) + 1):
        if i == len(ds) or ds[i] != ds[start]:
            rows.append(order[start:start + k])
            start = i
    return np.concatenate(rows) if rows else np.array([], dtype=int)


def _ndcg(score: np.ndarray, va: pd.DataFrame) -> float:
    d = va.reset_index(drop=True)
    vals = []
    for _, g in d.assign(_p=score).groupby("date", sort=False):
        if len(g) < ab.MIN_GROUP_FOR_TOPK:
            continue
        y = g["eval_energy"].to_numpy()
        p = g["_p"].to_numpy()
        order = np.argsort(-p)[:ab.MIN_GROUP_FOR_TOPK]
        rel = pd.Series(y).rank(pct=True).to_numpy()[order]
        gains = 2 ** rel - 1
        disc = 1.0 / np.log2(np.arange(2, len(order) + 2))
        dcg = float((gains * disc).sum())
        ideal = np.sort(2 ** pd.Series(y).rank(pct=True).to_numpy() - 1)[::-1][:ab.MIN_GROUP_FOR_TOPK]
        idcg = float((ideal * disc[:len(ideal)]).sum())
        vals.append(dcg / idcg if idcg > 0 else np.nan)
    a = np.asarray([v for v in vals if np.isfinite(v)])
    return round(float(a.mean()), 6) if len(a) else None


def _metrics(va: pd.DataFrame, score: np.ndarray, gate: np.ndarray | None) -> dict:
    sc = score.copy()
    if gate is not None:
        sc = np.where(gate, sc, -np.inf)
    rows = _daily_topk_rows(va["date"].to_numpy(dtype=object), sc)
    rows = rows[np.isfinite(sc[rows])]
    if len(rows) == 0:
        return {"n_picks": 0}
    sel = va.iloc[rows]
    is_event = sel["can_enter"].to_numpy() == 1
    er = sel["event_return"].to_numpy(float)
    er = er[np.isfinite(er)]
    resid = sel["event_return_resid"].to_numpy(float)
    hd = sel["hold_days"].to_numpy(float)
    ok = np.isfinite(resid) & np.isfinite(hd) & (hd > 0)
    unit = resid[ok] / hd[ok]
    eng = sel["energy_label"].to_numpy(float)
    eng = eng[np.isfinite(eng)]
    hdf = hd[np.isfinite(hd)]
    return {
        "n_picks": int(len(sel)),
        "event_hit_rate": round(float(is_event.mean()), 4),
        "mean_event_return": round(float(er.mean()), 5) if len(er) else None,
        "mean_unit_resid": round(float(unit.mean()), 6) if len(unit) else None,
        "mean_energy_label": round(float(eng.mean()), 6) if len(eng) else None,
        "mean_hold_days": round(float(hdf.mean()), 3) if len(hdf) else None,
        "ndcg@5": _ndcg(score, va),
    }


def _fit_regressor(m33, Xtr, y, w, Xe, arm, seed) -> np.ndarray:
    if arm == "ridge":
        from sklearn.linear_model import Ridge
        m = Ridge(alpha=1.0)
        m.fit(Xtr, y, sample_weight=w)
        return m.predict(Xe)
    import lightgbm as lgb
    m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31,
                          subsample=0.8, colsample_bytree=0.8, verbose=-1,
                          random_state=seed, n_jobs=8,
                          deterministic=True, force_row_wise=True)
    m.fit(Xtr, y, sample_weight=w)
    return m.predict(Xe)


def _fit_ranker(Xtr, y_energy, groups, w, Xe, seed, perm) -> np.ndarray:
    """LGBMRanker：relevance = 每日截面 energy_label 五分位（0..4）。

    LGBMRanker 要求同一 query（日期）的样本连续，故训练集按日期排序后再分组。
    """
    import lightgbm as lgb
    Xs = Xtr[perm]
    ys = pd.Series(np.asarray(y_energy, dtype=float)[perm]).fillna(0.0)
    gs = np.asarray(groups)[perm]
    rel = (ys.groupby(gs).rank(method="first", pct=True) * 5).clip(upper=4).astype(int)
    m = lgb.LGBMRanker(objective="lambdarank", n_estimators=300, learning_rate=0.05,
                       num_leaves=31, subsample=0.8, colsample_bytree=0.8, verbose=-1,
                       random_state=seed, n_jobs=8, label_gain=[0, 1, 3, 7, 15],
                       deterministic=True, force_row_wise=True)
    m.fit(Xs, rel.to_numpy(), group=pd.Series(gs).value_counts(sort=False).reindex(pd.unique(gs)).to_numpy(),
          sample_weight=w[perm])
    return m.predict(Xe)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    args = ap.parse_args()
    seeds = args.seeds or list(ab.SEEDS)

    m33 = _load("a33", "scripts/pipeline/33_stage1_v2.py")
    gc = m33.group_columns()
    all_cols = sum((gc[g] for g in ab.GROUPS), [])
    out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "constraint": {"hit_rate_min": HIT_MIN},
           "objective": "mean_unit_resid = mean(event_return_resid / hold_days)",
           "w_neg_grid": W_NEG_GRID, "gate_grid": GATE_GRID, "cells": []}
    t0 = time.time()
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        for seed in seeds:
            tr_all = m33.load_panel(TRAIN_YEARS, all_cols, sample=True, seed=seed,
                                    split_end=ab.SPLIT["train_end"], pool="all")
            va = m33.load_panel(EVAL_YEARS, all_cols, sample=False, seed=seed,
                                split_end=ab.SPLIT["val_end"], pool="all")
            Xtr = tr_all[all_cols].to_numpy(dtype="float32")
            Xe = va[all_cols].to_numpy(dtype="float32")
            Xtr, Xe = m33._prep(Xtr, Xe)
            y = tr_all["energy_label"].to_numpy(dtype="float32")
            y = np.where(np.isfinite(y), y, 0.0).astype("float32")
            is_ev = ((tr_all["event_observed"].to_numpy() == 1)
                     & (tr_all["is_stuck"].to_numpy() == 0)).astype(float)
            aux = m33._aux_models(tr_all, all_cols, seed)
            p_valid, _ = m33.aux_predict(aux, va, all_cols)
            dates = tr_all["date"]
            perm = np.argsort(dates.to_numpy(), kind="stable")
            for w_neg in W_NEG_GRID:
                w = np.where(is_ev > 0, 1.0, w_neg).astype("float32")
                if arm == "lgbm_ranker":
                    pred = _fit_ranker(Xtr, tr_all["energy_label"].to_numpy(dtype="float32"),
                                       dates.to_numpy(), w, Xe, seed, perm)
                else:
                    pred = _fit_regressor(m33, Xtr, y, w, Xe, arm, seed)
                for g in GATE_GRID:
                    gate = None if g <= 0 else (p_valid >= g)
                    met = _metrics(va, pred, gate)
                    key = f"{arm}|w{w_neg}|gate{g}"
                    out["cells"].append({"arm": arm, "seed": seed, "w_neg": w_neg,
                                         "gate": g, "key": key, **met})
                    LOG.info("%s 命中=%.3f 单位残差=%s 收益=%s 持有=%s ndcg=%s",
                             key, met.get("event_hit_rate", 0), met.get("mean_unit_resid"),
                             met.get("mean_event_return"), met.get("mean_hold_days"),
                             met.get("ndcg@5"))
    out["seconds"] = round(time.time() - t0, 1)
    (cfg.META_DIR / "opt_gamma_v2.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    _report(out)
    print(json.dumps({"cells": len(out["cells"]), "seconds": out["seconds"]}, ensure_ascii=False))
    return 0


def _report(out: dict) -> None:
    df = pd.DataFrame([{k: v for k, v in c.items() if k != "key"} for c in out["cells"]])
    if df.empty:
        return
    num = [c for c in ["event_hit_rate", "mean_unit_resid", "mean_event_return",
                        "mean_energy_label", "mean_hold_days", "ndcg@5"] if c in df.columns]
    agg = df.groupby(["arm", "w_neg", "gate"])[num].median().reset_index()
    agg["meets_constraint"] = agg["event_hit_rate"] >= HIT_MIN
    ok = agg[agg["meets_constraint"]].sort_values(
        ["mean_unit_resid", "mean_hold_days"], ascending=False)
    L = ["# 丙方案：命中率硬约束下最大化单位时间残差收益", "",
         f"生成时间：{out['generated_at']}　耗时：{out['seconds']}s　"
         f"约束：事件命中率 ≥ {HIT_MIN}　目标：{out['objective']}", "",
         "## 全网格（跨种子中位）", "",
         "| 臂 | w_neg | 门槛 | 事件命中率 | 单位时间残差 | 事件均收益 | energy 均值 | 平均持有日 | NDCG@5 | 满足约束 |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|:--:|"]
    for _, r in agg.sort_values(["arm", "w_neg", "gate"]).iterrows():
        L.append(f"| {r['arm']} | {r['w_neg']} | {r['gate']} | {r['event_hit_rate']} | "
                 f"{r['mean_unit_resid']} | {r['mean_event_return']} | {r['mean_energy_label']} | "
                 f"{r['mean_hold_days']} | {r['ndcg@5']} | "
                 f"{'✓' if r['meets_constraint'] else '✗'} |")
    L += ["", "## 满足约束的候选（按目标排序）", "",
          "| 臂 | w_neg | 门槛 | 事件命中率 | 单位时间残差 | 事件均收益 | 平均持有日 | NDCG@5 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for _, r in ok.iterrows():
        L.append(f"| {r['arm']} | {r['w_neg']} | {r['gate']} | {r['event_hit_rate']} | "
                 f"{r['mean_unit_resid']} | {r['mean_event_return']} | {r['mean_hold_days']} | "
                 f"{r['ndcg@5']} |")
    (cfg.LOGS_DIR / "opt_gamma_v2.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.exit(main())
