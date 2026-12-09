"""特征筛选方式 × 强度的对照实验（rank 主、industry 辅）。

问题（日志 41 §3）：把 49 POOL 与 24 个补充因子一起喂给模型是否更好？不同筛选
方式和强度（保留多少个）对 Val 的 IC / NDCG / 头尾超额有什么影响？

设计：
- 单一切分：Train ≤ 2022-09-30（purge 60），Val 2023-01-01 ~ 2024-10-08；不用 OOS。
- 筛选方式（只在 Train 上拟合，Val 只评一次）：
    all        全量
    ic         |日均 Spearman IC| 排序取 top-k
    corr_ic    先按 |ρ|>0.9 贪心剪枝（保留 |IC| 高者），再 top-k
    lgbm       LightGBM gain 重要度 top-k
    family     按族配额（每族 ceil(k/族数)）取 |IC| 高者
- 强度：k ∈ {16, 32, 48, 64}（全量另列）
- 探针：Ridge（线性必要）+ LightGBM（非线性）。两者都只在 Train 拟合。
- 指标（Val 逐日）：Spearman IC、NDCG@5、Top5 标签均值、Bottom20% 标签均值、Top−Bottom。

用法：
    export QUANTIFIED_DATA_DIR="$(pwd -W)/data/development"
    python scripts/exp/feature_screening.py --task rank
    python scripts/exp/feature_screening.py --task industry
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

import config.models as mcfg
from config import pipeline as cfg
from core.data.panels import RANK_EXTRA_COLS, load_rank_panel, rank_pool_columns
from core.eval.metrics import ndcg_at_k
from core.models import NormStats
from scripts.models.common import date_masks, write_report

NEW_FAMILY = {
    "max20": "lottery", "ivol60": "lottery", "skew60": "lottery",
    "maxdd60": "lottery", "gap_vol20": "lottery", "amp20": "lottery",
    "illiq20": "liq", "turn_abn20": "liq", "liq_shock20": "liq",
    "upvol_ratio20": "liq",
    "overnight20": "night", "intraday20": "night", "tug20": "night",
    "near_high250": "mom", "mom250_20": "mom", "ret1": "mom",
    "close_pos20": "micro", "limit_cnt250": "micro", "downbeta60": "micro",
    "asset_growth": "fund", "debt_growth": "fund", "earn_consistency": "fund",
    "fc_score": "fund", "fc_revision": "fund",
}


# ---------------------------------------------------------------- 指标
def _day_index(dates: np.ndarray) -> list[np.ndarray]:
    order = np.argsort(dates, kind="stable")
    sd = dates[order]
    cuts = np.flatnonzero(sd[1:] != sd[:-1]) + 1
    return [g for g in np.split(order, cuts) if len(g) >= 8]


def _rank(a: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata
    return rankdata(a)


def eval_val(dates, p, y, k: int = 5, tail: float = 0.2) -> dict:
    """逐日 NDCG@5 / IC / 头尾标签均值（标签为 energy_label 或行业超额）。"""
    groups = _day_index(dates)
    ics, ndcgs, tops, bots = [], [], [], []
    for g in groups:
        pg, yg = p[g], y[g]
        if not (np.isfinite(pg).all() and np.isfinite(yg).all()):
            ok = np.isfinite(pg) & np.isfinite(yg)
            pg, yg = pg[ok], yg[ok]
            if len(pg) < 8:
                continue
        if np.std(pg) == 0 or np.std(yg) == 0:
            continue
        ics.append(float(np.corrcoef(_rank(pg), _rank(yg))[0, 1]))
        rel = (_rank(yg) - 1.0) / max(1.0, len(yg) - 1.0)
        ndcgs.append(ndcg_at_k(pg, (2.0 ** np.round(rel * 4.0)) - 1.0, k))
        order = np.argsort(-pg, kind="stable")
        tops.append(float(yg[order[:k]].mean()))
        n_tail = max(1, int(round(len(yg) * tail)))
        bots.append(float(yg[order[-n_tail:]].mean()))
    return {"ic": float(np.mean(ics)), "ic_se": float(np.std(ics) / np.sqrt(len(ics))),
            "ndcg5": float(np.mean(ndcgs)), "top5": float(np.mean(tops)),
            "bottom20": float(np.mean(bots)), "spread": float(np.mean(tops) - np.mean(bots)),
            "days": len(ics)}


_BASE_SET: set[str] = set()


# ---------------------------------------------------------------- 筛选
def _day_sample_idx(dates: np.ndarray, n_days: int = 60, seed: int = 7) -> np.ndarray:
    uniq = np.unique(dates)
    rng = np.random.default_rng(seed)
    pick = rng.choice(uniq, size=min(n_days, len(uniq)), replace=False)
    return np.isin(dates, pick)


def feature_ic(X: np.ndarray, y: np.ndarray, dates: np.ndarray) -> np.ndarray:
    """日均 Spearman IC（按日秩相关，抽样天数以控成本）。"""
    m = _day_sample_idx(dates)
    Xs, ys, ds = X[m], y[m], dates[m]
    ics = []
    for g in _day_index(ds):
        R = np.apply_along_axis(_rank, 0, Xs[g])
        ry = _rank(ys[g])
        R = R - R.mean(0)
        ry = ry - ry.mean()
        den = np.sqrt((R ** 2).sum(0) * (ry ** 2).sum())
        ics.append(np.where(den > 0, (R * ry[:, None]).sum(0) / den, 0.0))
    return np.nanmean(np.vstack(ics), axis=0)


def corr_prune(X: np.ndarray, ic: np.ndarray, dates: np.ndarray,
               thr: float = 0.9) -> list[int]:
    """贪心剪枝：按 |IC| 从高到低保留，丢掉与已保留列 |ρ|>thr 的列。"""
    m = _day_sample_idx(dates, n_days=40)
    C = np.corrcoef(np.nan_to_num(X[m], nan=0.0).T)
    order = np.argsort(-np.abs(ic))
    keep: list[int] = []
    for j in order:
        if all(abs(C[j, k]) <= thr or not np.isfinite(C[j, k]) for k in keep):
            keep.append(int(j))
    return keep


def lgbm_importance(X: np.ndarray, y: np.ndarray, dates: np.ndarray,
                    seed: int = 7) -> np.ndarray:
    import lightgbm as lgb
    m = _day_sample_idx(dates, n_days=80)
    ii = np.flatnonzero(m)
    if len(ii) > 250_000:
        ii = ii[np.linspace(0, len(ii) - 1, 250_000, dtype=int)]
    d = lgb.Dataset(X[ii], label=y[ii])
    params = {"objective": "regression", "learning_rate": 0.05, "num_leaves": 31,
              "feature_fraction": 0.8, "min_data_in_leaf": 100, "verbose": -1,
              "seed": seed, "num_threads": 0}
    booster = lgb.train(params, d, num_boost_round=200)
    return booster.feature_importance("gain")


def family_map(cols: list[str]) -> np.ndarray:
    w = pd.read_csv(cfg.META_DIR / "feature_whitelist.csv")
    fam = dict(zip(w["column"], w["family"]))
    out = []
    for c in cols:
        base = c[:-3] if c.endswith("_cs") else c
        out.append(NEW_FAMILY.get(base, fam.get(base, "other")))
    return np.array(out)


def select(cols: list[str], X: np.ndarray, y: np.ndarray, dates: np.ndarray,
           method: str, k: int) -> list[int]:
    if method == "all":
        return list(range(len(cols)))
    if method == "base":                       # 只用原清单（49 / 29），衡量补充因子增量
        return [i for i, c in enumerate(cols) if c in _BASE_SET]
    ic = feature_ic(X, y, dates)
    if method == "ic":
        return list(np.argsort(-np.abs(ic))[:k])
    if method == "corr_ic":
        kept = corr_prune(X, ic, dates)
        kept = sorted(kept, key=lambda j: -abs(ic[j]))
        return kept[:k]
    if method == "lgbm":
        imp = lgbm_importance(X, y, dates)
        return list(np.argsort(-imp)[:k])
    if method == "family":
        fam = family_map(cols)
        per = max(1, int(np.ceil(k / len(set(fam)))))
        picked = []
        for f in pd.unique(fam):
            idx = np.flatnonzero(fam == f)
            picked.extend(idx[np.argsort(-np.abs(ic[idx]))[:per]])
        picked = sorted(set(picked), key=lambda j: -abs(ic[j]))
        return picked[:k]
    raise ValueError(method)


def choose(results: dict, tol: float = 0.005) -> dict:
    """在筛选网格上定案：非线性探针（LGBM）NDCG 的 1−tol 邻域内，优先保留更多特征。

    理由：LGBM 与最终模型同为非线性，Ridge 只作"线性必要性"参照；实测中筛选带来的
    NDCG 差异多在 0.005 以内（属噪声），此时按 57 号结论「特征覆盖广度决定水平」
    保留更全的清单，避免在 Val 上做二次挑选。约束：两探针 IC 均须为正。
    """
    valid = {k: v for k, v in results.items()
             if v["ridge"]["ic"] > 0 and v["lgbm"]["ic"] > 0}
    if not valid:
        return {}
    best = max(v["lgbm"]["ndcg5"] for v in valid.values())
    near = {k: v for k, v in valid.items() if v["lgbm"]["ndcg5"] >= best - tol}
    pick = sorted(near.items(), key=lambda kv: (len(kv[1]["features"]),
                                                kv[1]["lgbm"]["ndcg5"]))[-1][0]
    return {"name": pick, "features": results[pick]["features"],
            "rule": f"LGBM NDCG ≥ 最优−{tol} 的配置中取特征最多者（两探针 IC 均为正）",
            "lgbm_ndcg_best": round(best, 4),
            "lgbm_ndcg_pick": round(results[pick]["lgbm"]["ndcg5"], 4),
            "ridge_ic_pick": round(results[pick]["ridge"]["ic"], 4),
            "n_features": len(results[pick]["features"])}


# ---------------------------------------------------------------- 探针
def _ridge(Xtr, ytr, Xva):
    from sklearn.linear_model import Ridge
    return Ridge(alpha=10.0).fit(Xtr, ytr).predict(Xva)


def _lgbm(Xtr, ytr, Xva, seed=7):
    import lightgbm as lgb
    d = lgb.Dataset(Xtr, label=ytr)
    params = {"objective": "regression", "learning_rate": 0.03, "num_leaves": 31,
              "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
              "min_data_in_leaf": 100, "lambda_l2": 1.0, "verbose": -1,
              "seed": seed, "num_threads": 0}
    booster = lgb.train(params, d, num_boost_round=400)
    return booster.predict(Xva)


def run(task: str, ks: list[int], methods: list[str]) -> dict:
    t0 = time.time()
    if task == "rank":
        base = rank_pool_columns()
        cols = base + RANK_EXTRA_COLS
        _BASE_SET.update(base)
        panel = load_rank_panel(range(2009, 2025), feature_cols=base,
                                only_events=True, extra_cols=RANK_EXTRA_COLS)
        label = "energy_label"
        feat = cols
    else:
        from scripts.models.train_industry import build_dataset
        df, cols, _ = build_dataset(5, feature_set="extra")
        panel, label, feat = df, "label", cols
        _BASE_SET.update(c for c in cols if c not in mcfg.INDUSTRY_EXTRA_FEATURES)

    masks = date_masks(panel["date"])
    df = panel[masks["train"] | masks["val"]].reset_index(drop=True)
    df = df[np.isfinite(df[label])].reset_index(drop=True)
    masks2 = date_masks(df["date"])
    tr, va = masks2["train"], masks2["val"]
    print(f"[{task}] rows={len(df)} train={tr.sum()} val={va.sum()} feats={len(feat)}", flush=True)

    norm = NormStats.fit(df.loc[tr, feat].to_numpy(dtype=float))
    Xtr = norm.transform(df.loc[tr, feat].to_numpy(dtype=float))
    Xva = norm.transform(df.loc[va, feat].to_numpy(dtype=float))
    ytr = df.loc[tr, label].to_numpy(dtype=float)
    yva = df.loc[va, label].to_numpy(dtype=float)
    dtr = df.loc[tr, "date"].astype(str).to_numpy()
    dva = df.loc[va, "date"].astype(str).to_numpy()

    results = {}
    for method in methods:
        for k in ([len(feat)] if method in ("all", "base") else ks):
            if k > len(feat):
                continue
            keep = select(feat, Xtr, ytr, dtr, method, k)
            name = f"{method}_{k}"
            row = {"n": len(keep), "features": [feat[j] for j in keep]}
            for probe_name, fn in (("ridge", _ridge), ("lgbm", _lgbm)):
                t1 = time.time()
                p = fn(Xtr[:, keep], ytr, Xva[:, keep])
                m = eval_val(dva, p, yva)
                m["seconds"] = round(time.time() - t1, 1)
                row[probe_name] = m
            results[name] = row
            print(f"[{task}] {name:12s} n={len(keep):3d} "
                  f"ridge IC={row['ridge']['ic']:+.4f} NDCG={row['ridge']['ndcg5']:.4f} | "
                  f"lgbm IC={row['lgbm']['ic']:+.4f} NDCG={row['lgbm']['ndcg5']:.4f}",
                  flush=True)

    payload = {"task": task, "label": label, "chosen": choose(results),
               "rows": int(len(df)),
               "train": int(tr.sum()), "val": int(va.sum()), "n_features": len(feat),
               "methods": methods, "ks": ks, "results": results,
               "cut": {"train_cut": masks2["train_cut"], "val_cut": masks2["val_cut"]},
               "seconds": round(time.time() - t0, 1)}
    write_report(f"feature_screening_{task}", payload)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["rank", "industry"], default="rank")
    ap.add_argument("--ks", nargs="*", type=int, default=[16, 32, 48, 64])
    ap.add_argument("--methods", nargs="*", default=["all", "ic", "corr_ic", "lgbm", "family"])
    args = ap.parse_args()
    payload = run(args.task, args.ks, args.methods)
    print(json.dumps({k: {"n": v["n"],
                          "ridge_ic": round(v["ridge"]["ic"], 4),
                          "ridge_ndcg": round(v["ridge"]["ndcg5"], 4),
                          "lgbm_ic": round(v["lgbm"]["ic"], 4),
                          "lgbm_ndcg": round(v["lgbm"]["ndcg5"], 4)}
                      for k, v in payload["results"].items()}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
