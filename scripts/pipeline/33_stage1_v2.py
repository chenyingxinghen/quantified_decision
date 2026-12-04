"""Stage 1 v2：新标签体系下的三臂 LOFO 执行脚本。

口径：
- 特征：POOL `_cs` 列，按维度组 G1–G5。
- 训练 rank head：只用完成事件 `event_observed=1, is_stuck=0`，目标 `energy_label`。
- 训练 stage head：全部样本，目标 7 类 `stage_label`。
- 训练 survival head：事件起点样本，目标 5 日内退出风险；删失样本在 5 日内仍存活记负样本。
- 评估：2023–2024 T 日全可交易池，目标 `eval_energy`；主判据 NDCG@5。
- purge：按信号日截断到 split_end 前 OBS_MAX 个交易日。
"""
from __future__ import annotations

import argparse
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

LOG = common.get_logger("stage1_v2", "stage1_v2.log")
SAMPLE_FRAC = ab.SAMPLE_FRAC
ALPHA_RIDGE = 1.0
MLP_HIDDEN = (64, 32)
MLP_EPOCHS = 8
MLP_BATCH = 8192
MLP_LR = 1e-3
MLP_PRED_CHUNK = 65536
SURVIVAL_H = lb.SURVIVAL_H
STAGE_CODE = {s: i for i, s in enumerate(lb.STAGES)}

LABEL_COLS = [
    "code", "date", "stage_label", "can_enter", "energy_label", "eval_energy",
    "event_observed", "is_stuck", "duration", "exit_reason", "event_return",
    "event_return_resid", "is_censored", "hold_days",
]


def group_columns() -> dict[str, list[str]]:
    fg = json.loads((cfg.META_DIR / "feature_groups.json").read_text(encoding="utf-8"))
    out: dict[str, list[str]] = {g: [] for g in ab.GROUPS}
    for rec in fg["columns"]:
        if rec["status"] == "POOL" and rec["group"] in out:
            out[rec["group"]].append(rec["column"] + "_cs")
    return out


_CAL: np.ndarray | None = None


def trading_calendar() -> np.ndarray:
    global _CAL
    if _CAL is None:
        d = pd.read_parquet(cfg.CLEAN_DIR / "market_daily.parquet", columns=["date"])
        _CAL = np.array(sorted(d["date"].astype(str)))
    return _CAL


def purge_cutoff(end: str, days: int | None = None) -> str:
    days = int(days or ab.PURGE_DAYS)
    cal = trading_calendar()
    i = int(np.searchsorted(cal, end, side="right") - 1)
    return str(cal[max(0, i - days)])


_YEAR_PANEL: dict[tuple, pd.DataFrame] = {}


def _year_panel(year: int, cols: list[str]) -> pd.DataFrame:
    """年度（features × labels）合并面板的进程内缓存。

    原实现每次调用都重新读 14 个 parquet（每次 43~55s，且每个臂/种子重复读），
    是 CPU 利用率低的主因之一。缓存后：首次读一次，之后每次调用只做 merge 与抽样。
    """
    key = (year, tuple(cols))
    if key in _YEAR_PANEL:
        return _YEAR_PANEL[key]
    fp = cfg.FEATURES_DIR / f"features_{year}.parquet"
    lp = cfg.LABELS_V2_DIR / f"labels_{year}.parquet"
    if not (fp.exists() and lp.exists()):
        _YEAR_PANEL[key] = pd.DataFrame()
        return _YEAR_PANEL[key]
    f = pd.read_parquet(fp, columns=["code", "date"] + cols)
    lab = pd.read_parquet(lp, columns=LABEL_COLS)
    d = f.merge(lab, on=["code", "date"], how="inner")
    for c in cols:
        d[c] = d[c].astype("float32")
    for c in lab.columns:
        if c not in ("code", "date") and d[c].dtype == object:
            d[c] = d[c].astype("category")
    _YEAR_PANEL[key] = d
    return d


def load_panel(years: list[int], cols: list[str], sample: bool, seed: int,
               split_end: str | None = None, eval_pool: bool = False,
               pool: str = "rank") -> pd.DataFrame:
    """pool=rank 只取完成事件；pool=all 取 T 日全池（stage/survival 用）。"""
    parts = []
    for y in years:
        d = _year_panel(y, cols)
        if d.empty:
            continue
        d = d.copy()
        if pool == "rank":
            d = d[(d["event_observed"] == 1) & (d["is_stuck"] == 0)]
        elif pool == "event":
            d = d[d["can_enter"] == 1]
        elif pool != "all":
            raise ValueError(f"未知 pool: {pool}")
        if split_end:
            d = d[d["date"].astype(str) <= purge_cutoff(split_end)]
        if sample and len(d) > 0:
            day_parts = []
            for _, g in d.groupby("date", sort=False):
                n = max(1, int(round(len(g) * SAMPLE_FRAC)))
                day_parts.append(g.sample(min(n, len(g)), random_state=seed))
            d = pd.concat(day_parts, ignore_index=True)
        parts.append(d)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _ndcg_at_k(pred: np.ndarray, true: np.ndarray, k: int = 5) -> float:
    order = np.argsort(-pred)[:k]
    rel = pd.Series(true).rank(pct=True).to_numpy()[order]
    gains = 2 ** rel - 1
    disc = 1.0 / np.log2(np.arange(2, len(order) + 2))
    dcg = float((gains * disc).sum())
    ideal = np.sort(2 ** pd.Series(true).rank(pct=True).to_numpy() - 1)[::-1][:k]
    idcg = float((ideal * disc[:len(ideal)]).sum())
    return dcg / idcg if idcg > 0 else np.nan


def evaluate(pred: pd.Series, true: pd.Series, date: pd.Series) -> dict:
    df = pd.DataFrame({"p": pred, "y": true, "d": date})
    nd, pr, ex, ic = [], [], [], []
    for _, g in df.groupby("d", sort=False):
        if len(g) < ab.MIN_GROUP_FOR_TOPK:
            continue
        p, y = g["p"].to_numpy(), g["y"].to_numpy()
        nd.append(_ndcg_at_k(p, y))
        top = np.argsort(-p)[:ab.MIN_GROUP_FOR_TOPK]
        pr.append(float(y[top].mean()))
        ex.append(float(y[top].mean() - y.mean()))
        ic.append(float(pd.Series(p).corr(pd.Series(y), method="spearman")))

    def stat(a):
        a = np.asarray([x for x in a if np.isfinite(x)], dtype=float)
        if len(a) == 0:
            return {"mean": None, "t": None, "n_days": 0}
        t = float(a.mean() / (a.std(ddof=1) / np.sqrt(len(a)))) if len(a) > 1 and a.std(ddof=1) > 0 else None
        return {"mean": round(float(a.mean()), 6), "t": None if t is None else round(t, 2),
                "n_days": int(len(a))}

    return {"ndcg@5": stat(nd), "top5_mean": stat(pr), "top5_excess": stat(ex), "rank_ic": stat(ic)}


def _prep(Xtr: np.ndarray, Xe: np.ndarray):
    mu = np.nanmean(Xtr, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0).astype("float32")
    Xtr = np.where(np.isfinite(Xtr), Xtr, mu)
    sd = Xtr.std(0)
    sd[sd == 0] = 1.0
    Xtr = ((Xtr - mu) / sd).astype("float32")
    Xe = np.where(np.isfinite(Xe), Xe, mu)
    Xe = ((Xe - mu) / sd).astype("float32")
    return Xtr, Xe


def _torch_mlp_fit_predict(Xtr: np.ndarray, ytr: np.ndarray, Xe: np.ndarray,
                           seed: int, task: str, n_class: int = 2) -> np.ndarray:
    import torch
    from torch import nn

    torch.manual_seed(seed)
    is_cls = task != "reg"
    out_dim = n_class if task == "stage" else 1
    if task == "stage":
        model = nn.Sequential(
            nn.Linear(Xtr.shape[1], MLP_HIDDEN[0]), nn.ReLU(),
            nn.Linear(MLP_HIDDEN[0], MLP_HIDDEN[1]), nn.ReLU(),
            nn.Linear(MLP_HIDDEN[1], out_dim),
        )
        lossf = nn.CrossEntropyLoss()
    elif task == "surv":
        model = nn.Sequential(
            nn.Linear(Xtr.shape[1], MLP_HIDDEN[0]), nn.ReLU(),
            nn.Linear(MLP_HIDDEN[0], MLP_HIDDEN[1]), nn.ReLU(),
            nn.Linear(MLP_HIDDEN[1], 1), nn.Sigmoid(),
        )
        lossf = nn.BCELoss()
    else:
        model = nn.Sequential(
            nn.Linear(Xtr.shape[1], MLP_HIDDEN[0]), nn.ReLU(),
            nn.Linear(MLP_HIDDEN[0], MLP_HIDDEN[1]), nn.ReLU(),
            nn.Linear(MLP_HIDDEN[1], 1),
        )
        lossf = nn.MSELoss()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=MLP_LR)
    Xt = torch.from_numpy(np.ascontiguousarray(Xtr))
    yt = torch.from_numpy(ytr.astype("int64" if task == "stage" else "float32"))
    if task != "stage":
        yt = yt.view(-1, 1)
    gen = torch.Generator().manual_seed(seed)
    n = len(Xt)
    for _ in range(MLP_EPOCHS):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, MLP_BATCH):
            idx = perm[i:i + MLP_BATCH]
            opt.zero_grad()
            loss = lossf(model(Xt[idx].to(dev)), yt[idx].to(dev))
            loss.backward()
            opt.step()
    model.eval()
    out = np.empty((len(Xe), out_dim if task == "stage" else 1), dtype="float32")
    with torch.no_grad():
        for i in range(0, len(Xe), MLP_PRED_CHUNK):
            xb = torch.from_numpy(np.ascontiguousarray(Xe[i:i + MLP_PRED_CHUNK])).to(dev)
            out[i:i + len(xb)] = model(xb).cpu().numpy()
    if task == "stage":
        return out
    return out.ravel()


def _fit_head(Xtr: np.ndarray, ytr: np.ndarray, Xe: np.ndarray, arm: str, seed: int,
              task: str) -> np.ndarray:
    # Stage 1 v2：只有 rank head 随三臂变化；stage/survival 是固定辅助头，
    # 统一用线性概率模型，避免把辅助头调参自由度混入三臂交互对照。
    if task in ("stage", "surv"):
        from sklearn.linear_model import LogisticRegression
        m = LogisticRegression(max_iter=500, C=1.0, random_state=seed)
        m.fit(Xtr, ytr.astype(int))
        if task == "surv":
            return m.predict_proba(Xe)[:, 1].astype("float32")
        classes = np.arange(len(STAGE_CODE))
        p = np.zeros((len(Xe), len(classes)), dtype="float32")
        p[:, m.classes_.astype(int)] = m.predict_proba(Xe)
        return p

    # rank regression
    if arm == "ridge":
        from sklearn.linear_model import Ridge
        m = Ridge(alpha=ALPHA_RIDGE)
        m.fit(Xtr, ytr)
        return m.predict(Xe)
    if arm == "lightgbm":
        import lightgbm as lgb
        m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31,
                              subsample=0.8, colsample_bytree=0.8, verbose=-1,
                              random_state=seed, n_jobs=4)
        m.fit(Xtr, ytr)
        return m.predict(Xe)
    return _torch_mlp_fit_predict(Xtr, ytr, Xe, seed, "reg")


_AUX_CACHE: dict[tuple, dict] = {}


def _aux_models(tr_all: pd.DataFrame, cols: list[str], seed: int) -> dict:
    """stage / survival 辅助头的**跨臂复用**模型。

    这两个头与 arm 无关（同特征、同训练集、同采样），却原先每个臂都重新拟合一遍
    （110 万行 7 类 LogisticRegression 单线程 102s）。改为：每种子拟合一次、跨臂复用；
    并把 stage 头训练行数降到 STAGE_HEAD_MAX_ROWS（辅助头不需要全量）。
    """
    key = (seed, tuple(cols), int(len(tr_all)), str(tr_all["date"].max()))
    if key in _AUX_CACHE:
        return _AUX_CACHE[key]
    from sklearn.linear_model import LogisticRegression

    X = tr_all[cols].to_numpy(dtype="float32")
    mu = np.nanmean(X, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0).astype("float32")
    X = np.where(np.isfinite(X), X, mu)
    sd = X.std(0)
    sd[sd == 0] = 1.0
    Xs = ((X - mu) / sd).astype("float32")

    # stage 头：降采样到上限
    n = len(Xs)
    if n > lb.STAGE_HEAD_MAX_ROWS:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=lb.STAGE_HEAD_MAX_ROWS, replace=False)
    else:
        idx = np.arange(n)
    stage_clf = LogisticRegression(max_iter=500, C=1.0, random_state=seed)
    stage_clf.fit(Xs[idx], tr_all["stage_label"].to_numpy(dtype=int)[idx])

    surv = tr_all[(tr_all["can_enter"] == 1) &
                  ((tr_all["event_observed"] == 1) | (tr_all["duration"] >= SURVIVAL_H))]
    surv_clf = None
    if len(surv) >= 20:
        y_surv = ((surv["event_observed"] == 1) & (surv["duration"] < SURVIVAL_H)).to_numpy(dtype=int)
        surv_clf = LogisticRegression(max_iter=500, C=1.0, random_state=seed)
        surv_clf.fit(_prep(surv[cols].to_numpy(dtype="float32"), np.zeros((1, len(cols)), "float32"))[0],
                     y_surv)
    out = {"mu": mu, "sd": sd, "stage_clf": stage_clf, "surv_clf": surv_clf,
           "surv_cols": surv[cols] if surv_clf is not None else None}
    _AUX_CACHE[key] = out
    return out


def aux_predict(aux: dict, eval_df: pd.DataFrame, cols: list[str]) -> tuple:
    """用缓存的辅助头在评估面板上预测 p_valid 与 survival 权重。"""
    X = eval_df[cols].to_numpy(dtype="float32")
    X = np.where(np.isfinite(X), X, aux["mu"])
    X = ((X - aux["mu"]) / aux["sd"]).astype("float32")
    valid_codes = {STAGE_CODE[s] for s in lb.VALID_ENTRY_STAGES}
    classes = np.arange(len(STAGE_CODE))
    sp = np.zeros((len(X), len(classes)), dtype="float32")
    sp[:, aux["stage_clf"].classes_.astype(int)] = aux["stage_clf"].predict_proba(X)
    p_valid = np.clip(sp[:, list(valid_codes)].sum(axis=1), 1e-3, 1.0).astype("float32")
    if aux["surv_clf"] is not None:
        p_fail = aux["surv_clf"].predict_proba(X)[:, 1]
        survival = np.clip(1.0 - np.asarray(p_fail), 0.2, 1.0).astype("float32")
    else:
        survival = np.ones(len(eval_df), dtype="float32")
    return p_valid, survival


def fit_predict_parts(tr_rank: pd.DataFrame, tr_all: pd.DataFrame, eval_df: pd.DataFrame,
                      cols: list[str], arm: str, seed: int = 0) -> dict:
    """返回三头各自的输出：rank 分数、p_valid_entry、survival 权重与最终合成分数。"""
    if not cols:
        rng = np.random.default_rng(seed)
        r = rng.random(len(eval_df), dtype="float32")
        return {"rank": r, "p_valid": np.ones(len(eval_df), dtype="float32"),
                "survival": np.ones(len(eval_df), dtype="float32"), "score": r}

    Xrk = tr_rank[cols].to_numpy(dtype="float32")
    Xe_rank = eval_df[cols].to_numpy(dtype="float32")
    Xrk, Xe_rank = _prep(Xrk, Xe_rank)
    if len(tr_rank) < 20:
        rng = np.random.default_rng(seed)
        r = rng.random(len(eval_df), dtype="float32")
        return {"rank": r, "p_valid": np.ones(len(eval_df), dtype="float32"),
                "survival": np.ones(len(eval_df), dtype="float32"), "score": r}
    rank_pred = _fit_head(Xrk, tr_rank["energy_label"].to_numpy(dtype="float32"),
                          Xe_rank, arm, seed, "rank")

    aux = _aux_models(tr_all, cols, seed)
    p_valid, survival_weight = aux_predict(aux, eval_df, cols)

    score = (np.asarray(rank_pred, dtype="float32") * p_valid * survival_weight)
    return {"rank": np.asarray(rank_pred, dtype="float32"), "p_valid": p_valid,
            "survival": survival_weight, "score": score}


def fit_predict(tr_rank: pd.DataFrame, tr_all: pd.DataFrame, eval_df: pd.DataFrame,
                cols: list[str], arm: str, seed: int = 0) -> np.ndarray:
    return fit_predict_parts(tr_rank, tr_all, eval_df, cols, arm, seed)["score"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--arms", default="ridge,lightgbm,mlp3")
    ap.add_argument("--groups", nargs="*", default=ab.GROUPS)
    ap.add_argument("--seeds", nargs="*", type=int, default=[ab.SEEDS[0]])
    ap.add_argument("--full-seeds", action="store_true")
    args = ap.parse_args()
    if not args.run:
        print("dry-run only; 加 --run 正式执行")
        return 0
    if args.full_seeds:
        args.seeds = list(ab.SEEDS)

    gc = group_columns()
    cells = ab.ablation_cells()
    years_train = list(range(2009, 2023))
    years_eval = [2023, 2024]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    cache: dict[tuple[str, tuple[str, ...], int], dict] = {}
    results = []

    def perf(arm: str, cols: list[str], seed: int) -> dict | None:
        key = (arm, tuple(sorted(cols)), seed)
        if key in cache:
            return cache[key]
        tr_rank = load_panel(years_train, cols, sample=True, seed=seed,
                             split_end=ab.SPLIT["train_end"], eval_pool=False, pool="rank")
        tr_all = load_panel(years_train, cols, sample=True, seed=seed,
                            split_end=ab.SPLIT["train_end"], eval_pool=False, pool="all")
        va = load_panel(years_eval, cols, sample=False, seed=seed,
                        split_end=ab.SPLIT["val_end"], eval_pool=True, pool="all")
        if len(tr_rank) == 0 or len(tr_all) == 0 or len(va) == 0:
            return None
        t0 = time.time()
        pred = fit_predict(tr_rank, tr_all, va, cols, arm, seed=seed)
        cache[key] = evaluate(pd.Series(pred), va[ab.EVAL_TARGET], va["date"])
        LOG.info("fit %s cols=%d tr=%d va=%d seed=%d %.0fs ndcg=%s",
                 arm, len(cols), len(tr_rank), len(va), seed, time.time() - t0,
                 cache[key]["ndcg@5"]["mean"])
        return cache[key]

    for arm in arms:
        # 规范列序：with 与 without 共用同一相对顺序，with 恒为 all_cols，
        # without = all_cols 去掉目标组（保持相对顺序）。
        # 旧实现按「背景组顺序 + 目标组」拼 with，各组列序不同；LightGBM 按列序号
        # 分配线程、MLP 初始化与列序耦合，实测换序会让 NDCG 变 0.005~0.019，
        # 与若干 Δ 同量级 → 必须固定列序。
        all_cols = sum((gc[g] for g in ab.GROUPS), [])
        for gj, k, bk in cells:
            cols_with = all_cols
            cols_without = [c for c in all_cols if c not in set(gc[gj])]
            deltas, pw_all, po_all = [], [], []
            for seed in args.seeds:
                mw, mo = perf(arm, cols_with, seed), perf(arm, cols_without, seed)
                if mw is None or mo is None:
                    continue
                w, o = mw["ndcg@5"]["mean"], mo["ndcg@5"]["mean"]
                if w is None or o is None:
                    continue
                pw_all.append(w)
                po_all.append(o)
                deltas.append(float(w - o))
            if not deltas:
                continue
            results.append({
                "arm": arm, "group": gj, "k": k, "background": list(bk),
                "is_lofo": bool(k == len(ab.GROUPS) - 1),
                "n_cols_with": len(cols_with), "n_cols_without": len(cols_without),
                "n_seeds": len(deltas),
                "perf_with_median": round(float(np.median(pw_all)), 6),
                "perf_without_median": round(float(np.median(po_all)), 6),
                "per_seed_delta": [round(float(x), 6) for x in deltas],
                "delta_median": round(float(np.median(deltas)), 6),
            })

    full = (len(args.seeds) == len(ab.SEEDS)
            and {(r["arm"], r["group"], r["k"]) for r in results}
            == {(a, g, k) for a in arms for g, k, _ in cells})
    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "mode": "full" if full else "smoke",
        "label_version": ab.LABEL_VERSION,
        "protocol": {
            "groups": ab.GROUPS, "seeds": args.seeds, "holm_n": ab.N_COMPARISONS,
            "primary_metric": ab.PRIMARY_METRIC, "sample_frac": SAMPLE_FRAC,
            "train_target": ab.TRAIN_TARGET, "eval_target": ab.EVAL_TARGET,
            "train_filter": ab.TRAIN_FILTER, "eval_pool": ab.EVAL_POOL,
            "purge_days": ab.PURGE_DAYS, "survival_h": SURVIVAL_H,
        },
        "n_cells_done": len(results), "n_cells_planned": len(cells) * len(arms),
        "results": results,
    }
    fname = "ablation_v2.json" if full else "ablation_v2_smoke.json"
    (cfg.META_DIR / fname).write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    LOG.info("完成：%d 条 → %s（%s）", len(results), fname, out["mode"])
    print(json.dumps({"mode": out["mode"], "cells": len(results), "file": fname}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
