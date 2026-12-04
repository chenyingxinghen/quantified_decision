"""45：rank head 排序基准与实际持有窗口收益的对齐诊断。

问题：
1. rank head 拟合的目标是 `energy_label`（单位时间残差 × 路径效率，clip ±0.05）；
2. 实际关心的是「按傻瓜式执行（T+1 买、持有 k 日卖）能拿到的最终收益」；
3. 两者是否具有**足够稳定的单调表征关系**——跨种子、跨月份、分桶单调。

口径：与丙方案选定配置一致（ridge + 全池 + w_neg=1.0，目标 energy_label，非事件 y=0）。
评估：2023–2024 全池（purge 与 33 号一致）。

同时测量四类目标：
- `eval_energy`：模型被训练去排序的目标本身；
- `event_return`：完成事件的标签出场最终收益（持有期可变，均值约 4.5 日）；
- `fwd5` / `fwd10`：T+1 收盘买入、固定持有 5/10 日后卖出的收益（傻瓜式执行）；
- `hold_days`：持有期，检查分数是否偏向短持有。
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
from scipy.stats import spearmanr

ROOT = Path("G:/ai_proj/quantified_research")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import ablation as ab  # noqa: E402
from config import pipeline as cfg  # noqa: E402
from scripts import common  # noqa: E402

LOG = common.get_logger("rank_target_vs_return", "rank_target_vs_return.log")
TRAIN_YEARS = list(range(2009, 2023))
EVAL_YEARS = [2023, 2024]
W_NEG = 1.0
SEEDS = [7, 17, 27, 37, 47]
HORIZONS = [5, 10]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 10:
        return np.nan
    try:
        return float(spearmanr(x[ok], y[ok]).statistic)
    except Exception:
        return np.nan


def _daily_spearman(df: pd.DataFrame, score_col: str, target: str,
                    mask: pd.Series | None = None) -> pd.DataFrame:
    """逐日截面 Spearman 序列。"""
    rows = []
    if mask is not None:
        df = df[mask]
    for dt, g in df.groupby("date", sort=True):
        s = _spearman(g[score_col].to_numpy(), g[target].to_numpy())
        if np.isfinite(s):
            rows.append((dt, s))
    out = pd.DataFrame(rows, columns=["date", "ic"])
    out["month"] = out["date"].astype(str).str.slice(0, 7)
    return out


def _summ(ic: pd.DataFrame) -> dict:
    if ic.empty:
        return {"n_days": 0}
    v = ic["ic"].to_numpy()
    by_month = ic.groupby("month")["ic"].mean()
    return {
        "n_days": int(len(v)),
        "mean": float(v.mean()),
        "median": float(np.median(v)),
        "std": float(v.std(ddof=0)),
        "ir": float(v.mean() / v.std(ddof=0)) if v.std(ddof=0) > 0 else None,
        "pos_ratio": float((v > 0).mean()),
        "month_pos_ratio": float((by_month > 0).mean()),
        "month_worst": float(by_month.min()),
        "month_best": float(by_month.max()),
        "monthly": {k: float(x) for k, x in by_month.items()},
    }


def _decile_means(df: pd.DataFrame, score_col: str, target: str,
                  mask: pd.Series | None = None, n_bins: int = 10) -> dict:
    """逐日按分数切等频桶，桶内目标均值再对日期等权平均。"""
    if mask is not None:
        df = df[mask]
    acc = np.zeros(n_bins)
    cnt = np.zeros(n_bins)
    for _, g in df.groupby("date", sort=True):
        s = g[score_col].to_numpy(dtype="float64")
        t = g[target].to_numpy(dtype="float64")
        ok = np.isfinite(s) & np.isfinite(t)
        if ok.sum() < n_bins * 5:
            continue
        s, t = s[ok], t[ok]
        r = pd.Series(s).rank(method="first").to_numpy() - 1
        b = np.minimum((r / len(s) * n_bins).astype(int), n_bins - 1)
        means = np.bincount(b, weights=t, minlength=n_bins) / np.bincount(b, minlength=n_bins)
        acc += means
        cnt += 1
    if cnt.max() == 0:
        return {"deciles": [], "monotonicity": None, "top_minus_bottom": None}
    means = acc / cnt
    mono = float(spearmanr(np.arange(n_bins), means).statistic)
    return {"deciles": [float(x) for x in means], "monotonicity": mono,
            "top_minus_bottom": float(means[-1] - means[0]), "n_days": int(cnt.max())}


def _topk(df: pd.DataFrame, score_col: str, k: int = 5) -> pd.DataFrame:
    """每日按分数取 TopK（不设 p_valid 门槛，纯排序口径）。"""
    order = np.lexsort((-df[score_col].to_numpy(), df["date"].to_numpy()))
    ds = df["date"].to_numpy()[order]
    rows = []
    start = 0
    for i in range(1, len(ds) + 1):
        if i == len(ds) or ds[i] != ds[start]:
            rows.append(order[start:start + k])
            start = i
    idx = np.concatenate(rows)
    return df.iloc[idx]


def _topk_metrics(df: pd.DataFrame, score_col: str) -> dict:
    top = _topk(df, score_col)
    ev = (top["event_observed"] == 1) & (top["is_stuck"] == 0)
    pool_fwd5 = df.groupby("date")["fwd5"].mean()
    top_fwd5 = top.groupby("date")["fwd5"].mean()
    pool_fwd10 = df.groupby("date")["fwd10"].mean()
    top_fwd10 = top.groupby("date")["fwd10"].mean()
    return {
        "hit_rate": float(ev.mean()),
        "event_return_mean": float(top.loc[ev, "event_return"].mean()) if ev.any() else None,
        "hold_days_mean": float(top.loc[ev, "hold_days"].mean()) if ev.any() else None,
        "fwd5_mean": float(top["fwd5"].mean()),
        "pool_fwd5_mean": float(df["fwd5"].mean()),
        "fwd5_excess": float(top_fwd5.mean() - pool_fwd5.mean()),
        "fwd10_mean": float(top["fwd10"].mean()),
        "fwd10_excess": float(top_fwd10.mean() - pool_fwd10.mean()),
        "top_fwd5_month_pos_ratio": float((top_fwd5 > 0).mean()),
        "top_fwd5_excess_month_pos_ratio": float((top_fwd5 - pool_fwd5 > 0).mean()),
    }


def _forward_returns(years: list[int]) -> pd.DataFrame:
    """T+1 收盘买入、固定持有 k 日的收益；要求 T+1 可买、T+1+k 可卖。"""
    frames = []
    for y in years:
        p = cfg.CLEAN_DIR / f"daily_{y}.parquet"
        if not p.exists():
            continue
        frames.append(pd.read_parquet(p, columns=["date", "code", "pctChg",
                                                  "is_buyable", "is_sellable"]))
    d = pd.concat(frames, ignore_index=True)
    d["date"] = d["date"].astype(str)
    d = d.sort_values(["code", "date"]).reset_index(drop=True)
    r = d["pctChg"].fillna(0.0).to_numpy(dtype="float64") / 100.0
    d["_lr"] = np.log1p(r)
    g = d.groupby("code", sort=False)
    d["_cum"] = g["_lr"].cumsum()
    out = d[["date", "code"]].copy()
    buyable = g["is_buyable"].shift(-1).fillna(False).astype(bool)
    out["_buy_ok"] = buyable.to_numpy()
    for k in HORIZONS:
        l1 = g["_cum"].shift(-1)
        lk = g["_cum"].shift(-(1 + k))
        sellable = g["is_sellable"].shift(-(1 + k)).fillna(False).astype(bool)
        fwd = np.expm1(lk.to_numpy() - l1.to_numpy())
        ok = buyable.to_numpy() & sellable.to_numpy()
        out[f"fwd{k}"] = np.where(ok, fwd, np.nan)
    return out.drop(columns=["_buy_ok"])


def _fit_ridge(tr: pd.DataFrame, cols: list[str], ev: pd.DataFrame, m33,
               target: str = "energy_label") -> np.ndarray:
    """target=energy_label 时复刻丙方案口径；target=fwd5/fwd10 时全样本等权。"""
    from sklearn.linear_model import Ridge
    Xtr = tr[cols].to_numpy(dtype="float32")
    Xe = ev[cols].to_numpy(dtype="float32")
    Xtr, Xe = m33._prep(Xtr, Xe)
    if target == "energy_label":
        y = tr["energy_label"].to_numpy(dtype="float32")
        y = np.where(np.isfinite(y), y, 0.0).astype("float32")
        is_ev = ((tr["event_observed"].to_numpy() == 1)
                 & (tr["is_stuck"].to_numpy() == 0))
        w = np.where(is_ev, 1.0, W_NEG).astype("float32")
    else:
        y = tr[target].to_numpy(dtype="float32")
        ok = np.isfinite(y)
        Xtr, y = Xtr[ok], y[ok]
        w = np.ones(len(y), dtype="float32")
    model = Ridge(alpha=1.0)
    model.fit(Xtr, y, sample_weight=w)
    return model.predict(Xe).astype("float32")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    ap.add_argument("--train-target", default="energy_label",
                    choices=["energy_label", "fwd5", "fwd10"],
                    help="rank head 的训练目标；energy_label=丙方案口径")
    ap.add_argument("--gate", type=float, default=None,
                    help="若给出，则额外评估 p_valid ≥ gate 的候选池内 Top5")
    args = ap.parse_args()

    t0 = time.time()
    m33 = _load("a33", "scripts/pipeline/33_stage1_v2.py")
    gc = m33.group_columns()
    cols = sum((gc[g] for g in ab.GROUPS), [])
    LOG.info("特征列 %d；训练 %s；评估 %s；目标 %s",
             len(cols), TRAIN_YEARS[0], EVAL_YEARS, args.train_target)

    LOG.info("计算 T+1 固定持有收益（fwd5/fwd10）…")
    fwd_years = sorted(set(TRAIN_YEARS + [2022, 2023, 2024, 2025]))
    fwd = _forward_returns(fwd_years)
    LOG.info("固定持有收益完成：%d 行", len(fwd))

    out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "config": {"arm": "ridge", "w_neg": W_NEG, "target": args.train_target,
                      "seeds": args.seeds, "eval_years": EVAL_YEARS,
                      "n_cols": len(cols)},
           "seeds": {}}

    for seed in args.seeds:
        LOG.info("seed=%d 加载训练面板（全池 12%% 日抽样）…", seed)
        tr = m33.load_panel(TRAIN_YEARS, cols, sample=True, seed=seed,
                            split_end=ab.SPLIT["train_end"], pool="all")
        if args.train_target in ("fwd5", "fwd10"):
            tr = tr.merge(fwd, on=["code", "date"], how="left")
            tr = tr[np.isfinite(tr[args.train_target].to_numpy())]
        LOG.info("seed=%d 训练行=%d，加载评估面板…", seed, len(tr))
        ev = m33.load_panel(EVAL_YEARS, cols, sample=False, seed=seed,
                            split_end=ab.SPLIT["val_end"], pool="all")
        ev = ev.merge(fwd, on=["code", "date"], how="left")
        LOG.info("seed=%d 评估行=%d，拟合…", seed, len(ev))
        score = _fit_ridge(tr, cols, ev, m33, target=args.train_target)
        ev["score"] = score

        is_event = ((ev["event_observed"] == 1) & (ev["is_stuck"] == 0)
                    & ev["event_return"].notna())
        mid_hold = is_event & ev["hold_days"].between(3, 6)

        rec = {"n_eval": int(len(ev)), "n_events": int(is_event.sum())}
        rec["ic"] = {
            "eval_energy": _summ(_daily_spearman(ev, "score", "eval_energy")),
            "event_return": _summ(_daily_spearman(ev, "score", "event_return", is_event)),
            "event_return_mid_hold": _summ(_daily_spearman(ev, "score", "event_return", mid_hold)),
            "event_return_resid": _summ(_daily_spearman(ev, "score", "event_return_resid", is_event)),
            "hold_days": _summ(_daily_spearman(ev, "score", "hold_days", is_event)),
            "fwd5": _summ(_daily_spearman(ev, "score", "fwd5")),
            "fwd10": _summ(_daily_spearman(ev, "score", "fwd10")),
            # 排序基准自身的对齐性：energy_label 与实际最终收益
            "label_energy_vs_event_return": _summ(
                _daily_spearman(ev, "energy_label", "event_return", is_event)),
            "label_energy_vs_event_return_resid": _summ(
                _daily_spearman(ev, "energy_label", "event_return_resid", is_event)),
        }
        rec["deciles"] = {
            "event_return": _decile_means(ev, "score", "event_return", is_event),
            "fwd5": _decile_means(ev, "score", "fwd5"),
            "eval_energy": _decile_means(ev, "score", "eval_energy"),
        }
        rec["top5"] = _topk_metrics(ev, "score")
        if args.gate is not None:
            aux = m33._aux_models(tr, cols, seed)
            p_valid, _ = m33.aux_predict(aux, ev, cols)
            ev["p_valid"] = p_valid
            gated = ev[ev["p_valid"] >= args.gate]
            rec["gated"] = {
                "gate": args.gate,
                "n_rows": int(len(gated)),
                "top5": _topk_metrics(gated, "score"),
                "ic_fwd5": _summ(_daily_spearman(gated, "score", "fwd5")),
                "ic_event_return": _summ(_daily_spearman(
                    gated, "score", "event_return", is_event.loc[gated.index])),
            }
        out["seeds"][str(seed)] = rec
        LOG.info("seed=%d 完成：IC(eval_energy)=%.4f IC(event_return)=%.4f "
                 "IC(fwd5)=%.4f top5_fwd5_excess=%.4f",
                 seed, rec["ic"]["eval_energy"]["mean"], rec["ic"]["event_return"]["mean"],
                 rec["ic"]["fwd5"]["mean"], rec["top5"]["fwd5_excess"])

    out["elapsed_s"] = round(time.time() - t0, 1)
    suffix = "" if args.gate is None else f"_gate{args.gate}"
    p = cfg.META_DIR / f"rank_target_vs_return_{args.train_target}{suffix}.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    LOG.info("产物：%s（%.1fs）", p, out["elapsed_s"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
