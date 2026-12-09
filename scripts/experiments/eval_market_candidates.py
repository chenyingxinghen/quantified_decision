"""市场模型候选特征筛选与增量检验（诊断用）。

流程：
1) 全部候选按 2009-16 / 2017-20 / 2021-22（Train 内分段）与 2023 / 2024（Val 分段）分别算池化 Spearman IC；
2) 只保留「至少 5 个分段里 4 个同号且均值 |IC|>=0.05」的特征（稳定性硬筛，不按 Val 单独挑）；
3) Ridge / GBDT 两种探针在 Val 上各跑一次，报 IC、20 日分块置换 p、Top 五分位超额。

用法：python scripts/experiments/eval_market_candidates.py [--write]
"""
from __future__ import annotations
# NOTE（日志 39 之后）：面板特征已变更（market 换等权口径、industry 移除 rdsi/ritc/irt）。
# 本脚本的变体清单按变更前的面板写死，用于复现日志 39 的对照表；
# 在当前面板上重跑需按新列名调整，或回退面板。

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from config import pipeline as cfg
from core.data.panels import load_market_labels, load_market_panel
from core.eval.null import block_null
from core.eval.metrics import rank_ic
from core.labels.market import market_playability, market_playability_stats
from scripts.models.common import date_masks

LEVEL = {"idx_sh_000001_close", "idx_sh_000016_close", "idx_sh_000300_close",
         "idx_sh_000905_close", "idx_sz_399001_close", "idx_sz_399006_close"}


def within_block_ic(pred: np.ndarray, y: np.ndarray, block: int = 20) -> float:
    """块内（20 日）去均值后的 Spearman：衡量短程择时能力，与分块置换零假设同一口径。"""
    p = pd.Series(np.asarray(pred, dtype=float))
    q = pd.Series(np.asarray(y, dtype=float))
    b = np.arange(len(p)) // block
    p = p - p.groupby(b).transform("mean")
    q = q - q.groupby(b).transform("mean")
    return float(p.corr(q, method="spearman"))

BASE = ["breadth_ma20", "up_ratio_ma20", "strong_minus_down", "limit_net", "limitup_premium",
        "hs300_mom20", "hs300_mom60", "hs300_vol20", "hs300_lpm20"]
DROP = {"date", "is_macro_stale", "is_industry_stale", "macro_last_date", "industry_last_date",
        "mkt_n_stocks", "n", "amt_sum"}
SEGS = {"2009-16": ("2009", "2016"), "2017-20": ("2017", "2020"), "2021-22": ("2021", "2022"),
        "2023": ("2023", "2023"), "2024": ("2024", "2024")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--min-abs", type=float, default=0.05)
    args = ap.parse_args()

    state = pd.read_parquet(cfg.DATA_DIR / "experiments" / "market_state.parquet")
    state["date"] = state["date"].astype(str)
    panel = load_market_panel(cfg.SPLIT["val_end"])
    panel["date"] = panel["date"].astype(str)
    merged = panel.merge(state.drop(columns=["is_macro_stale"], errors="ignore"),
                         on="date", how="left", suffixes=("", "_s"))
    lab = load_market_labels(range(2009, 2025))
    lab = lab[lab["is_censored"] == 0]
    y = market_playability(lab[["date", "energy_label"]], mode="positive_share")
    df = merged.set_index("date").reindex(y.index).assign(y=y).dropna(subset=["y"]).reset_index()
    masks = date_masks(df["date"])
    cand = [c for c in df.columns
            if c not in DROP | {"y", "is_macro_stale"} | LEVEL
            and pd.api.types.is_numeric_dtype(df[c])]
    print(f"候选 {len(cand)} 个，train={masks['train'].sum()} val={masks['val'].sum()}")

    rows = []
    for c in cand:
        rec = {"feature": c}
        for name, (a, b) in SEGS.items():
            m = df["date"].str[:4].between(a, b) & df[c].notna()
            rec[name] = spearmanr(df.loc[m, c], df.loc[m, "y"]).statistic if m.sum() > 60 else np.nan
        rows.append(rec)
    tab = pd.DataFrame(rows).set_index("feature")
    tab["mean_seg"] = tab[list(SEGS)].mean(axis=1)
    tab["sign_consist"] = (np.sign(tab[list(SEGS)]).eq(np.sign(tab["mean_seg"]), axis=0)).sum(axis=1)
    tab = tab.sort_values("mean_seg")
    print("\n各分段 IC（按均值排序）：")
    print(tab.round(4).to_string())

    keep = tab[(tab["sign_consist"] >= 4) & (tab["mean_seg"].abs() >= args.min_abs)].index.tolist()
    print(f"\n通过稳定性硬筛（≥4/5 同号且 |均值|>= {args.min_abs}）：{len(keep)} 个")
    print(keep)

    # ---- Ridge：现有 9 列 vs 9 列 + 新增合格列 ----
    def run(cols: list[str], tag: str) -> dict:
        sub = df[cols + ["y", "date"]].copy()
        X = sub[cols].to_numpy(dtype=float)
        mu, sd = np.nanmean(X[masks["train"]], axis=0), np.nanstd(X[masks["train"]], axis=0)
        Z = np.clip((X - mu) / np.where(sd > 1e-12, sd, 1), -10, 10)
        Z = np.where(np.isfinite(Z), Z, 0.0)
        ytr = df.loc[masks["train"], "y"].to_numpy()
        yva = df.loc[masks["val"], "y"].to_numpy()
        p = Ridge(alpha=1.0).fit(Z[masks["train"]], ytr).predict(Z[masks["val"]])
        ic = rank_ic(p, yva)
        b = block_null(rank_ic, ic, yva, p, block=20, reps=10000, seed=7)
        st = market_playability_stats(pd.Series(yva), pd.Series(p))
        wic = within_block_ic(p, yva)
        g = df.loc[masks["val"]].assign(p=p)
        yearly = {yr: round(rank_ic(s["p"], s["y"]), 4) for yr, s in g.groupby(g["date"].str[:4])}
        print(f"  {tag:28s} IC={ic:+.4f} 块内IC={wic:+.4f} 分块p={b['p']:.4f} "
              f"top_vs_all={st['top_vs_all']:+.4f} yearly={yearly}")
        return {"tag": tag, "ic": ic, "within_block_ic": wic, "block_p": b["p"],
                "top_vs_all": st["top_vs_all"], "yearly": yearly, "cols": cols}

    print("\nRidge 对照：")
    base = run(BASE, "现有 9 列")
    new = [c for c in keep if c not in BASE]
    full = run(BASE + new, f"现有 9 + 新增 {len(new)}")
    only_new = run(new, f"仅新增 {len(new)}")

    # ---- GBDT 探针（非线性上限，不作为门禁模型）----
    X = df[BASE + new].to_numpy(dtype=float)
    med = np.nanmedian(X[masks["train"]], axis=0)
    X = np.where(np.isfinite(X), X, med)
    gbr = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=3,
                                        min_samples_leaf=40, l2_regularization=1.0,
                                        random_state=7).fit(X[masks["train"]], df.loc[masks["train"], "y"])
    pg = gbr.predict(X[masks["val"]])
    yva = df.loc[masks["val"], "y"].to_numpy()
    icg = rank_ic(pg, yva)
    bg = block_null(rank_ic, icg, yva, pg, block=20, reps=10000, seed=7)
    stg = market_playability_stats(pd.Series(yva), pd.Series(pg))
    print(f"  {'GBDT 探针':28s} IC={icg:+.4f} 分块p={bg['p']:.4f} top_vs_all={stg['top_vs_all']:+.4f}")

    if args.write:
        cfg.META_DIR.mkdir(parents=True, exist_ok=True)
        (cfg.META_DIR / "exp_market_candidates.json").write_text(
            json.dumps({"segments": {k: list(v) for k, v in SEGS.items()},
                        "ic_table": tab.round(4).to_dict(orient="index"),
                        "keep": keep, "ridge_base": base, "ridge_full": full,
                        "ridge_only_new": only_new,
                        "gbdt": {"ic": icg, "block_p": bg["p"], "top_vs_all": stg["top_vs_all"]}},
                       ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
