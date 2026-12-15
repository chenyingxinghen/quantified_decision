"""market 模型特征集变体对照（诊断用）。

协议（避免拿 Val 反复调参）：
- 变体在设计阶段固定，全部只在 Train 内做扩展窗口验证（fit≤2018→2019-2022，fit≤2020→2021-2022）；
- 选型规则写死：取「两个内层窗口 IC 同为正，且均值最大」的变体；
- 选定后 Val 只评估一次，报 IC / 20 日分块置换 p / Top 五分位超额 / 分年 IC。

用法：python scripts/experiments/eval_market_variants.py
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
from sklearn.linear_model import Ridge

from config import pipeline as cfg
from core.data.panels import load_market_labels, load_market_panel
from core.eval.metrics import rank_ic
from core.eval.null import block_null
from core.labels.market import market_playability, market_playability_stats
from scripts.models.common import date_masks

# 变体定义：设计期写死，不按 Val 增删
BASE = ["breadth_ma20", "up_ratio_ma20", "strong_minus_down", "limit_net", "limitup_premium",
        "hs300_mom20", "hs300_mom60", "hs300_vol20", "hs300_lpm20"]
EW = ["mom20", "mom60", "vol20", "down_vol_share", "rng_mean", "close_pos", "disp_ret"]
STATE = ["dd_250", "new_high60", "breadth_chg5", "amt_z20", "vol_ratio_20_60"]
VARIANTS = {
    "A_现状9列": BASE,
    "B_等权替换": ["breadth_ma20", "up_ratio_ma20", "strong_minus_down", "limit_net",
                 "limitup_premium", "mom20", "mom60", "vol20", "down_vol_share"],
    "C_等权+状态": ["breadth_ma20", "up_ratio_ma20", "strong_minus_down", "limit_net",
                 "limitup_premium", "mom20", "mom60", "vol20", "down_vol_share",
                 "dd_250", "new_high60", "breadth_chg5"],
    "D_C+快变量": ["breadth_ma20", "up_ratio_ma20", "strong_minus_down", "limit_net",
                 "limitup_premium", "mom20", "mom60", "vol20", "down_vol_share",
                 "dd_250", "new_high60", "breadth_chg5", "amt_z20", "disp_ret", "close_pos"],
    "E_精简6列": ["strong_minus_down", "limit_net", "mom60", "vol20", "dd_250", "breadth_chg5"],
}
INNER = [("2018-12-31", "2019-01-01", "2020-12-31"), ("2020-12-31", "2021-01-01", "2022-12-31")]


def _fit_predict(df, cols, tr_mask, te_mask, alpha=10.0):
    X = df[cols].to_numpy(dtype=float)
    mu, sd = np.nanmedian(X[tr_mask], axis=0), np.nanstd(X[tr_mask], axis=0)
    Z = np.clip((np.where(np.isfinite(X), X, mu) - mu) / np.where(sd > 1e-12, sd, 1), -10, 10)
    m = Ridge(alpha=alpha).fit(Z[tr_mask], df.loc[tr_mask, "y"])
    return m.predict(Z[te_mask])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    state = pd.read_parquet(cfg.DATA_DIR / "experiments" / "market_state.parquet").drop(
        columns=["is_macro_stale"], errors="ignore")
    state["date"] = state["date"].astype(str)
    panel = load_market_panel(cfg.SPLIT["val_end"])
    panel["date"] = panel["date"].astype(str)
    state = state.drop(columns=[c for c in state.columns if c in panel.columns and c != "date"])
    merged = panel.merge(state, on="date", how="left")

    lab = load_market_labels(range(2009, 2025))
    lab = lab[lab["is_censored"] == 0]
    results = {}
    for mode in ("positive_share", "upper_tail"):
        y = market_playability(lab[["date", "energy_label"]], mode=mode)
        df = merged.set_index("date").reindex(y.index).assign(y=y).dropna(subset=["y"]).reset_index()
        masks = date_masks(df["date"])
        print(f"\n=== label_mode={mode}  days={len(df)}")
        rows = []
        for name, cols in VARIANTS.items():
            inner = []
            for cut, a, b in INNER:
                tr = df["date"] <= cut
                te = df["date"].between(a, b)
                p = _fit_predict(df, cols, tr.to_numpy(), te.to_numpy())
                inner.append(rank_ic(p, df.loc[te, "y"].to_numpy()))
            rows.append({"variant": name, "n_feat": len(cols),
                         "inner1": inner[0], "inner2": inner[1], "inner_mean": float(np.mean(inner))})
            print(f"  {name:12s} n={len(cols):2d} inner(19-20)={inner[0]:+.4f} "
                  f"inner(21-22)={inner[1]:+.4f} mean={np.mean(inner):+.4f}")
        tab = pd.DataFrame(rows).set_index("variant")
        ok = tab[(tab["inner1"] > 0) & (tab["inner2"] > 0)]
        pick = ok["inner_mean"].idxmax() if len(ok) else tab["inner_mean"].idxmax()
        cols = VARIANTS[pick]
        print(f"  选型（内层窗口双正且均值最大）→ {pick}")

        # Val 只评估一次
        ytr = df.loc[masks["train"], "y"].to_numpy()
        yva = df.loc[masks["val"], "y"].to_numpy()
        p = _fit_predict(df, cols, masks["train"], masks["val"])
        ic = rank_ic(p, yva)
        b = block_null(rank_ic, ic, yva, p, block=20, reps=10000, seed=7)
        st = market_playability_stats(pd.Series(yva), pd.Series(p))
        g = df.loc[masks["val"]].assign(p=p)
        yearly = {k: round(rank_ic(s["p"], s["y"]), 4) for k, s in g.groupby(g["date"].str[:4])}
        print(f"  VAL: IC={ic:+.4f} 分块p={b['p']:.4f} top_vs_all={st['top_vs_all']:+.4f} "
              f"auc={st['auc_above_median']:.3f} yearly={yearly}")
        results[mode] = {"inner": tab.round(4).to_dict(orient="index"), "pick": pick,
                         "cols": cols, "val_ic": ic, "block_p": b["p"],
                         "top_vs_all": st["top_vs_all"], "yearly": yearly}

    if args.write:
        cfg.META_DIR.mkdir(parents=True, exist_ok=True)
        (cfg.META_DIR / "exp_market_variants.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
