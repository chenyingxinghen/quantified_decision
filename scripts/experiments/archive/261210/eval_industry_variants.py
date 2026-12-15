"""industry 模型特征集变体对照（诊断用）。

协议同 market：变体设计期固定 → Train 内扩展窗口验证选型 → Val 只评估一次。
输入变换统一用「逐日截面去均值」（横截面排序任务不应拟合行业固定效应）。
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
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import Ridge

from config import pipeline as cfg
from core.data.panels import load_industry_panel
from core.labels.industry import industry_excess_return
from scripts.models.common import date_masks

OLD = ["resid_mom20", "resid_mom60", "dbcd", "surge_amp", "surge_days", "surge_slope",
       "amt_share", "turn_mean", "excess_vol_pct", "up_ratio_ind", "limit_touch",
       "rdsi", "ritc", "irt"]
NEW_MOM = ["mom20", "mom60", "mom120", "mom250", "rps120", "rps250"]
NEW_VAL = ["ep", "bp"]
NEW_FUND = ["roe_med", "yoyni_med", "yoyeps_med"]
NEW_STR = ["disp_ind", "high_share", "low_share", "amt_share_chg5", "turn_rel_chg5",
           "beta_ind", "corr_ind"]
VARIANTS = {
    "A_现状14": OLD,
    "B_旧动量+估值": ["resid_mom20", "resid_mom60", "dbcd", "ep", "bp"],
    "C_估值+基本面": NEW_VAL + NEW_FUND + ["disp_ind", "amt_share_chg5"],
    "D_长动量+估值": ["mom120", "mom250", "rps120", "rps250"] + NEW_VAL + NEW_FUND,
    "E_全机制": ["resid_mom20", "dbcd", "mom120", "rps250", "ep", "bp", "roe_med",
               "yoyni_med", "disp_ind", "high_share", "amt_share_chg5", "turn_rel_chg5",
               "corr_ind", "excess_vol_pct"],
}
SEGS = {"2009-16": ("2009", "2016"), "2017-20": ("2017", "2020"), "2021-22": ("2021", "2022"),
        "2023": ("2023", "2023"), "2024": ("2024", "2024")}
INNER = [("2018-12-31", "2019-01-01", "2020-12-31"), ("2020-12-31", "2021-01-01", "2022-12-31")]


def daily_ic(p: pd.DataFrame, y: pd.DataFrame) -> pd.Series:
    out = {}
    for d in p.index:
        a, b = p.loc[d].to_numpy(dtype=float), y.loc[d].to_numpy(dtype=float)
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() >= 12 and np.std(a[ok]) > 0 and np.std(b[ok]) > 0:
            out[d] = spearmanr(a[ok], b[ok]).statistic
    return pd.Series(out, dtype=float)


def cs_demean(frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    g = frame.groupby("date")
    return frame[cols] - g[cols].transform("mean")


def fit_predict(df: pd.DataFrame, cols: list[str], tr, te, alpha: float = 10.0) -> np.ndarray:
    X = cs_demean(df, cols).to_numpy(dtype=float)
    mu, sd = np.nanmedian(X[tr], axis=0), np.nanstd(X[tr], axis=0)
    Z = np.clip((np.where(np.isfinite(X), X, mu) - mu) / np.where(sd > 1e-12, sd, 1), -10, 10)
    m = Ridge(alpha=alpha).fit(Z[tr], df.loc[tr, "label"])
    return m.predict(Z[te])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    panel = load_industry_panel(cfg.SPLIT["val_end"])
    state = pd.read_parquet(cfg.DATA_DIR / "experiments" / "industry_state.parquet")
    state["date"] = state["date"].astype(str)
    overlap = [c for c in state.columns if c in panel.columns and c not in ("date", "industry")]
    merged = panel.merge(state.drop(columns=["industry_return", "n_stocks"] + overlap),
                         on=["date", "industry"], how="left")
    market = pd.read_parquet(cfg.CLEAN_DIR / "market_daily.parquet", columns=["date", "mkt_ret_ew"],
                             filters=[("date", "<=", cfg.SPLIT["val_end"])]
                             ).set_index("date")["mkt_ret_ew"].sort_index()

    results = {}
    for h in (5, 20):
        lab = industry_excess_return(merged[["date", "industry", "industry_return"]],
                                     market, horizon=h)
        df = merged.merge(lab, on=["date", "industry"], how="inner").sort_values(["date", "industry"])
        masks = date_masks(df["date"])
        print(f"\n=== h={h}  rows={len(df)} train={masks['train'].sum()} val={masks['val'].sum()}")

        # 单变量逐日截面 IC（分段）
        rows = []
        cand = [c for c in merged.columns if c not in ("date", "industry", "label", "industry_return")]
        for c in cand:
            rec = {"feature": c}
            p = df.pivot(index="date", columns="industry", values=c)
            y = df.pivot(index="date", columns="industry", values="label")
            ic = daily_ic(p, y)
            for k, (a, b) in SEGS.items():
                yrs = pd.Series(ic.index.str[:4], index=ic.index).between(a, b)
                s = ic[yrs.to_numpy()]
                rec[k] = float(s.mean()) if len(s) else np.nan
            rec["mean"] = float(np.nanmean([rec[k] for k in SEGS]))
            rec["consist"] = int(np.sum(np.sign([rec[k] for k in SEGS]) == np.sign(rec["mean"])))
            rows.append(rec)
        tab = pd.DataFrame(rows).set_index("feature").sort_values("mean")
        print(tab.round(4).to_string())

        print("\n变体（cs_demean + Ridge，内层窗口选型）：")
        out = {}
        for name, cols in VARIANTS.items():
            inner = []
            for cut, a, b in INNER:
                tr = (df["date"] <= cut).to_numpy()
                te = df["date"].between(a, b).to_numpy()
                pred = fit_predict(df, cols, tr, te)
                sub = df.loc[te, ["date", "industry", "label"]].assign(pred=pred)
                ic = daily_ic(sub.pivot(index="date", columns="industry", values="pred"),
                              sub.pivot(index="date", columns="industry", values="label"))
                inner.append(float(ic.mean()))
            out[name] = {"inner1": inner[0], "inner2": inner[1], "mean": float(np.mean(inner)),
                         "n": len(cols)}
            print(f"  {name:12s} n={len(cols):2d} inner(19-20)={inner[0]:+.4f} "
                  f"inner(21-22)={inner[1]:+.4f} mean={np.mean(inner):+.4f}")

        ok = {k: v for k, v in out.items() if v["inner1"] > 0 and v["inner2"] > 0}
        pick = max(ok, key=lambda k: ok[k]["mean"]) if ok else max(out, key=lambda k: out[k]["mean"])
        cols = VARIANTS[pick]
        pred = fit_predict(df, cols, masks["train"], masks["val"])
        sub = df.loc[masks["val"], ["date", "industry", "label"]].assign(pred=pred)
        p = sub.pivot(index="date", columns="industry", values="pred")
        y = sub.pivot(index="date", columns="industry", values="label").reindex_like(p)
        ic = daily_ic(p, y)
        top = np.argsort(-p.to_numpy(), axis=1, kind="stable")[:, :5]
        exc = float(np.take_along_axis(y.to_numpy(), top, axis=1).mean())
        yearly = {k: round(float(ic[ic.index.str[:4] == k].mean()), 4) for k in ("2023", "2024")}
        print(f"  选型 → {pick}；VAL 日均IC={ic.mean():+.4f} yearly={yearly} Top5超额={exc:+.5f}")
        results[h] = {"pick": pick, "val_ic": float(ic.mean()), "yearly": yearly,
                      "top5_excess": exc, "variants": out,
                      "ic_table": tab.round(4).to_dict(orient="index")}

    if args.write:
        cfg.META_DIR.mkdir(parents=True, exist_ok=True)
        (cfg.META_DIR / "exp_industry_variants.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
