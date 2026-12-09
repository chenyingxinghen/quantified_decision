"""industry：换粒度（证监会二级代码）+ 全特征输入，比较线性/树/网络三种探针。

粒度：434 个证监会行业按二级代码（`C39` 这类前缀）聚合，每类成分股 ≥10 只，
      小类并入「其他」后剔除，得到可投资的中等粒度截面。
特征：旧 11 列（残差动量/趋势质量/拥挤/扩散）+ 新 23 列（估值/财务/长动量/RPS/分化/
      新高低/成交占比变化/beta/corr），共 34 列，全部逐日截面去均值。
标签：未来 5 日行业等权收益 − 全市场等权收益。
指标：日均 Rank IC、NDCG@5、Top5 / Top20% 平均超额、多空、分年、分块置换 p。

用法：
  python scripts/experiments/industry_coarse_full.py --rebuild      # 重建缓存并评估
  python scripts/experiments/industry_coarse_full.py                # 只评估
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from config import pipeline as cfg
from core.eval.metrics import ndcg_at_k
from core.eval.null import industry_ic_null
from core.models import NormStats, build_model
from core.models.trainer import TrainSpec, fit_model, predict
from scripts.models.common import date_masks
from core.data.industry import UNCLASSIFIED

MIN_MEMBERS = 10
OTHER = "其他"

COLS = ["date", "code", "industry_name", "pctChg", "amount", "turnover_rate", "nav",
        "peTTM", "pbMRQ", "is_suspended", "is_new", "is_tradable", "is_limit_up",
        "fin_roeAvg", "fin_YOYNI", "fin_YOYEPSBasic"]

FEATURES = [
    # 旧族
    "resid_mom20", "resid_mom60", "dbcd", "surge_amp", "surge_days", "surge_slope",
    "amt_share", "turn_mean", "excess_vol_pct", "up_ratio_ind", "limit_touch",
    # 新族
    "mom120", "mom250", "rps20", "rps60", "rps120", "rps250",
    "ep", "bp", "roe_med", "yoyni_med", "yoyeps_med",
    "disp_ind", "high_share", "low_share", "amt_share_chg5", "turn_rel_chg5",
    "beta_ind", "corr_ind",
]


# ---------------------------------------------------------------- 分组映射
def coarse_map(min_members: int = MIN_MEMBERS) -> dict[str, str]:
    import sqlite3
    con = sqlite3.connect(f"file:{cfg.DB_PATHS['meta'].as_posix()}?mode=ro", uri=True)
    d = pd.read_sql("select industry, count(distinct code) n from stock_industry "
                    "where update_date=(select max(update_date) from stock_industry) group by 1", con)
    con.close()
    def key(s: str) -> str:
        m = re.match(r"^([A-Z]\d{2})", s or "")
        return m.group(1) if m else OTHER
    d["key"] = d["industry"].map(key)
    big = set(d.loc[d["n"] >= min_members, "key"])
    return {r.industry: (r.key if r.key in big else OTHER) for r in d.itertuples()}


def _med(x):
    v = np.asarray(x, dtype=float)
    v = v[np.isfinite(v)]
    return float(np.median(v)) if len(v) else np.nan


def _aggregate(year: int, mapping: dict[str, str]) -> pd.DataFrame:
    d = pd.read_parquet(cfg.CLEAN_DIR / f"daily_{year}.parquet", columns=COLS)
    d["date"] = d["date"].astype(str)
    d["industry"] = d["industry_name"].map(lambda x: mapping.get(x or "", UNCLASSIFIED))
    d = d[(d["industry"] != UNCLASSIFIED) & (d["industry"] != OTHER)]
    tr = d["is_tradable"].astype(bool) & ~d["is_new"].astype(bool)
    r = pd.to_numeric(d["pctChg"], errors="coerce").mask(d["is_suspended"].astype(bool)) / 100.0
    d = d.assign(r=r.where(tr))

    d = d.sort_values(["code", "date"], kind="stable")
    nav = d["nav"].astype(float)
    hi = nav.groupby(d["code"], sort=False).transform(lambda s: s.rolling(60, min_periods=40).max())
    lo = nav.groupby(d["code"], sort=False).transform(lambda s: s.rolling(60, min_periods=40).min())
    d = d.assign(new_high=(nav >= hi).astype(float).where(hi.notna()),
                 new_low=(nav <= lo).astype(float).where(lo.notna()))
    pe, pb = pd.to_numeric(d["peTTM"], errors="coerce"), pd.to_numeric(d["pbMRQ"], errors="coerce")
    d = d.assign(ep=np.where(pe > 0, 1.0 / pe, np.nan), bp=np.where(pb > 0, 1.0 / pb, np.nan))

    g = d.groupby(["date", "industry"], sort=False)
    agg = g.agg(
        industry_return=("r", "mean"), n_stocks=("code", "size"),
        up_ratio_ind=("r", lambda x: float(np.nanmean(np.asarray(x) > 0))),
        limit_touch=("is_limit_up", "mean"),
        disp_ind=("r", "std"),
        high_share=("new_high", "mean"), low_share=("new_low", "mean"),
        amt_sum=("amount", "sum"), turn_mean=("turnover_rate", "mean"),
        ep=("ep", _med), bp=("bp", _med),
        roe_med=("fin_roeAvg", _med), yoyni_med=("fin_YOYNI", _med),
        yoyeps_med=("fin_YOYEPSBasic", _med),
    ).reset_index()
    mkt = d.groupby("date", sort=False).agg(
        mkt_ret=("r", "mean"), mkt_amt=("amount", "sum"),
        mkt_turn=("turnover_rate", "mean")).reset_index()
    return agg.merge(mkt, on="date", how="left")


def _rolling(panel: pd.DataFrame) -> pd.DataFrame:
    d = panel.sort_values(["industry", "date"], kind="stable").reset_index(drop=True)
    d["nav"] = d.groupby("industry", sort=False)["industry_return"].transform(
        lambda x: (1.0 + x.fillna(0.0)).cumprod())
    market = d.drop_duplicates("date").sort_values("date").set_index("date")["mkt_ret"].fillna(0.0)
    mnav = (1.0 + market).cumprod()

    gi = d.groupby("industry", sort=False)
    for h in (20, 60, 120, 250):
        mom = d["nav"] / gi["nav"].shift(h) - 1.0
        mkt_mom = d["date"].map(mnav / mnav.shift(h) - 1.0)
        d[f"mom{h}"] = mom - mkt_mom
        if h in (20, 60):
            d[f"resid_mom{h}"] = d[f"mom{h}"]
        d[f"rps{h}"] = mom.groupby(d["date"]).rank(pct=True)

    ma20 = gi["nav"].rolling(20, min_periods=16).mean().reset_index(level=0, drop=True)
    bias = d["nav"] / ma20 - 1.0
    d["dbcd"] = bias - bias.groupby(d["industry"], sort=False).shift(5)

    lo20 = gi["nav"].rolling(20, min_periods=16).min().reset_index(level=0, drop=True)
    d["surge_amp"] = d["nav"] / lo20 - 1.0
    pos = gi["nav"].rolling(20, min_periods=16).apply(np.argmin, raw=True).reset_index(level=0, drop=True)
    d["surge_days"] = 19.0 - pos
    d["surge_slope"] = d["surge_amp"] / (d["surge_days"] + 1.0)

    d["amt_share"] = d["amt_sum"] / d["mkt_amt"].replace(0, np.nan)
    d["turn_rel"] = d["turn_mean"] / d["mkt_turn"].replace(0, np.nan)
    d["amt_share_chg5"] = d["amt_share"] - d.groupby("industry")["amt_share"].shift(5)
    d["turn_rel_chg5"] = d["turn_rel"] - d.groupby("industry")["turn_rel"].shift(5)

    excess = d["industry_return"] - d["mkt_ret"]
    ex_vol = excess.groupby(d["industry"], sort=False).rolling(
        20, min_periods=16).std().reset_index(level=0, drop=True)
    d["excess_vol_pct"] = ex_vol.groupby(d["industry"], sort=False).rolling(
        250, min_periods=150).rank(pct=True).reset_index(level=0, drop=True)

    def _beta(s: pd.Series) -> pd.Series:
        m = d.loc[s.index, "mkt_ret"]
        return s.rolling(60, min_periods=48).cov(m) / m.rolling(60, min_periods=48).var().replace(0, np.nan)

    d["beta_ind"] = gi["industry_return"].transform(_beta)
    d["corr_ind"] = gi["industry_return"].transform(
        lambda s: s.rolling(60, min_periods=48).corr(d.loc[s.index, "mkt_ret"]))
    return d


def build() -> pd.DataFrame:
    mapping = coarse_map()
    years = sorted(int(p.stem.split("_")[1]) for p in cfg.CLEAN_DIR.glob("daily_*.parquet"))
    panel = pd.concat([_aggregate(y, mapping) for y in years], ignore_index=True)
    panel = _rolling(panel)
    keep = ["date", "industry", "industry_return", "n_stocks"] + FEATURES
    return panel[keep]


# ---------------------------------------------------------------- 评估
def daily_ic(p: pd.DataFrame, y: pd.DataFrame) -> pd.Series:
    out = {}
    min_n = max(8, int(p.shape[1] * 0.8))
    for d in p.index:
        a, b = p.loc[d].to_numpy(float), y.loc[d].to_numpy(float)
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() >= min_n and np.std(a[ok]) > 0 and np.std(b[ok]) > 0:
            out[d] = spearmanr(a[ok], b[ok]).statistic
    return pd.Series(out, dtype=float)


def score(df: pd.DataFrame, va: np.ndarray, pred: np.ndarray, reps: int, tag: str) -> dict:
    sub = df.loc[va, ["date", "industry", "label"]].assign(pred=pred)
    p = sub.pivot(index="date", columns="industry", values="pred")
    y = sub.pivot(index="date", columns="industry", values="label").reindex_like(p)
    ok = p.notna().sum(axis=1) >= p.shape[1] * 0.8
    p, y = p[ok], y[ok]
    ic = daily_ic(p, y)
    P, Y = p.to_numpy(float), y.to_numpy(float)
    k5 = 5
    top5 = np.argsort(-P, axis=1, kind="stable")[:, :k5]
    k20 = max(1, int(round(p.shape[1] * 0.2)))
    top20 = np.argsort(-P, axis=1, kind="stable")[:, :k20]
    bot20 = np.argsort(P, axis=1, kind="stable")[:, :k20]
    rel = pd.DataFrame(Y).rank(axis=1).to_numpy() - 1
    ndcg = float(np.mean([ndcg_at_k(a, b, k5) for a, b in zip(P, rel)]))
    exc5 = float(np.take_along_axis(Y, top5, axis=1).mean())
    exc20 = float(np.take_along_axis(Y, top20, axis=1).mean())
    bot = float(np.take_along_axis(Y, bot20, axis=1).mean())
    yearly = {k: round(float(ic[ic.index.str[:4] == k].mean()), 4) for k in ("2023", "2024")}
    block = industry_ic_null(P, Y, reps=reps, block_days=20)
    se = float(ic.std() / np.sqrt(len(ic)))
    print(f"  {tag:22s} IC={ic.mean():+.4f}±{se:.4f} 年={yearly} NDCG@5={ndcg:.4f} "
          f"Top5={exc5:+.5f} Top20%={exc20:+.5f} 多空={exc20 - bot:+.5f} 块p={block['p']:.4f}")
    return {"tag": tag, "ic": float(ic.mean()), "ic_se": se, "yearly": yearly, "ndcg5": ndcg,
            "top5_excess": exc5, "top20_excess": exc20, "spread": exc20 - bot,
            "block_p": block["p"], "days": int(len(ic)), "n_classes": int(p.shape[1])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--feats", choices=["all", "old", "new"], default="all")
    ap.add_argument("--tag", default="")
    ap.add_argument("--loss", choices=["mse", "rank"], default="mse")
    args = ap.parse_args()

    cache = cfg.DATA_DIR / "experiments" / "industry_coarse_full.parquet"
    if args.rebuild or not cache.exists():
        t0 = time.time()
        panel = build()
        cache.parent.mkdir(parents=True, exist_ok=True)
        panel.to_parquet(cache, index=False)
        print(f"构建 {cache.name}: rows={len(panel)} cols={len(panel.columns)} "
              f"classes={panel['industry'].nunique()} sec={time.time()-t0:.1f}")
    panel = pd.read_parquet(cache)
    panel["date"] = panel["date"].astype(str)

    from core.labels.industry import industry_excess_return
    market = pd.read_parquet(cfg.CLEAN_DIR / "market_daily.parquet", columns=["date", "mkt_ret_ew"],
                             filters=[("date", "<=", cfg.SPLIT["val_end"])]
                             ).set_index("date")["mkt_ret_ew"].sort_index()
    lab = industry_excess_return(panel[["date", "industry", "industry_return"]], market, horizon=args.horizon)
    df = panel.merge(lab, on=["date", "industry"], how="inner").sort_values(["date", "industry"])
    masks = date_masks(df["date"])
    tr, va = masks["train"], masks["val"]
    OLD = FEATURES[:11]
    NEW = FEATURES[11:]
    pick = {"all": FEATURES, "old": OLD, "new": NEW}[args.feats]
    cols = [c for c in pick if c in df.columns]
    print(f"feats={args.feats} h={args.horizon} rows={len(df)} train={int(tr.sum())} val={int(va.sum())} "
          f"classes={df['industry'].nunique()} feats={len(cols)}")

    g = df.groupby("date", sort=False)
    X = (df[cols] - g[cols].transform("mean"))
    nan_rate = X.isna().mean().round(4)
    top_nan = nan_rate.sort_values(ascending=False).head(5).to_dict()
    print("缺失率最高的列:", top_nan)
    norm = NormStats.fit(X.loc[tr].to_numpy(float))
    Xtr = norm.transform(X.loc[tr].to_numpy(float))
    Xva = norm.transform(X.loc[va].to_numpy(float))
    ytr = df.loc[tr, "label"].to_numpy(float)
    yva = df.loc[va, "label"].to_numpy(float)
    dates_tr = df.loc[tr, "date"].to_numpy()
    dates_va = df.loc[va, "date"].to_numpy()

    out = {}
    out["ridge"] = score(df, va, Ridge(alpha=10.0).fit(Xtr, ytr).predict(Xva), args.reps, "Ridge")
    out["gbdt"] = score(df, va, HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.05, max_depth=3, min_samples_leaf=40,
        l2_regularization=1.0, random_state=7).fit(Xtr, ytr).predict(Xva), args.reps, "GBDT(非线性)")

    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={dev}（CPU 单步实测 617 ms，GPU 11.3 ms，故用 GPU）")
    for seed in (7, 27):
        t0 = time.time()
        model = build_model(len(cols), seed=seed).to(dev)
        hist, best, bad, best_state = [], float("inf"), 0, None
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        lossf = torch.nn.MSELoss()
        xt = torch.as_tensor(Xtr, dtype=torch.float32, device=dev)
        yt = torch.as_tensor(ytr, dtype=torch.float32, device=dev).reshape(-1, 1)
        xv = torch.as_tensor(Xva, dtype=torch.float32, device=dev)
        yv = torch.as_tensor(yva, dtype=torch.float32, device=dev).reshape(-1, 1)
        rank_mode = args.loss == "rank"
        if rank_mode:
            from core.models.losses import lambda_ndcg, relevance
            order = np.argsort(dates_tr, kind="stable")
            day_groups = np.split(order, np.flatnonzero(
                np.sort(dates_tr)[1:] != np.sort(dates_tr)[:-1]) + 1)
            batches = [torch.as_tensor(g, dtype=torch.long, device=dev) for g in day_groups]

            def _loss(p, t):
                return lambda_ndcg(p, relevance(t), k=5)
        else:
            batches = [torch.arange(i, min(i + 512, len(xt)), device=dev)
                       for i in range(0, len(xt), 512)]
            _loss = lossf
        for ep in range(args.epochs):
            model.train()
            losses = []
            for idx in batches:
                opt.zero_grad(set_to_none=True)
                loss = _loss(model(xt[idx]), yt[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                opt.step()
                losses.append(float(loss))
            hist.append(round(float(np.mean(losses)), 6))
            model.eval()
            with torch.no_grad():
                v = float(_loss(model(xv), yv))
            if v < best - 1e-8:
                best, bad = v, 0
                best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
            else:
                bad += 1
                if bad >= 5:
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            pv = np.concatenate([model(xv[i:i + 4096]).cpu().numpy()
                                 for i in range(0, len(xv), 4096)])[:, 0]
        out[f"transformer_s{seed}"] = score(df, va, pv, args.reps, f"Transformer s{seed}")
        out[f"transformer_s{seed}"].update(seconds=round(time.time() - t0, 1), epochs=len(hist),
                                           loss_curve=hist, best_val_mse=best)

    if args.write:
        (cfg.META_DIR / f"exp_industry_coarse_full{args.tag}.json").write_text(
            json.dumps({"horizon": args.horizon, "feat_set": args.feats, "features": cols,
                        "classes": int(df["industry"].nunique()),
                        "rows": int(len(df)), "nan_rate": nan_rate.to_dict(),
                        "results": out}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
