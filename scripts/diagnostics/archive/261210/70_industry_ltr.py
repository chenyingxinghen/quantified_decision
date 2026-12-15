"""行业目标重构 A：横截面分档 + lambdarank（预注册 H1，见 09 文档）。

文献依据：华创证券《基于排序学习的行业轮动模型》（2023）对中信一级行业把未来一周
涨跌幅分 6 档做 LGBMRanker，NDCG@5 选参；Equity Sector Rebalancing via ML（CORE）
对 S&P 板块用滚动分位阈值把超额收益二值化，理由是「保持标签平稳」。

与既有 industry 回归臂的**唯一差别**是标签形态与损失：特征 37 列、切分、成本、h=5、
模型族全部沿用，不调参、不扫 h、不扫档数。

判据（val 单次，四条全过才成立）：
  1 NDCG@5 > 同日随机重排分布的 95 分位
  2 Top5 行业日均超额 > 0 且 5 日分块自助 95% CI 下界 > 0
  3 按预测 5 分组的组均超额 Spearman > 0.7
  4 两 seed 的 Top5 日均超额同号且差 ≤ 0.15pp

产物：`_meta/industry_ltr.json`
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config.models as mcfg
from config import pipeline as cfg
from core.data.panels import load_industry_panel
from core.labels.industry import industry_excess_return

N_BUCKETS = 6
HORIZON = 5
MIN_INDUSTRIES = 40
SEEDS = (7, 27)
TOP_K = 5
COST = cfg.BUY_COST
VAL_START, VAL_END = "2023-01-01", "2024-10-08"
TRAIN_END = "2022-12-31"
NON_FEATURES = ("date", "industry", "industry_return", "n_stocks", "label")


def load_data() -> tuple[pd.DataFrame, list[str]]:
    panel = load_industry_panel(cfg.SPLIT["val_end"])
    mkt = pd.read_parquet(cfg.CLEAN_DIR / "market_daily.parquet",
                          columns=["date", "mkt_ret_ew"],
                          filters=[("date", "<=", cfg.SPLIT["val_end"])])
    mkt = mkt.set_index("date")["mkt_ret_ew"].sort_index()
    labels = industry_excess_return(panel, mkt, horizon=HORIZON)
    feat_cols = [c for c in panel.columns if c not in NON_FEATURES]
    df = panel.merge(labels, on=["date", "industry"], how="inner")
    df = df[df.groupby("date")["industry"].transform("size") >= MIN_INDUSTRIES]
    df = df.sort_values(["date", "industry"]).reset_index(drop=True)
    # 逐日截面去均值：与既有 industry 训练同口径（拟合排序不拟合行业固定效应）
    g = df.groupby("date", sort=False)
    df[feat_cols] = df[feat_cols] - g[feat_cols].transform("mean")
    return df, feat_cols


def bucketize(df: pd.DataFrame) -> pd.DataFrame:
    """逐日横截面 6 档；qcut 并列用 rank(method='first') 打破。"""
    def _one(g: pd.DataFrame) -> pd.Series:
        r = g["label"].rank(method="first")
        # 用 rank 分箱等价于按值分箱但保证等频、不因并列塌缩档位
        b = np.floor((r - 1) * N_BUCKETS / len(g)).astype(int)
        return b.clip(0, N_BUCKETS - 1)
    df = df.copy()
    df["relevance"] = df.groupby("date", group_keys=False).apply(_one, include_groups=False)
    return df


def daily_metrics(val: pd.DataFrame, score: str) -> dict:
    ndcgs, top_ex, ics = [], [], []
    for _, g in val.groupby("date", sort=True):
        s = g[score].to_numpy(float)
        y = g["label"].to_numpy(float)
        rel = g["relevance"].to_numpy(float)
        k = min(TOP_K, len(g))
        order = np.argsort(-s)[:k]
        ideal = np.sort(rel)[::-1][:k]
        dcg = np.sum((2 ** rel[order] - 1) / np.log2(np.arange(2, k + 2)))
        idcg = np.sum((2 ** ideal - 1) / np.log2(np.arange(2, k + 2)))
        ndcgs.append(dcg / idcg if idcg > 0 else np.nan)
        top_ex.append(y[order].mean())
        ics.append(spearmanr(s, y).statistic if len(g) > 3 else np.nan)
    ndcgs = np.asarray(ndcgs, float)
    top_ex = np.asarray(top_ex, float)
    ics = np.asarray(ics, float)
    return {"ndcg5": float(np.nanmean(ndcgs)), "top5_excess": float(np.nanmean(top_ex)),
            "rank_ic": float(np.nanmean(ics)), "n_days": int(len(ndcgs)),
            "_ndcg": ndcgs, "_top": top_ex}


def block_ci(x: np.ndarray, block: int = 5, reps: int = 10000, seed: int = 42) -> dict:
    """5 日分块自助：保持超额收益的短期自相关。"""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    nb = int(np.ceil(n / block))
    starts = np.arange(0, n, block)
    means = np.empty(reps)
    for i in range(reps):
        pick = rng.choice(len(starts), size=nb, replace=True)
        idx = np.concatenate([np.arange(starts[j], min(starts[j] + block, n)) for j in pick])
        means[i] = x[idx].mean()
    return {"mean": float(x.mean()),
            "ci_lo": float(np.quantile(means, 0.025)),
            "ci_hi": float(np.quantile(means, 0.975))}


def random_ndcg_null(val: pd.DataFrame, reps: int = 1000, seed: int = 7) -> float:
    """同日随机打分（打乱预测）的 NDCG@5 分布 95 分位。"""
    rng = np.random.default_rng(seed)
    vals = []
    groups = list(val.groupby("date", sort=True))
    for _ in range(reps):
        per = []
        for _, g in groups:
            rel = g["relevance"].to_numpy(float)
            k = min(TOP_K, len(g))
            order = rng.permutation(len(g))[:k]
            ideal = np.sort(rel)[::-1][:k]
            dcg = np.sum((2 ** rel[order] - 1) / np.log2(np.arange(2, k + 2)))
            idcg = np.sum((2 ** ideal - 1) / np.log2(np.arange(2, k + 2)))
            per.append(dcg / idcg if idcg > 0 else np.nan)
        vals.append(np.nanmean(per))
    return float(np.quantile(vals, 0.95))


def quintile_spearman(val: pd.DataFrame, score: str) -> tuple[float, list[float]]:
    def _one(g: pd.DataFrame) -> pd.DataFrame:
        r = g[score].rank(method="first")
        n = len(g)
        q = np.floor((r - 1) * 5 / n).astype(int).clip(0, 4)
        return pd.DataFrame({"q": q, "label": g["label"].to_numpy()})
    qq = pd.concat([_one(g) for _, g in val.groupby("date", sort=True)])
    means = qq.groupby("q")["label"].mean().reindex(range(5)).to_numpy()
    return float(spearmanr(np.arange(5), means).statistic), [float(x) for x in means]


def main() -> None:
    import lightgbm as lgb
    df, feat_cols = load_data()
    df = bucketize(df)
    tr = df[df["date"] <= TRAIN_END]
    va = df[(df["date"] >= VAL_START) & (df["date"] <= VAL_END)]
    print(f"[data] train {len(tr):,} 行/{tr['date'].nunique()} 天  "
          f"val {len(va):,} 行/{va['date'].nunique()} 天  特征 {len(feat_cols)}")

    # 训练集内标准化（median 填缺），val 沿用
    med = tr[feat_cols].median()
    Xtr = tr[feat_cols].fillna(med).to_numpy(np.float32)
    Xva = va[feat_cols].fillna(med).to_numpy(np.float32)

    reports = {}
    for seed in SEEDS:
        gtr = tr.groupby("date", sort=True).size().to_numpy()
        ranker = lgb.LGBMRanker(
            objective="lambdarank", n_estimators=300, learning_rate=0.05,
            num_leaves=31, min_child_samples=50, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, random_state=seed, n_jobs=8, verbose=-1,
            label_gain=[2 ** i - 1 for i in range(N_BUCKETS)],
        )
        ranker.fit(Xtr, tr["relevance"].to_numpy(int), group=gtr)
        va = va.copy()
        va["score"] = ranker.predict(Xva)
        m = daily_metrics(va, "score")
        reports[seed] = m
        print(f"[seed {seed}] NDCG@5 {m['ndcg5']:.4f}  Top5超额 {m['top5_excess']*100:+.3f}%  "
              f"rankIC {m['rank_ic']:+.4f}")

    best = reports[SEEDS[0]]
    null95 = random_ndcg_null(va)
    ci = block_ci(best["_top"])
    rho, quints = quintile_spearman(va, "score")
    gap = abs(reports[SEEDS[0]]["top5_excess"] - reports[SEEDS[1]]["top5_excess"])

    gates = {
        "G1_ndcg_gt_null95": bool(best["ndcg5"] > null95),
        "G2_top5_ci_lo_gt_0": bool(ci["ci_lo"] > 0),
        "G3_quintile_spearman_gt_0.7": bool(rho > 0.7),
        "G4_seed_agree": bool(np.sign(reports[SEEDS[0]]["top5_excess"])
                              == np.sign(reports[SEEDS[1]]["top5_excess"]) and gap <= 0.0015),
    }
    verdict = "H1成立" if all(gates.values()) else "H1否证"
    out = {
        "spec": "industry LTR 分档标签（预注册 H1，09 文档）",
        "label": f"未来{HORIZON}日行业超额收益逐日横截面{N_BUCKETS}档",
        "split": [f"train<={TRAIN_END}", f"val={VAL_START}..{VAL_END}"],
        "rows": {"train": int(len(tr)), "val": int(len(va))},
        "features_n": len(feat_cols),
        "null_ndcg95": null95,
        "quintile_excess": quints,
        "quintile_spearman": rho,
        "top5_bootstrap": ci,
        "seed_gap": float(gap),
        "seeds": {str(s): {k: v for k, v in r.items() if not k.startswith("_")}
                  for s, r in reports.items()},
        "gates": gates,
        "verdict": verdict,
        "action": ("进组合门控前先做跨年稳定性" if all(gates.values())
                   else "停：记录 H1_REFUTED，不取反、不改判据"),
    }
    for k in ("_ndcg", "_top"):
        best.pop(k, None)
    p = cfg.META_DIR / "industry_ltr.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("\n判据：", gates)
    print("分组均超额：", [f"{x*100:+.3f}%" for x in quints],
          f"Spearman={rho:+.3f}")
    print(f"Top5 分块CI [{ci['ci_lo']*100:+.3f}%, {ci['ci_hi']*100:+.3f}%]  "
          f"随机NDCG95={null95:.4f}")
    print(f"结论：{verdict}")
    print(f"[saved] {p}")


if __name__ == "__main__":
    main()
