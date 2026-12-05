"""55：跨种子稳定性探针 —— 检验「Transformer 更稳 = 滤噪更强」的推测。

方法：同一数据、同预算，训练 MLP 与 Transformer 各 3 个种子，保存评估分数，度量：
1. 跨种子预测一致性：逐日 Spearman(score_s1, score_s2) 的均值，三种子两两平均；
2. 跨种子头部一致性：逐日 Top5 集合的 Jaccard，三种子两两平均；
3. 种子间水平离散度：NDCG@5、成交层期望的极差与 CV；
4. 跨架构（同种子 MLP vs Transformer）预测一致性作为参照。

判读：
- 若 Transformer 跨种子一致性显著更高，且水平不劣 → 「滤噪」假设成立；
- 若一致性高但水平低 → 只是稳定地弱（欠拟合/过度平滑），不构成研究优势。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from itertools import combinations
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

LOG = common.get_logger("seed_stability", "seed_stability.log")
TRAIN_YEARS = list(range(2009, 2023))
EVAL_YEARS = [2023, 2024]
K = 5


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _daily_corr(a: np.ndarray, b: np.ndarray, dates: np.ndarray) -> float:
    vals = []
    for dt in np.unique(dates):
        m = dates == dt
        if m.sum() < 20:
            continue
        x, y = a[m], b[m]
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 20 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
            continue
        vals.append(float(spearmanr(x[ok], y[ok]).statistic))
    return float(np.mean(vals)) if vals else np.nan


def _daily_topk_jaccard(a: np.ndarray, b: np.ndarray, dates: np.ndarray,
                        k: int = K) -> float:
    vals = []
    dt_u = np.unique(dates)
    order_a = np.lexsort((-a, dates))
    order_b = np.lexsort((-b, dates))
    da, db = dates[order_a], dates[order_b]
    ia, ib = 0, 0
    for dt in dt_u:
        sa = set(order_a[ia:ia + k].tolist())
        sb = set(order_b[ib:ib + k].tolist())
        ia += int((da == dt).sum())
        ib += int((db == dt).sum())
        if sa or sb:
            vals.append(len(sa & sb) / max(len(sa | sb), 1))
    return float(np.mean(vals)) if vals else np.nan


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="*", type=int, default=[7, 17, 27])
    ap.add_argument("--archs", nargs="*", default=["mlp", "transformer"])
    args = ap.parse_args()

    m33 = _load("a33", "scripts/pipeline/33_stage1_v2.py")
    m52 = _load("a52", "scripts/pipeline/52_arch_compare.py")
    gc = m33.group_columns()
    cols = sum((gc[g] for g in ab.GROUPS), [])

    out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "config": {"seeds": args.seeds, "archs": args.archs, "k": K},
           "scores": {}, "stability": {}, "level": {}}
    t0 = time.time()
    scores: dict[str, dict[int, tuple]] = {a: {} for a in args.archs}
    dates_ref = None

    for seed in args.seeds:
        LOG.info("seed=%d 加载面板…", seed)
        tr = m33.load_panel(TRAIN_YEARS, cols, sample=True, seed=seed,
                            split_end=ab.SPLIT["train_end"], pool="all")
        va = m33.load_panel(EVAL_YEARS, cols, sample=False, seed=seed,
                            split_end=ab.SPLIT["val_end"], pool="all")
        dates = np.array(va["date"].astype(str))
        dates_ref = dates
        for arch in args.archs:
            LOG.info("seed=%d arch=%s 训练…", seed, arch)
            score = m52._train_arch(tr, va, cols, arch, seed)
            nd = m33.evaluate(pd.Series(score.astype("float32")),
                              va[ab.EVAL_TARGET], va["date"])
            ric = nd.get("rank_ic")
            ic = (float(ric.get("mean") or 0) if isinstance(ric, dict)
                  else float(ric or 0))
            scores[arch][seed] = (score, va)
            out["level"].setdefault(arch, {})[str(seed)] = {
                "ndcg@5": nd["ndcg@5"]["mean"], "rank_ic": ic}
            LOG.info("seed=%d arch=%s NDCG=%.4f IC=%.4f", seed, arch,
                     nd["ndcg@5"]["mean"], ic)

    for arch in args.archs:
        pairs = list(combinations(args.seeds, 2))
        corrs, jacs = [], []
        for s1, s2 in pairs:
            a = scores[arch][s1][0]
            b = scores[arch][s2][0]
            corrs.append(_daily_corr(a, b, dates_ref))
            jacs.append(_daily_topk_jaccard(a, b, dates_ref))
        nds = [out["level"][arch][str(s)]["ndcg@5"] for s in args.seeds]
        ics = [out["level"][arch][str(s)]["rank_ic"] for s in args.seeds]
        out["stability"][arch] = {
            "pairs": [f"{a}-{b}" for a, b in pairs],
            "score_corr": [round(float(x), 4) for x in corrs],
            "score_corr_mean": round(float(np.nanmean(corrs)), 4),
            "top5_jaccard": [round(float(x), 4) for x in jacs],
            "top5_jaccard_mean": round(float(np.nanmean(jacs)), 4),
            "ndcg_range": round(float(max(nds) - min(nds)), 4),
            "ic_range": round(float(max(ics) - min(ics)), 4),
        }
        LOG.info("%s 跨种子 score_corr=%.4f top5_jaccard=%.4f",
                 arch, out["stability"][arch]["score_corr_mean"],
                 out["stability"][arch]["top5_jaccard_mean"])

    # 跨架构同种子一致性（参照）
    if len(args.archs) >= 2:
        a1, a2 = args.archs[0], args.archs[1]
        cross = []
        for s in args.seeds:
            cross.append(_daily_corr(scores[a1][s][0], scores[a2][s][0], dates_ref))
        out["stability"]["cross_arch"] = {
            "pairs": [f"{a1}-{a2}@seed{s}" for s in args.seeds],
            "score_corr": [round(float(x), 4) for x in cross],
            "score_corr_mean": round(float(np.nanmean(cross)), 4)}

    out["seconds"] = round(time.time() - t0, 1)
    p = cfg.META_DIR / "seed_stability.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    LOG.info("产物：%s（%.1fs）", p, out["seconds"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
