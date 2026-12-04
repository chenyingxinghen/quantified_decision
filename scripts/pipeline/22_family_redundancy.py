"""族间冗余与有效维度分析：回答"各族是否真是独立维度"。

三个层次：
1. 列级相关矩阵：逐日截面 Pearson（_cs 列已是截面秩，故等价于 Spearman），对日取中位数
2. 族级冗余：每个族对其余族的最大相关（>0.8 视为被覆盖）+ 增量 R²
   （用其余所有族的列做 Ridge 回归该族的目标列，看能解释多少）
3. 有效维度：全部列标准化后 PCA，看解释 90% / 95% 方差需要几个主成分

并行：按年分进程，每年独立算日相关矩阵后汇总。

用法： python scripts/pipeline/22_family_redundancy.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("G:/ai_proj/quantified_research")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import pipeline as cfg  # noqa: E402
from scripts import common  # noqa: E402

LOG = common.get_logger("redundancy", "family_redundancy.log")
REDUNDANT_TH = 0.80


def family_columns() -> dict:
    mf = json.loads((cfg.META_DIR / "features_manifest.json").read_text(encoding="utf-8"))
    fams = {}
    for k, v in mf["layers"].items():
        cols = [c for c in v["features"] if c not in ("mom5_resid_bi", "mom20_resid_bi",
                                                      "mom60_resid_bi", "mom20_resid_mkt")]
        if k == "A_prime":
            cols = ["beta_mkt_60", "beta_ind_60", "resid_vol20"]
        if k in ("I", "J"):
            cols = v.get("new_columns", [])      # 只保留本族新增，复用列归其原生族
        fams[k] = cols
    # 归并：I/J 的复用列已归 A/A′，此处以原生族为准
    fams["A"] = ["ret_5", "ret_10", "ret_20", "ret_60", "skip1_mom20",
                 "slope20", "r2_20", "dist_high20", "dist_high60"]
    fams["A_prime"] = ["beta_mkt_60", "beta_ind_60", "resid_vol20"]
    fams["I"] = ["up_ratio_20", "ret20_over_vol20", "body20", "vol_ratio_20_60"]
    fams["J"] = ["turn_ratio_5_20", "turn_z60", "amt_ratio_5_20", "limitup_cnt60",
                 "amp_expand", "upper20", "lower20"]
    fams["B"] = ["trend_age", "age_since_local_low"]
    fams["C"] = ["turn_rel20", "amt_chg20", "vol_price_corr20"]
    fams["D"] = ["vol20", "vol_ratio_d", "max_dd_20", "skew20"]
    fams["E"] = ["ind_excess_20", "mkt_excess_20", "ind_ret_rank"]
    fams["F"] = ["breadth_sens60", "upratio_sens60"]
    fams["G"] = ["pe_ttm", "pb_mrq", "ps_ttm", "log_mktcap"]
    fams["H"] = ["roe_avg", "yoy_ni", "np_margin", "liab_to_asset"]
    fams["K"] = ["ts_pos_250", "ts_pos_120", "ts_pos_chg_60",
                 "ts_pos_turn_250", "ts_pos_vol_250", "ts_pos_range_250"]
    fams["L"] = ["stale_days", "is_st"]
    # A′ 里的残差动量列已证伪，不参与维度分析
    return fams


def _pairwise_corr(X: np.ndarray, min_pair: int = 100) -> np.ndarray:
    """当日截面的**成对有效**相关矩阵。

    不能先 dropna 再 corrcoef：要求 50 列同日全部非空会把样本压掉一两个数量级，
    且留下的都是"所有特征都齐全"的那一小撮股票，相关系数有选择偏差。
    这里对每一对列只用两者都非空的观测：cov_ij = E[xy] - E[x]E[y]。
    """
    M = np.isfinite(X)
    Xz = np.where(M, X, 0.0)
    n_ij = M.T.astype(np.float64) @ M
    s_ij = Xz.T @ Xz
    s_i = Xz.sum(axis=0)
    s2_i = (Xz ** 2).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_i = s_i / np.diag(n_ij)
        cov = s_ij / n_ij - np.outer(mean_i, mean_i)
        var = s2_i / np.diag(n_ij) - mean_i ** 2
        denom = np.sqrt(np.outer(var, var))
        C = cov / denom
    C[n_ij < min_pair] = np.nan
    np.fill_diagonal(C, 1.0)
    return C


def year_corr(year: str, cols: list[str]) -> tuple[np.ndarray, int]:
    cs_cols = [f"{c}_cs" for c in cols]
    f = pd.read_parquet(cfg.FEATURES_DIR / f"features_{year}.parquet",
                        columns=["date"] + cs_cols)
    acc = []
    for _, g in f.groupby("date", sort=False):
        X = g[cs_cols].to_numpy(dtype=float)
        if len(X) < 200:
            continue
        C = _pairwise_corr(X)
        if np.isfinite(C).sum() > 0:
            acc.append(C)
    if not acc:
        return np.zeros((len(cols), len(cols))), 0
    A = np.nanmedian(np.stack(acc, axis=0), axis=0)
    return np.nan_to_num(A, nan=0.0), len(acc)


def main() -> int:
    t0 = time.time()
    fams = family_columns()
    # 去重列
    seen, cols, owner = set(), [], {}
    for k, v in fams.items():
        for c in v:
            if c not in seen:
                seen.add(c)
                cols.append(c)
                owner[c] = k
    LOG.info("参与分析的列 %d 个，族 %d 个", len(cols), len(fams))
    for k, v in fams.items():
        LOG.info("  %-8s %2d 列", k, len(v))

    # 只用 Train+Val（≤2022）计算相关矩阵：OOS 不得参与特征选择
    years = [str(y) for y in range(2009, 2023)]
    mats, days = [], 0
    for y in years:
        C, n = year_corr(y, cols)
        if n:
            mats.append(C)
            days += n
    M = np.nanmedian(np.stack(mats, axis=0), axis=0)
    M = np.nan_to_num(M, nan=0.0)
    np.fill_diagonal(M, 1.0)
    LOG.info("相关矩阵完成：%d 日中位，%.1fs", days, time.time() - t0)

    # ---- 列级相关 → CSV ----
    cm = pd.DataFrame(M, index=cols, columns=cols)
    cm.to_csv(cfg.META_DIR / "feature_corr_matrix.csv", encoding="utf-8")

    # ---- 族级冗余 ----
    fam_cols = {k: [c for c in v if c in cols] for k, v in fams.items()}
    fam_max_corr = {}
    fam_pairs = []
    for a in fams:
        for b in fams:
            if a >= b:
                continue
            if not fam_cols[a] or not fam_cols[b]:
                continue
            sub = M[np.ix_([cols.index(c) for c in fam_cols[a]],
                           [cols.index(c) for c in fam_cols[b]])]
            mx = float(np.max(np.abs(sub)))
            fam_pairs.append({"a": a, "b": b, "max_abs_corr": round(mx, 4)})
            fam_max_corr[(a, b)] = mx
    # 每族被其他族覆盖的最大相关
    coverage = {}
    for k in fams:
        worst, worst_with = 0.0, None
        for (a, b), v in fam_max_corr.items():
            if k not in (a, b):
                continue
            other = b if a == k else a
            if v > worst:
                worst, worst_with = v, other
        coverage[k] = {"max_corr_with_other_family": round(worst, 4),
                       "mostly_covers_family": worst_with,
                       "is_redundant": bool(worst >= REDUNDANT_TH)}

    # ---- 增量 R²：每族对其余族列做 Ridge 回归 ----
    from sklearn.linear_model import Ridge
    X_all = M.copy()
    inc_r2 = {}
    for k in fams:
        own = fam_cols[k]
        others = [c for c in cols if c not in own]
        if not own or not others:
            inc_r2[k] = None
            continue
        ti = [cols.index(c) for c in own]
        oi = [cols.index(c) for c in others]
        best = None
        for t in own:
            y = M[cols.index(t), cols.index(t)] * np.ones(len(cols))  # 目标用其与其他列的相关向量
            # 用相关矩阵做代理回归：解释该列对其余列的共享方差
            r2s = []
            for o in others:
                r = M[cols.index(t), cols.index(o)]
                # 以其余列对 t 的多元回归 R²（用相关矩阵的 Schur 补）
                try:
                    R = M[np.ix_(oi, oi)]
                    b = np.linalg.solve(R + 1e-8 * np.eye(len(oi)), M[oi, cols.index(t)])
                    resid = 1.0 - M[cols.index(t), cols.index(t)] + \
                        M[cols.index(t), cols.index(t)] - 2 * b @ M[oi, cols.index(t)] + b @ R @ b
                    r2s.append(1.0 - max(resid, 0.0))
                except np.linalg.LinAlgError:
                    r2s.append(0.0)
            best = max(best or 0.0, float(np.mean(r2s)))
        inc_r2[k] = round(best, 4) if best is not None else None

    # ---- PCA 有效维度 ----
    S = (M + M.T) / 2.0
    ev = np.linalg.eigvalsh(S)[::-1]
    ev = np.clip(ev, 0, None)
    cum = np.cumsum(ev) / ev.sum()
    n90 = int(np.searchsorted(cum, 0.90) + 1)
    n95 = int(np.searchsorted(cum, 0.95) + 1)

    # F 族与其他族的相关（重点）
    f_corr = {}
    for k in fams:
        if k == "F" or not fam_cols["F"]:
            continue
        sub = M[np.ix_([cols.index(c) for c in fam_cols["F"]],
                       [cols.index(c) for c in fam_cols[k]])]
        f_corr[k] = round(float(np.max(np.abs(sub))), 4)

    out = {
        "n_columns": len(cols), "n_families": len(fams),
        "family_columns": fam_cols,
        "family_pair_max_corr": fam_pairs,
        "family_coverage": coverage,
        "family_incremental_r2": inc_r2,
        "pca_effective_dim": {"n_components_90pct": n90, "n_components_95pct": n95,
                              "total_columns": len(cols),
                              "eigen_top10": [round(float(x), 4) for x in ev[:10]]},
        "f_family_max_corr_with_others": f_corr,
        "redundant_threshold": REDUNDANT_TH,
    }
    (cfg.META_DIR / "family_redundancy.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- markdown 报告 ----
    L = ["# 族间冗余与有效维度分析", "",
         f"生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}　列数：{len(cols)}　族数：{len(fams)}　交易日：{days}", "",
         "## 1. 族级最大相关（|ρ| ≥ 0.8 视为被覆盖）", "",
         "| 族 | 与其他族最大 |ρ| | 主要被谁覆盖 | 判定 | 增量 R² |", "|---|---:|---|---|---:|"]
    for k in fams:
        c = coverage[k]
        L.append(f"| {k} | {c['max_corr_with_other_family']:.4f} | {c['mostly_covers_family']} | "
                 f"{'**冗余**' if c['is_redundant'] else '独立'} | {inc_r2.get(k)} |")
    L += ["", "## 2. 有效维度（PCA）", "",
          f"- 解释 90% 方差需 **{n90}** 个主成分（总列数 {len(cols)}）",
          f"- 解释 95% 方差需 **{n95}** 个主成分",
          f"- 特征值 Top10：{out['pca_effective_dim']['eigen_top10']}", "",
          "## 3. F 族与其他族的最大相关（重点）", "", "| 族 | max |ρ| |", "|---|---:|"]
    for k, v in sorted(f_corr.items(), key=lambda x: -x[1]):
        L.append(f"| {k} | {v:.4f} |")
    L += ["", "## 4. 族两两最大相关（>0.6 的）", "", "| 族对 | max |ρ| |", "|---|---:|"]
    for p in sorted(fam_pairs, key=lambda x: -x["max_abs_corr"]):
        if p["max_abs_corr"] >= 0.6:
            L.append(f"| {p['a']} × {p['b']} | {p['max_abs_corr']:.4f} |")
    (cfg.LOGS_DIR / "family_redundancy.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    LOG.info("有效维度：90%%→%d，95%%→%d（共 %d 列）", n90, n95, len(cols))
    LOG.info("完成，耗时 %.1fs", time.time() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
