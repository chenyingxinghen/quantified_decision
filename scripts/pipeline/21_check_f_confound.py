"""F 族（市场敏感度）混杂检验：breadth_sens60 / upratio_sens60 是不是市值或流动性的代理？

动机：F 族是九族中唯一 QUALIFIED（IC +0.053/+0.055、分桶单调 +1.0、净多空为正）。
但"个股对市场宽度的敏感度"可能与规模、流动性、波动高度相关——若控制这些后信号消失，
则它是伪发现（风格的影子），不能入池。

检验（全部每日截面、无全样本统计）：
1. 相关：breadth_sens60 与 log_mktcap / turn_rel20 / vol20 的截面相关（时序中位数）
2. 中性化 IC：
   a) 原始 IC（复现证据卡）
   b) 对 log_mktcap 截面回归取残差后的 IC
   c) 对 log_mktcap + turn_rel20 + vol20 取残差后的 IC
3. 多元回归：fwd5 ~ breadth_sens60 + log_mktcap + turn_rel20 + vol20，
   看 breadth_sens60 系数的 t 值（Newey-West 略去，用逐日 t 的均值/标准差近似）
4. 分市值层 IC：大/中/小三组内 breadth_sens60 的 IC
5. 稳定性：breadth_sens60 截面 rank 的 1 日自相关（换手代理）

用法： python scripts/pipeline/21_check_f_confound.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("G:/ai_proj/quantified_research")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import pipeline as cfg  # noqa: E402
from scripts import common  # noqa: E402

LOG = common.get_logger("f_confound", "check_f_confound.log")
FEATS = ["breadth_sens60", "upratio_sens60"]
CTRL = ["log_mktcap", "turn_rel20", "vol20"]


def load_year(y: str) -> pd.DataFrame:
    f = pd.read_parquet(cfg.FEATURES_DIR / f"features_{y}.parquet",
                        columns=["code", "date"] + FEATS + CTRL)
    c = pd.read_parquet(cfg.CLEAN_DIR / f"daily_{y}.parquet",
                        columns=["code", "date", "pctChg", "is_tradable"])
    d = f.merge(c, on=["code", "date"], how="left", validate="one_to_one")
    d = d[d["is_tradable"] == 1].sort_values(["code", "date"], kind="stable")
    g = d.groupby("code", sort=False)["pctChg"]
    prod = pd.Series(1.0, index=d.index)
    for k in range(1, 6):
        prod = prod * (1.0 + g.shift(-k) / 100.0)
    d["fwd5"] = prod - 1.0
    return d


def cross_ic(x: np.ndarray, y: np.ndarray) -> float:
    """单日截面 Spearman = 对秩做 Pearson。"""
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 50:
        return np.nan
    rx = pd.Series(x[m]).rank().to_numpy()
    ry = pd.Series(y[m]).rank().to_numpy()
    sx, sy = rx.std(), ry.std()
    if sx == 0 or sy == 0:
        return np.nan
    return float(((rx - rx.mean()) * (ry - ry.mean())).mean() / (sx * sy))


def demean_rank(v: np.ndarray) -> np.ndarray:
    return pd.Series(v).rank(pct=True).to_numpy()


def main() -> int:
    years = [str(y) for y in range(2009, 2027)]
    rows = []
    for y in years:
        rows.append(load_year(y))
    d = pd.concat(rows, ignore_index=True)
    LOG.info("面板 %d 行 / %d 日", len(d), d["date"].nunique())

    # 统一到截面分位（稳健、免量纲）
    for c in FEATS + CTRL:
        d[c + "_r"] = d.groupby("date", sort=False)[c].transform(
            lambda s: s.rank(pct=True))

    out: dict = {"n_rows": int(len(d)), "by_feature": {}}

    for feat in FEATS:
        fr = feat + "_r"
        ic_raw, ic_mc, ic_full = [], [], []
        beta_t, corr_mc, corr_turn, corr_vol = [], [], [], []
        ic_by_size = {"large": [], "mid": [], "small": []}
        rho1 = []

        for _, g in d.groupby("date", sort=False):
            x = g[fr].to_numpy(dtype=float)
            y = g["fwd5"].to_numpy(dtype=float)
            mc = g["log_mktcap_r"].to_numpy(dtype=float)
            tn = g["turn_rel20_r"].to_numpy(dtype=float)
            vv = g["vol20_r"].to_numpy(dtype=float)
            m = np.isfinite(x) & np.isfinite(y) & np.isfinite(mc)
            if m.sum() < 100:
                continue
            x, y, mc = x[m], y[m], mc[m]
            tn, vv = tn[m], vv[m]

            ic_raw.append(cross_ic(x, y))
            corr_mc.append(cross_ic(x, mc))
            corr_turn.append(cross_ic(x, tn))
            corr_vol.append(cross_ic(x, vv))

            # 中性化：对 [1, mc] 与 [1, mc, tn, vv] 做 OLS 取残差
            def resid(target: np.ndarray, ctrls: list[np.ndarray]) -> np.ndarray:
                X = np.column_stack([np.ones(len(target))] + ctrls)
                ok = np.isfinite(target) & np.all(np.isfinite(X), axis=1)
                r = np.full(len(target), np.nan)
                if ok.sum() < 50:
                    return r
                b, *_ = np.linalg.lstsq(X[ok], target[ok], rcond=None)
                r[ok] = target[ok] - X[ok] @ b
                return r

            x_mc = resid(x, [mc])
            x_full = resid(x, [mc, tn, vv])
            ic_mc.append(cross_ic(x_mc, y))
            ic_full.append(cross_ic(x_full, y))

            # 多元回归系数 t（单日）
            X = np.column_stack([np.ones(len(y)), x, mc, tn, vv])
            ok = np.all(np.isfinite(X), axis=1) & np.isfinite(y)
            if ok.sum() > 100:
                b, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
                res = y[ok] - X[ok] @ b
                dof = ok.sum() - X.shape[1]
                s2 = (res @ res) / dof
                try:
                    cov = s2 * np.linalg.inv(X[ok].T @ X[ok])
                    se = float(np.sqrt(cov[1, 1]))
                    beta_t.append(float(b[1] / se) if se > 0 else np.nan)
                except np.linalg.LinAlgError:
                    pass

            # 分市值层
            for name, lo, hi in [("large", 0.667, 1.01), ("mid", 0.333, 0.667),
                                 ("small", -0.01, 0.333)]:
                sel = (mc >= lo) & (mc < hi)
                if sel.sum() >= 50:
                    ic_by_size[name].append(cross_ic(x[sel], y[sel]))

        # rank 自相关（换手代理）：整体 panel 上按 code 的 lag1
        s = d[[feat, feat + "_r", "code", "date"]].dropna().sort_values(["code", "date"])
        lag = s.groupby("code", sort=False)[feat + "_r"].shift(1)
        rho1.append(float(s[feat + "_r"].corr(lag)))

        def stat(v):
            v = np.asarray([z for z in v if np.isfinite(z)], dtype=float)
            if len(v) < 20:
                return None
            return {"mean": round(float(v.mean()), 5),
                    "t": round(float(v.mean() / v.std(ddof=1) * np.sqrt(len(v))), 2),
                    "pos_ratio": round(float((v > 0).mean()), 3), "n_days": int(len(v))}

        out["by_feature"][feat] = {
            "ic_raw": stat(ic_raw),
            "ic_after_mktcap_neutral": stat(ic_mc),
            "ic_after_full_neutral": stat(ic_full),
            "multivar_beta_t": stat(beta_t),
            "corr_with_mktcap": stat(corr_mc),
            "corr_with_turn": stat(corr_turn),
            "corr_with_vol": stat(corr_vol),
            "ic_by_size": {k: stat(v) for k, v in ic_by_size.items()},
            "rank_autocorr_1d": round(rho1[0], 4) if rho1 else None,
        }
        LOG.info("%s: raw IC=%.5f(t=%.1f) | 控市值后=%.5f | 控市值+换手+波动后=%.5f | 多元t=%.1f",
                 feat,
                 (out["by_feature"][feat]["ic_raw"] or {}).get("mean", np.nan),
                 (out["by_feature"][feat]["ic_raw"] or {}).get("t", np.nan),
                 (out["by_feature"][feat]["ic_after_mktcap_neutral"] or {}).get("mean", np.nan),
                 (out["by_feature"][feat]["ic_after_full_neutral"] or {}).get("mean", np.nan),
                 (out["by_feature"][feat]["multivar_beta_t"] or {}).get("mean", np.nan))

    # 结论判定
    # 注意：multivar_beta_t 是**单日截面**回归系数的 t，rank 特征间共线会把它压低，
    # 不能与 Harvey-Liu-Zhu 的 |t|>3 直接比较。真正可比的判据是
    # 「中性化残差的截面 IC 的**时序** t」（跨 ~4200 日的均值显著性）。
    verdict = {}
    for feat in FEATS:
        r = out["by_feature"][feat]
        raw_s = r["ic_raw"] or {}
        full_s = r["ic_after_full_neutral"] or {}
        raw, full = raw_s.get("mean"), full_s.get("mean")
        full_t = full_s.get("t", 0.0) or 0.0
        if raw is None or full is None:
            verdict[feat] = "INSUFFICIENT_DATA"
            continue
        keep = full / raw if raw else np.nan
        if full > 0 and keep >= 0.6 and full_t > 10:
            verdict[feat] = "ROBUST_TO_CONTROLS"
        elif full > 0 and keep >= 0.3 and full_t > 5:
            verdict[feat] = "PARTIALLY_ROBUST"
        elif full > 0:
            verdict[feat] = "WEAK_AFTER_CONTROLS"
        else:
            verdict[feat] = "LIKELY_STYLE_PROXY"
        verdict[feat] += (f"（保留 {keep:.0%} 原始 IC；残差 IC 时序 t={full_t:.1f}；"
                          f"单日多元 t={r['multivar_beta_t']['mean']:.2f} 仅供参考）")
    out["verdict"] = verdict
    out["criteria"] = ("ROBUST: 中性后 IC>0 且保留≥60% 且**残差 IC 时序 t>10**；"
                       "PARTIAL: 保留 30~60% 且 t>5；PROXY: 转负或保留<30%。"
                       "单日多元回归 t 因 rank 特征共线而偏低，不作主判据。")

    cfg.META_DIR.mkdir(parents=True, exist_ok=True)
    (cfg.META_DIR / "f_confound_check.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    LOG.info("判定: %s", verdict)
    return 0


if __name__ == "__main__":
    sys.exit(main())
