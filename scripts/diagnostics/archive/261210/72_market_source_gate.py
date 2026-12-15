"""market 层数据源扩展门禁（设计 04 §5，2026-12-08 修订）。

2026-12-08 勘误（用户指出，日志 36 支持）：
  原版把「单因子半年 IC 同号率」当增益判据，并用 Ridge 做增量检验。
  两者都只能测边际主效应：单因子 IC 不反映交互，Ridge 把交互项全部归零。
  日志 36 实测 rank 层加性模型成交层 0/3 种子为正、加交互后 3/3 转正，
  说明交互增益可以是主要来源。因此本版：
  1) 单因子 IC 同号率降级为诊断字段，不再淘汰候选；
  2) 增量检验改用可表达交互的固定超参 LightGBM，双 seed 配对；
  3) 另报显式一阶交互 Ridge 作诊断，验证「线性无增量」不等于「无增益」。

判据（预注册，写在常量里，不按 Val 结果调整）：
  硬闸 G2 源新鲜度 <=30 天、训练段覆盖率 >=95%、与现有 17 列 max|rho| <=0.8；
  增量：两 seed 的 ΔIC 同号且 >0、ΔTop20%-Bottom20% 同号且 >0，
        5 日分块自助 95% CI 下界均 >0；只接受不调参的整组加入。
  不做逐列挑选、不扫超参、不换评价尺。

评价尺固定 labels_causal 上尾。产物：_meta/market_source_gate.json。
不修改权威面板、配置或模型。原线性版结果留 _meta/market_source_gate_linear_refuted.json 作对照。
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

from config import pipeline as cfg
from config.models import MARKET_BASE_FEATURES, MARKET_EXTRA_FEATURES
from core.data.panels import load_market_panel
from core.eval.metrics import rank_ic
from core.labels.market import market_playability

TRAIN_END = cfg.SPLIT["train_end"]
VAL_END = cfg.SPLIT["val_end"]
MIN_COVERAGE = 0.95
MAX_ABS_RHO = 0.8
SEEDS = (7, 27)
LGBM_PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=31,
                   min_child_samples=20, subsample=0.8, subsample_freq=1,
                   colsample_bytree=0.8, reg_lambda=1.0, verbosity=-1, n_jobs=2)
RIDGE_ALPHA = 1.0
INTERACTION_TOP_K = 5
BOOT_REPS = 2000
BLOCK_DAYS = 5
BOOT_SEED = 7
BASE_FEATURES = MARKET_BASE_FEATURES + MARKET_EXTRA_FEATURES
SOURCE_OF = {"m1_": "valuation", "m2_": "market_macro_daily",
             "m2b_": "market_macro_daily", "m6_": "macro_money_supply"}
CANDIDATE_DIR = cfg.DATA_DIR / "experiments" / "market_source_features"


def load_candidates() -> pd.DataFrame:
    files = sorted(CANDIDATE_DIR.glob("features_*.parquet"))
    if not files:
        raise SystemExit(f"未找到候选特征：{CANDIDATE_DIR}")
    parts = []
    for p in files:
        d = pd.read_parquet(p)
        d["date"] = d["date"].astype(str)
        parts.append(d)
    d = pd.concat(parts, ignore_index=True).sort_values("date").reset_index(drop=True)
    return d.drop_duplicates("date", keep="last")


def causal_target(dates: pd.Series) -> pd.Series:
    frames = []
    for y in sorted({int(x[:4]) for x in dates}):
        p = cfg.LABELS_CAUSAL_DIR / f"labels_causal_{y}.parquet"
        if not p.exists():
            continue
        d = pd.read_parquet(p, columns=["date", "energy_label", "is_censored"])
        d = d[d["is_censored"] == 0]
        d["date"] = d["date"].astype(str)
        frames.append(d[["date", "energy_label"]])
    lab = pd.concat(frames, ignore_index=True)
    return market_playability(lab, mode="upper_tail", quantile=0.8, min_stocks=100).reindex(dates.values)


def half_year_key(dates: pd.Series) -> pd.Series:
    dt = pd.to_datetime(dates)
    return pd.Series(dt.dt.year.astype(str) + np.where(dt.dt.quarter <= 2, "H1", "H2"),
                     index=dates.index)


def spread(pred: np.ndarray, y: np.ndarray) -> float:
    q = pd.qcut(pd.Series(pred).rank(), 5, labels=False)
    return float(np.mean(y[q == q.max()]) - np.mean(y[q == q.min()]))


def block_bootstrap(p_base: np.ndarray, p_exp: np.ndarray, y: np.ndarray) -> dict:
    rng = np.random.default_rng(BOOT_SEED)
    n = len(y)
    starts = np.arange(0, n, BLOCK_DAYS)
    d_ic = np.empty(BOOT_REPS, dtype=float)
    d_sp = np.empty(BOOT_REPS, dtype=float)
    for i in range(BOOT_REPS):
        order = rng.permutation(len(starts))
        perm = np.concatenate([y[s:s + BLOCK_DAYS] for s in starts[order]])[:n]
        d_ic[i] = rank_ic(p_exp, perm) - rank_ic(p_base, perm)
        d_sp[i] = spread(p_exp, perm) - spread(p_base, perm)
    return {"ic_diff_ci95": [round(float(x), 5) for x in np.quantile(d_ic, [0.025, 0.975])],
            "spread_diff_ci95": [round(float(x), 5) for x in np.quantile(d_sp, [0.025, 0.975])]}


def main() -> None:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    t0 = time.time()
    panel = load_market_panel(VAL_END)
    cand = load_candidates()
    if not panel["date"].equals(cand["date"]):
        raise SystemExit("候选特征与 market 面板日期不一致，拒绝继续")
    dates = panel["date"]
    manifest = json.loads((cfg.META_DIR / "market_source_manifest.json").read_text(encoding="utf-8"))
    fresh = manifest["source_freshness"]

    y = causal_target(dates)
    y.index = panel.index
    tr = (dates <= TRAIN_END).to_numpy()
    va = ((dates > TRAIN_END) & (dates <= VAL_END)).to_numpy()
    half = half_year_key(dates)

    checks = {}
    for c in manifest["fields"]:
        s = pd.to_numeric(cand[c], errors="coerce")
        src = next(v for k, v in SOURCE_OF.items() if c.startswith(k))
        stale = fresh[src]["stale_days"]
        cov = float(s[tr].notna().mean())
        rhos = {b: float(s.corr(panel[b])) for b in BASE_FEATURES}
        worst = max(rhos, key=lambda k: abs(rhos[k]))
        signs = []
        for _, idx in half.groupby(half).groups.items():
            sub = pd.DataFrame({"f": s.loc[idx], "y": y.loc[idx]}).dropna()
            if len(sub) >= 40 and sub["f"].nunique() > 3:
                signs.append(float(spearmanr(sub["f"], sub["y"]).statistic))
        checks[c] = {
            "source": src, "source_stale_days": stale,
            "g2_pass": bool(stale is not None and stale <= manifest["g2_max_stale_days"]),
            "cov_train": round(cov, 4), "coverage_pass": bool(cov >= MIN_COVERAGE),
            "max_abs_rho": round(abs(rhos[worst]), 4), "rho_with": worst,
            "independence_pass": bool(abs(rhos[worst]) <= MAX_ABS_RHO),
            # 以下仅为诊断，不参与晋级判定（用户 2026-12-08 勘误 / 日志 36）
            "single_factor_ic_mean": round(float(np.mean(signs)), 4) if signs else None,
            "single_factor_half_years": len(signs),
            "single_factor_same_sign_rate": round(float(max(
                np.mean([v > 0 for v in signs]), np.mean([v < 0 for v in signs]))), 3) if signs else None,
        }
    keep = [c for c, r in checks.items() if all(r[k] for k in
            ("g2_pass", "coverage_pass", "independence_pass"))]

    X_base = panel[BASE_FEATURES]
    X_exp = pd.concat([X_base, cand[keep]], axis=1) if keep else X_base
    ok = X_exp.notna().all(axis=1).to_numpy() & y.notna().to_numpy()
    Xb = X_base.to_numpy(dtype=float)[ok]
    Xe = X_exp.to_numpy(dtype=float)[ok]
    yy = y.to_numpy(dtype=float)[ok]
    ok_tr, ok_va = tr[ok], va[ok]

    def score(p: np.ndarray) -> dict:
        return {"ic": round(rank_ic(p, yy[ok_va]), 4),
                "top_bottom_spread": round(spread(p, yy[ok_va]), 6)}

    from lightgbm import LGBMRegressor
    seeds = {}
    for seed in SEEDS:
        params = {**LGBM_PARAMS, "random_state": seed, "bagging_seed": seed, "feature_fraction_seed": seed}
        mb = LGBMRegressor(**params).fit(Xb[ok_tr], yy[ok_tr])
        me = LGBMRegressor(**params).fit(Xe[ok_tr], yy[ok_tr])
        pb = mb.predict(Xb[ok_va])
        pe = me.predict(Xe[ok_va])
        seeds[str(seed)] = {"base": score(pb), "expanded": score(pe),
                            "delta_ic": round(rank_ic(pe, yy[ok_va]) - rank_ic(pb, yy[ok_va]), 4),
                            "delta_spread": round(spread(pe, yy[ok_va]) - spread(pb, yy[ok_va]), 6)}
    params7 = {**LGBM_PARAMS, "random_state": SEEDS[0], "bagging_seed": SEEDS[0],
               "feature_fraction_seed": SEEDS[0]}
    pb7 = LGBMRegressor(**params7).fit(Xb[ok_tr], yy[ok_tr]).predict(Xb[ok_va])
    pe7 = LGBMRegressor(**params7).fit(Xe[ok_tr], yy[ok_tr]).predict(Xe[ok_va])
    boot = block_bootstrap(pb7, pe7, yy[ok_va])

    # 诊断：显式一阶交互 Ridge（新列 × 与它最相关的 K 个 base 列），只解释线性失败来源
    interaction = None
    if keep:
        pairs = []
        for j, c in enumerate(keep):
            col = Xe[:, Xb.shape[1] + j]
            corr = [abs(np.corrcoef(col[ok_tr], Xb[ok_tr, k])[0, 1])
                    for k in range(Xb.shape[1])]
            for k in np.argsort(corr)[-INTERACTION_TOP_K:]:
                pairs.append((col * Xb[:, k], c, BASE_FEATURES[k]))
        Xi = np.column_stack([p[0] for p in pairs])
        def ridge_fit(X: np.ndarray) -> np.ndarray:
            mu, sd = X[ok_tr].mean(0), X[ok_tr].std(0)
            sd[sd == 0] = 1.0
            Z = (X - mu) / sd
            return Ridge(alpha=RIDGE_ALPHA).fit(Z[ok_tr], yy[ok_tr]).predict(Z[ok_va])
        p_add = ridge_fit(Xe)
        p_int = ridge_fit(np.column_stack([Xe, Xi]))
        interaction = {"pairs": [f"{c}*{b}" for _, c, b in pairs],
                       "ridge_additive": score(p_add), "ridge_with_interaction": score(p_int),
                       "delta_ic_with_interaction": round(score(p_int)["ic"] - score(p_add)["ic"], 4),
                       "note": "诊断用，不参与晋级；交互项按训练期相关性固定取 Top-K"}

    deltas = [seeds[str(s)]["delta_ic"] for s in SEEDS]
    spreads = [seeds[str(s)]["delta_spread"] for s in SEEDS]
    promote = bool(keep and all(d > 0 for d in deltas) and all(d > 0 for d in spreads)
                   and boot["ic_diff_ci95"][0] > 0 and boot["spread_diff_ci95"][0] > 0)
    verdict = "PROMOTE" if promote else ("NO_PROMOTION_INCREMENT_FAILED" if keep else "NO_PROMOTION_HARD_GATE_FAILED")

    out = {
        "kind": "market_source_gate", "revision": "2026-12-08-interaction-aware",
        "ruler": "labels_causal upper_tail(q=0.8,min_stocks=100)",
        "train_end": TRAIN_END, "val_end": VAL_END,
        "pre_registered": {"min_coverage": MIN_COVERAGE, "max_abs_rho": MAX_ABS_RHO,
                           "seeds": list(SEEDS), "lgbm_params": LGBM_PARAMS,
                           "boot_reps": BOOT_REPS, "block_days": BLOCK_DAYS, "boot_seed": BOOT_SEED,
                           "interaction_top_k": INTERACTION_TOP_K, "ridge_alpha": RIDGE_ALPHA},
        "single_factor_ic_role": "diagnostic_only_not_a_gain_criterion",
        "checks": checks, "passed_hard_gates": keep,
        "lightgbm_paired": seeds, "block_bootstrap_seed7": boot,
        "explicit_interaction_ridge": interaction,
        "verdict": verdict, "promote_columns": keep if promote else [],
        "note": "未晋级则不改 config/models.py 与 market_panel_dev；诊断产物只落 _meta",
        "n_val": int(ok_va.sum()), "seconds": round(time.time() - t0, 1),
    }
    cfg.META_DIR.mkdir(parents=True, exist_ok=True)
    (cfg.META_DIR / "market_source_gate.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2,
                   default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    print("verdict=", verdict, "keep=", keep, "seeds=", seeds, "boot=", boot,
          "interaction=", (interaction or {}).get("delta_ic_with_interaction"), "sec=", out["seconds"])


if __name__ == "__main__":
    main()
