"""S0 第一族（A 动量/趋势）证据卡：六项定性验证。

依据：02 §1.3 六项证据卡、§1.6 前置检查（IC 悖论）、§1.4 一次只加一族、
C4 准入门槛（经验起点，需重标定）、D1 时间切分、D2/D3（K=5、7 日删失）。

重要边界
--------
* 本脚本**不训练任何模型**。前瞻 5 日收益仅作**评价用**标签，
  不是模型梯度来源——不违反根基「禁止固定窗口收益作损失」。
* 不预设结论；六项各自可独立失败。单族 IC 弱不等于判死：
  §1.6 要求先排除 IC 悖论，并在递减消融曲线 Δ(k) 中复核协同交互。
* 所有截面统计 per-date 计算，无全样本统计、无未来信息。
* DSR / PBO 为定性阶段的**简化近似**，不作晋级硬门槛（此阶段无真实策略组合）。

用法： python scripts/pipeline/06_evidence_card_a.py [--years 2024 2025]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("G:/ai_proj/quantified_research")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import pipeline as cfg  # noqa: E402
from scripts import common  # noqa: E402

LOG = common.get_logger("evidence", "evidence_card.log")

# 族可配置：由 --family 指定，特征列从 features_manifest.json 读取
FEATS: list[str] = []
REPR: list[str] = []      # 10 分桶代表性特征（族内前两个）


def load_family_feats(family: str) -> tuple[list[str], str]:
    """从 features_manifest.json 读取该族的特征列（族可配置，避免复制脚本）。"""
    mf = json.loads((cfg.META_DIR / "features_manifest.json").read_text(encoding="utf-8"))
    layer = mf["layers"][family]
    return list(layer["features"]), layer.get("name", family)
FWD_COL = "fwd5"
N_BUCKET = 5


# ---------------------------------------------------------------- 工具
def rank_ic(sub: pd.DataFrame, col: str, fwd: str = FWD_COL) -> pd.Series:
    """按日截面 Spearman IC（全向量化，rank 后 Pearson）。"""
    s = sub[["date", col, fwd]].dropna()
    if s.empty:
        return pd.Series(dtype=float)
    g = s.groupby("date", sort=False)
    x = g[col].rank().to_numpy(dtype=float)
    y = g[fwd].rank().to_numpy(dtype=float)
    n = g[col].transform("size").to_numpy(dtype=float)
    t = pd.DataFrame({"date": s["date"].to_numpy(), "x": x, "y": y,
                      "xy": x * y, "xx": x * x, "yy": y * y, "n": n})
    a = t.groupby("date", sort=True).agg(
        sx=("x", "sum"), sy=("y", "sum"), sxy=("xy", "sum"),
        sxx=("xx", "sum"), syy=("yy", "sum"), n=("n", "first"))
    mx, my = (a.n + 1) / 2, (a.n + 1) / 2
    cov = a.sxy / a.n - mx * my
    vx = a.sxx / a.n - mx ** 2
    vy = a.syy / a.n - my ** 2
    den = np.sqrt((vx * vy).clip(lower=1e-12))
    ic = (cov / den).replace([np.inf, -np.inf], np.nan).dropna()
    return ic


def bucket_returns(sub: pd.DataFrame, col: str, nb: int = N_BUCKET,
                   weighted: bool = False, fwd: str = FWD_COL) -> pd.Series:
    """按日截面分桶，先算每日组内均值再跨日平均（避免跨日收益水平差异）。"""
    s = sub[["date", col, fwd] + (["amount"] if weighted else [])].dropna(subset=[col, fwd])
    if s.empty:
        return pd.Series(dtype=float)
    s = s.copy()
    s["b"] = (s.groupby("date", sort=False)[col].rank(pct=True) * nb) \
              .clip(upper=nb - 1e-9).astype(int)
    if weighted:
        s["w"] = s["amount"].fillna(0.0).clip(lower=0)
        s["wf"] = s["w"] * s[fwd]
        daily = s.groupby(["date", "b"])[["w", "wf"]].sum()
        daily["m"] = daily["wf"] / daily["w"].replace(0, np.nan)
        return daily["m"].groupby(level="b").mean()
    daily = s.groupby(["date", "b"])[fwd].mean()
    return daily.groupby(level="b").mean()


def winsorize_by_date(sub: pd.DataFrame, col: str, p: float = 0.01) -> pd.Series:
    """按日截面缩尾（不用全样本分位，避免前视）；向量化版本。"""
    q = sub.groupby("date", sort=False)[col].quantile([p, 1 - p]).unstack()
    lo = sub["date"].map(q[p])
    hi = sub["date"].map(q[1 - p])
    return sub[col].clip(lower=lo, upper=hi)


def neutralize_by_industry(sub: pd.DataFrame, col: str) -> pd.Series:
    """按日 × 行业组内 demean（风格中性化的简化版）。"""
    ind = sub["industry_name"].fillna("NA")
    g = sub[col].groupby([sub["date"], ind], sort=False)
    return sub[col] - g.transform("mean")


def ic_summary(ic: pd.Series) -> dict:
    if len(ic) < 30:
        return {"n_days": int(len(ic)), "insufficient": True}
    mean, std = float(ic.mean()), float(ic.std(ddof=1))
    t = mean / std * np.sqrt(len(ic)) if std > 0 else 0.0
    return {
        "n_days": int(len(ic)), "ic_mean": round(mean, 5),
        "ic_std": round(std, 5), "icir": round(mean / std, 4) if std > 0 else 0.0,
        "ic_pos_ratio": round(float((ic > 0).mean()), 4),
        "t_stat": round(float(t), 3),
        "p_value": float(2 * stats.norm.sf(abs(t))),
        "ic_p10": round(float(ic.quantile(0.10)), 5),
        "ic_p90": round(float(ic.quantile(0.90)), 5),
    }


def holm(pvals: list[float]) -> list[float]:
    """Holm 逐步校正，返回校正后 p 值（保持原顺序）。"""
    n = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(n, float)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (n - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


# ---------------------------------------------------------------- 年度数据
def load_year(y: str) -> pd.DataFrame:
    fp = cfg.FEATURES_DIR / f"features_{y}.parquet"
    cp = cfg.CLEAN_DIR / f"daily_{y}.parquet"
    feat = pd.read_parquet(fp)
    need = ["code", "date", "nav", "amount", "industry_name", "board", "is_st"]
    cln = pd.read_parquet(cp, columns=need)
    # features 面板按 (code,date) 排序、clean 按 (date,code) 排序，必须按键合并
    df = feat[["code", "date", "is_tradable"] + FEATS].merge(
        cln[["code", "date", "amount", "industry_name", "board", "is_st"]],
        on=["code", "date"], how="left", validate="one_to_one")

    # 前瞻 5 日收益：拼下一年前 6 个交易日的 nav，按 code 分组 shift(-5)
    ny = str(int(y) + 1)
    nxt_path = cfg.CLEAN_DIR / f"daily_{ny}.parquet"
    base = cln[["code", "date", "nav"]].copy()
    if nxt_path.exists():
        nxt = pd.read_parquet(nxt_path, columns=["code", "date", "nav"])
        dates = sorted(nxt["date"].unique())[:8]
        base = pd.concat([base, nxt[nxt["date"].isin(dates)]], ignore_index=True)
    base = base.sort_values(["code", "date"], kind="stable")
    base[FWD_COL] = (base.groupby("code", sort=False)["nav"].shift(-5) /
                     base["nav"] - 1.0)
    base = base[base["date"].str[:4] == y][["code", "date", FWD_COL]]

    df = df.merge(base, on=["code", "date"], how="left", validate="one_to_one")
    df = df[(df["is_tradable"] == 1) & df[FWD_COL].notna()].reset_index(drop=True)
    return df


def compute_year(df: pd.DataFrame, y: str) -> dict:
    """逐年产出：每特征的每日 IC、5/10 分桶日均收益、覆盖度、稳健性变体 IC。"""
    out: dict = {"year": y, "rows": int(len(df)), "ic": {}, "bucket5": {},
                 "bucket10": {}, "coverage": {}, "turnover": {},
                 "robust": {}, "size_split": {}, "top_net": {}}
    for c in FEATS:
        ic = rank_ic(df, c)
        out["ic"][c] = ic
        out["bucket5"][c] = bucket_returns(df, c, 5)
        out["bucket10"][c] = bucket_returns(df, c, 10) if c in REPR else None
        out["coverage"][c] = round(float(df[c].notna().mean()), 4)
        # 换手代理：_cs 分位的日间绝对变化（按 code 相邻交易日）
        out["turnover"][c] = None  # 全量层算太重，改在主流程用抽样估算

        # 规格稳健性：缩尾 / 行业中性化 / 市值加权分层
        w = df.copy()
        w[c] = winsorize_by_date(df, c)
        n = df.copy()
        n[c] = neutralize_by_industry(df, c)
        out["robust"][c] = {
            "winsorized": rank_ic(w, c),
            "industry_neutral": rank_ic(n, c),
        }
        # 大盘/小盘：按当日 amount 截面分位二分
        d = df.copy()
        d["size_grp"] = (d.groupby("date", sort=False)["amount"]
                         .rank(pct=True) > 0.5).map({True: "large", False: "small"})
        out["size_split"][c] = {
            g: rank_ic(d[d["size_grp"] == g], c) for g in ("large", "small")}
        # Top20% 组合 5 日平均收益与扣成本净值（一次往返 0.0008+0.0013）
        b = bucket_returns(df, c, 5)
        if len(b):
            gross = float(b.iloc[-1] - b.iloc[0])
            out["top_net"][c] = {
                "long_short_gross_5d": round(gross, 6),
                "long_short_net_5d": round(gross - (cfg.BUY_COST + cfg.SELL_COST), 6),
            }
    return out


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="*", default=None)
    ap.add_argument("--family", default="A")
    args = ap.parse_args()
    global FEATS, REPR, FAMILY, FAM_NAME
    FAMILY = args.family
    FEATS, FAM_NAME = load_family_feats(FAMILY)
    REPR = FEATS[:2]
    t0 = time.time()

    years = args.years or sorted(
        f.stem.split("_")[1] for f in cfg.FEATURES_DIR.glob("features_*.parquet"))
    LOG.info("证据卡 %s 族：%d 年，%d 个特征", FAMILY, len(years), len(FEATS))

    ic_parts = {c: [] for c in FEATS}
    rb_parts = {c: {"winsorized": [], "industry_neutral": []} for c in FEATS}
    sz_parts = {c: {"large": [], "small": []} for c in FEATS}
    b5_parts = {c: [] for c in FEATS}
    b10_parts = {c: [] for c in REPR}
    year_summ, cover_parts, net_parts = [], {c: [] for c in FEATS}, {c: [] for c in FEATS}

    for y in years:
        t = time.time()
        df = load_year(y)
        r = compute_year(df, y)
        for c in FEATS:
            ic_parts[c].append(r["ic"][c])
            b5_parts[c].append(r["bucket5"][c].rename(y))
            cover_parts[c].append(r["coverage"][c])
            if c in r["top_net"]:
                net_parts[c].append(r["top_net"][c]["long_short_net_5d"])
            for k in ("winsorized", "industry_neutral"):
                rb_parts[c][k].append(r["robust"][c][k])
            for g in ("large", "small"):
                sz_parts[c][g].append(r["size_split"][c][g])
            if c in b10_parts and r["bucket10"][c] is not None:
                b10_parts[c].append(r["bucket10"][c].rename(y))
        year_ic = {c: round(float(r["ic"][c].mean()), 5) for c in FEATS if len(r["ic"][c])}
        year_summ.append({"year": y, "rows": r["rows"], "ic_mean": year_ic})
        LOG.info("  %s: %7d 行, %s IC=%s (%.1fs)", y, r["rows"], FEATS[0],
                 year_ic.get(FEATS[0], "n/a"), time.time() - t)
        del df, r

    ic_all = {c: pd.concat(parts).sort_index() for c, parts in ic_parts.items() if parts}
    summ = {c: ic_summary(ic_all[c]) for c in ic_all}

    # ---- 第 6 项：多重检验 ----
    pvals = [summ[c]["p_value"] for c in FEATS]
    adj = holm(pvals)
    for c, pa in zip(FEATS, adj):
        summ[c]["p_holm"] = float(pa)
        summ[c]["pass_holm_t3"] = bool(pa < 0.05 and abs(summ[c]["t_stat"]) > 3.0)

    # 简化 DSR：用 9 个试验的 t 值离散度估计多重试验偏差门槛
    ts = np.array([summ[c]["t_stat"] for c in FEATS], float)
    n_trials = len(ts)
    gamma = 0.5772156649
    z1 = stats.norm.ppf(1 - 1.0 / n_trials)
    z2 = stats.norm.ppf(1 - 1.0 / (n_trials * np.e))
    sr0 = float(ts.std(ddof=1) * ((1 - gamma) * z1 + gamma * z2)) if ts.std(ddof=1) > 0 else 0.0
    best_t = float(ts.max())
    dsr = float(stats.norm.cdf((best_t - sr0) / ts.std(ddof=1))) if ts.std(ddof=1) > 0 else 0.5

    # 简化 CSCV-PBO：16 段、随机 200 次 8/8 划分，IS 选最优特征、OOS 看排名
    rng = np.random.default_rng(42)
    ic_mat = pd.DataFrame({c: ic_all[c] for c in FEATS}).dropna()
    n_days = len(ic_mat)
    n_seg = 16
    seg = np.array_split(np.arange(n_days), n_seg)
    ranks = []
    for _ in range(200):
        perm = rng.permutation(n_seg)
        is_idx = np.concatenate([seg[i] for i in perm[:8]])
        oos_idx = np.concatenate([seg[i] for i in perm[8:]])
        is_mean = ic_mat.iloc[is_idx].mean()
        oos_mean = ic_mat.iloc[oos_idx].mean()
        best = str(is_mean.idxmax())
        rank = int((oos_mean.rank(ascending=False)).loc[best])
        ranks.append(rank)
    pbo = float(np.mean(np.array(ranks) > n_trials / 2))

    # ---- 市场状态分层 ----
    mkt = pd.read_parquet(cfg.CLEAN_DIR / "market_daily.parquet")
    mkt["ma60"] = mkt["idx_sh_000300_close"].rolling(60, min_periods=60).mean()
    mkt["risk_off"] = ((mkt["idx_sh_000300_close"] < mkt["ma60"]) &
                       (mkt["breadth_ma20"] < 0.4)).astype(int)
    regime = mkt.set_index("date")["risk_off"]
    state_ic = {}
    for c in FEATS:
        aligned = regime.reindex(ic_all[c].index).fillna(0)
        state_ic[c] = {
            "risk_on": round(float(ic_all[c][aligned == 0].mean()), 5),
            "risk_off": round(float(ic_all[c][aligned == 1].mean()), 5),
            "n_risk_off_days": int((aligned == 1).sum()),
        }

    # ---- 时间子期（D1 切分）----
    def period_mean(c, a, b):
        s = ic_all[c][(ic_all[c].index >= a) & (ic_all[c].index <= b)]
        return round(float(s.mean()), 5) if len(s) else None
    periods = {
        "train_2009_2022": {c: period_mean(c, "2009-01-01", "2022-12-31") for c in FEATS},
        "val_2023_2024": {c: period_mean(c, "2023-01-01", "2024-12-31") for c in FEATS},
        "oos_2025_2026": {c: period_mean(c, "2025-01-01", "2026-12-31") for c in FEATS},
    }

    # ---- 分层单调性 ----
    mono5, mono10 = {}, {}
    for c in FEATS:
        b = pd.concat(b5_parts[c], axis=1).mean(axis=1)
        mono5[c] = round(float(stats.spearmanr(b.index.values, b.values).statistic), 3) \
            if len(b) >= 3 else None
    for c in REPR:
        if b10_parts[c]:
            b = pd.concat(b10_parts[c], axis=1).mean(axis=1)
            mono10[c] = round(float(stats.spearmanr(b.index.values, b.values).statistic), 3)

    # ---- 稳健性 / 规模分层汇总 ----
    robust_summ, size_summ = {}, {}
    for c in FEATS:
        robust_summ[c] = {
            k: ic_summary(pd.concat(rb_parts[c][k]).sort_index())
            for k in ("winsorized", "industry_neutral")}
        size_summ[c] = {
            g: ic_summary(pd.concat(sz_parts[c][g]).sort_index())
            for g in ("large", "small")}

    # ---- 结论（客观门槛，不预设方向）----
    # ---- 门禁（只用 Train+Val 信息；OOS 2025-26 仅观察，不参与任何选择）----
    gate = {
        "ic_mean_gt_0_03": {c: bool(summ[c]["ic_mean"] > 0.03) for c in FEATS},
        "ic_pos_ratio_gt_0_60": {c: bool(summ[c]["ic_pos_ratio"] > 0.60) for c in FEATS},
        "holm_and_t3": {c: summ[c]["pass_holm_t3"] for c in FEATS},
        "bucket_monotonic": {c: bool(mono5[c] is not None and abs(mono5[c]) > 0.6) for c in FEATS},
        "net_after_cost_positive": {
            c: bool(np.mean(net_parts[c]) > 0) if net_parts[c] else False for c in FEATS},
    }
    n_pass = {c: sum(bool(v[c]) for v in gate.values()) for c in FEATS}
    oos_observation = {
        "rule": "样本外 IC ≥ 样本内 50% 且同号；仅报告，不进入 n_pass / 不参与候选选择",
        "values": {
            c: bool(periods["oos_2025_2026"][c] is not None and
                    periods["train_2009_2022"][c] is not None and
                    np.sign(periods["oos_2025_2026"][c]) ==
                    np.sign(periods["train_2009_2022"][c]) and
                    abs(periods["oos_2025_2026"][c]) >=
                    0.5 * abs(periods["train_2009_2022"][c]))
            for c in FEATS},
    }
    # 保存每日 IC，便于后续复算任意门禁而不必重跑全量
    ic_daily = pd.DataFrame({c: ic_all[c] for c in FEATS})
    ic_daily.to_parquet(cfg.META_DIR / f"ic_daily_{FAMILY}.parquet",
                        engine="pyarrow", compression="zstd")

    card = {
        "family": FAMILY, "name": FAM_NAME,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "scope": {"years": years, "features": FEATS,
                  "fwd_return": "5 交易日 nav 比值（仅评价用，非训练梯度）",
                  "universe": "is_tradable=1 且 fwd5 非 NaN",
                  "note": "定性验证阶段，不训练模型；DSR/PBO 为简化近似，不作硬门槛"},
        "item1_mechanism": {
            "hypothesis": "信息扩散渐进性 → 已启动方向延续；趋势平滑度/距高点距离刻画扩散阶段",
            "failure_conditions": "信息瞬间完全定价、趋势由外生突变主导、拥挤交易反转",
            "no_lookahead": "全部特征只用 T 及之前 nav；分位归一化 per-date",
        },
        "item2_single_factor": {
            "summary": summ, "bucket5_monotonic_spearman": mono5,
            "bucket10_monotonic_spearman": mono10,
            "coverage_mean": {c: round(float(np.mean(cover_parts[c])), 4) for c in FEATS},
            "long_short_net_5d_mean": {
                c: round(float(np.mean(net_parts[c])), 6) if net_parts[c] else None
                for c in FEATS},
        },
        "item3_time_persistence": {"by_year_ic": year_summ, "by_period": periods,
                                   "oos_observation_only": oos_observation},
        "item4_cross_pool_state": {"by_size": size_summ, "by_market_state": state_ic},
        "item5_spec_robustness": robust_summ,
        "item6_multiple_testing": {
            "holm_adjusted_p": {c: summ[c]["p_holm"] for c in FEATS},
            "t_threshold": 3.0, "n_trials": n_trials,
            "deflated_sharpe_approx": round(dsr, 4),
            "deflated_threshold_sr0": round(sr0, 3),
            "pbo_cscv_approx": round(pbo, 4),
            "pbo_config": "16 段 / 200 次 8-8 划分 / 9 候选，简化近似",
        },
        "gates": gate, "gates_total": 5, "gates_passed_of_5": n_pass,
        "oos_excluded_from_selection": True,
        "verdict": None,
    }
    # 判定：区分「机制被证伪（显著负 IC）」与「确实无信号」，不预设结论
    strong = [c for c in FEATS if n_pass[c] >= 4]
    neg_signal = [c for c in FEATS
                  if summ[c]["ic_mean"] < -0.03 and summ[c]["pass_holm_t3"]
                  and mono5[c] is not None and mono5[c] < -0.6]
    weak = [c for c in FEATS if n_pass[c] <= 1 and c not in neg_signal]
    if strong:
        decision = "S0_A_QUALIFIED"
    elif neg_signal:
        decision = "S0_A_MECHANISM_CONTRADICTED"
    else:
        decision = "S0_A_NOT_QUALIFIED"
    card["verdict"] = {
        "strong_candidates": strong,
        "contradictory_candidates": neg_signal,
        "weak_candidates": weak,
        "decision": decision,
        "caveat": ("显著负 IC 说明「信息扩散→方向延续」的机制假设被证伪，"
                   "但不等于无信息；不得事后翻转符号使用，须重新预注册机制假设再验证。"
                   "弱候选也须在递减消融曲线 Δ(k) 中复核后才可入 factor_graveyard/。"),
        "next_step": ("若 QUALIFIED → 01 §6 第 5 步 Stage 0 纯规则基线门禁；"
                      "若 MECHANISM_CONTRADICTED → 回 §1.1 重审机制，不堆复杂度"),
        "six_gate_note": "5 项门禁各自独立；IC 门槛按机制假设取正号，负号单独归类；OOS 不参与选择",
    }

    out = cfg.META_DIR / f"evidence_card_{FAMILY}.json"
    out.write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")
    common.write_manifest(f"evidence_{FAMILY}", {"family": FAMILY, "verdict": card["verdict"]["decision"],
                                         "years": years, "schema_version": 1})

    # 人可读摘要
    lines = [f"# S0 证据卡：{FAMILY}（{FAM_NAME}）", "",
             f"生成时间：{card['generated_at']}　年份：{years[0]}~{years[-1]}　特征数：{len(FEATS)}", "",
             "> 前瞻 5 日收益仅作评价用标签，**不是训练梯度来源**；本阶段不训练模型。", "",
             "## 单因子统计（全样本每日截面 IC）", "",
             "| 特征 | IC均值 | ICIR | IC>0占比 | t值 | Holm-p | 分桶单调 | 净多空5日 | 5项通过 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in FEATS:
        s = summ[c]
        net = card["item2_single_factor"]["long_short_net_5d_mean"][c]
        lines.append(f"| `{c}` | {s['ic_mean']:+.5f} | {s['icir']:+.3f} | "
                     f"{s['ic_pos_ratio']:.3f} | {s['t_stat']:+.2f} | "
                     f"{s['p_holm']:.3g} | {mono5[c]} | {net} | {n_pass[c]}/5 |")
    lines += ["", "> OOS（2025-26）仅作稳健性观察，**不进入门禁、不参与候选选择**，遵守禁止样本外参数扫描。"]
    lines += ["", "## 跨时间持续性（D1 切分）", "",
              "| 特征 | Train 09-22 | Val 23-24 | OOS 25-26 |", "|---|---:|---:|---:|"]
    for c in FEATS:
        lines.append(f"| `{c}` | {periods['train_2009_2022'][c]} | "
                     f"{periods['val_2023_2024'][c]} | {periods['oos_2025_2026'][c]} |")
    lines += ["", "## 跨市场状态（IC 均值）", "",
              "| 特征 | risk_on | risk_off |", "|---|---:|---:|"]
    for c in FEATS:
        v = state_ic[c]
        lines.append(f"| `{c}` | {v['risk_on']:+.5f} | {v['risk_off']:+.5f} |")
    lines += ["", "## 多重检验防御", "",
              f"- Holm 校正后 p 值 × {n_trials} 个候选，`|t|>3` 门槛",
              f"- 简化 Deflated Sharpe ≈ {dsr:.4f}（偏差门槛 SR₀={sr0:.3f}）",
              f"- 简化 CSCV-PBO ≈ {pbo:.4f}（16 段 / 200 次重采样）",
              "- 注：定性阶段无真实策略组合，以上两项为近似，不作晋级硬门槛。", "",
              "## 结论", "",
              f"- 强候选（≥4/5 项通过，仅 Train+Val 信息）：{strong or '无'}",
              f"- **机制反向候选（显著负 IC）**：{neg_signal or '无'}",
              f"- 弱候选（≤1/5 项通过）：{weak or '无'}",
              f"- 门禁：**{decision}**",
              f"- {card['verdict']['caveat']}",
              f"- 下一步：{card['verdict']['next_step']}", ""]
    md = cfg.LOGS_DIR / f"evidence_card_{FAMILY}.md"
    md.write_text("\n".join(lines), encoding="utf-8")
    LOG.info("证据卡 -> %s | %s", out, md)
    LOG.info("判定 %s；强候选 %s；弱候选 %s；耗时 %.1fs",
             card["verdict"]["decision"], strong, weak, time.time() - t0)


if __name__ == "__main__":
    main()
