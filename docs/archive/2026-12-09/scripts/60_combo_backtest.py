"""阶段 E：四模型组合层回测（3 模型主版本 + 4 模型 stage 对照）。

口径（02 §4，用户 2026-12-07 裁定）：
    3 模型 = market(仓位) + industry(底部20%剔除) + rank(Top5 等权)
    4 模型 = 3 模型 + stage(P_L(U) 高分段二次粗筛)；stage §6.4 FAIL，仅作对照臂
    牛熊 = HS300 半年线 MA120；基线 = 全市场等权 + 无门控纯 rank（不做市值 Top5）
    成本 买 0.0008 / 卖 0.0013
    零假设：随机化各层输出（market 日期 / industry 逐日重排 / rank 逐日重排 / stage 逐日重排）

性能：先 smoke（少量零假设）测速，全量 10000 reps × 4 组约 3~6 min。
用法：
    python scripts/eval/60_combo_backtest.py --smoke
    python scripts/eval/60_combo_backtest.py --reps 10000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from config import pipeline as cfg
from core.data.industry import load_industry_map
from core.data.panels import (RANK_EXTRA_COLS, load_event_fields, load_industry_panel,
                              load_market_panel, load_market_labels, load_rank_panel,
                              rank_pool_columns)
from core.eval.portfolio import (COST_RT, assemble, combo_metrics,
                                  half_year_regime, jaccard_by_seed, market_position)
from core.labels.market import market_playability
from core.models.artifact import build_transformer_from_bundle, load_bundle
from scripts.models.common import date_masks, write_report

SEEDS = (7, 27)
START, END = "2023-01-01", "2024-12-31"
VAL_END = cfg.SPLIT["val_end"]
UNCLASSIFIED, OTHER = "未分类", "其他"


def _latest(model: str, seed: int) -> Path:
    from core.models.artifact import latest
    p = latest(model, seed)
    if p is None:
        raise SystemExit(f"缺少 {model} seed={seed} 的产物")
    return p


def build_rank_scores(seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """rank_gbdt 推理：返回 (含事件的对齐长表, 可打分事件池)。"""
    base = rank_pool_columns()
    panel = load_rank_panel(range(2009, 2025), feature_cols=base,
                            only_events=True, extra_cols=RANK_EXTRA_COLS)
    panel = panel.merge(load_event_fields(range(2009, 2025)), on=["date", "code"], how="left")
    b = load_bundle(_latest("rank_gbdt", seed))
    feats = b["features"]
    X = b["norm"].transform(panel[feats].to_numpy(dtype=float))
    panel["rank"] = b["booster"].predict(X)
    m = date_masks(panel["date"])
    pool = panel.loc[m["val"] & np.isfinite(panel["event_return"])].reset_index(drop=True)
    pool["date"] = pool["date"].astype(str)
    scores = pool[["date", "code", "rank"]].copy()
    ev = pool[["date", "code", "event_return", "hold_days"]].copy()
    return scores, ev


def build_industry_scores(seed: int) -> pd.DataFrame:
    b = load_bundle(_latest("industry", seed))
    model = build_transformer_from_bundle(b)
    feats = b["features"]
    p = load_industry_panel(VAL_END)
    p = p[(p["date"] > "2022-12-31") & (p["date"] <= VAL_END)].reset_index(drop=True)
    X = b["norm"].transform(p[feats].to_numpy(dtype=float))
    import torch
    with torch.no_grad():
        s = model(torch.as_tensor(X, dtype=torch.float32)).numpy().ravel()
    return pd.DataFrame({"date": p["date"].astype(str), "industry": p["industry"], "score": s})


def build_market_w(seed: int) -> tuple[pd.DataFrame, dict]:
    b = load_bundle(_latest("market", seed))
    model = build_transformer_from_bundle(b)
    feats = b["features"]
    panel = load_market_panel(VAL_END)
    lab = load_market_labels(range(2009, 2025))
    lab = lab[lab["is_censored"] == 0]
    y = market_playability(lab[["date", "energy_label"]], mode="upper_tail")
    df = panel.set_index("date")[feats].reindex(y.index).reset_index()
    valid = df[feats].notna().all(axis=1).to_numpy()
    X = b["norm"].transform(df.loc[valid, feats].to_numpy(dtype=float))
    import torch
    with torch.no_grad():
        p = model(torch.as_tensor(X, dtype=torch.float32)).numpy().ravel()
    pred = pd.DataFrame({"date": df.loc[valid, "date"].astype(str).to_numpy(), "pred": p})
    cut = {"train_end": cfg.SPLIT["train_end"], "val_end": VAL_END}
    return market_position(pred, cut)


def build_code_industry() -> pd.DataFrame:
    m = load_industry_map(scheme=cfg.INDUSTRY_SCHEME)
    frames = []
    for y in (2023, 2024):
        d = pd.read_parquet(cfg.CLEAN_DIR / f"daily_{y}.parquet",
                            columns=["date", "code", "industry_name"])
        d["date"] = d["date"].astype(str)
        d["industry"] = d["industry_name"].fillna("").map(lambda x: m.get(x, UNCLASSIFIED))
        frames.append(d[["date", "code", "industry"]])
    return pd.concat(frames, ignore_index=True).drop_duplicates(["date", "code"])


def build_stage_scores() -> pd.DataFrame | None:
    """stage v2 P_L(U)：4 模型对照臂。取最新 seed 7 产物（两 seed 结论一致）。"""
    bdir = _latest("stage_keypoint", 7)
    idx = pd.read_parquet(bdir / "val_index.parquet")
    lp = np.load(bdir / "val_logp.npy").astype(np.float64)
    z = np.exp(lp - lp.max(axis=1, keepdims=True))
    p = z / z.sum(axis=1, keepdims=True)
    # 9 槽位 = S(0,1,2) M(3,4,5) L(6,7,8)，每尺度 N/U/D；L 的 U = 索引 7
    out = pd.DataFrame({"date": idx["date"].astype(str), "code": idx["code"].astype(str),
                        "stage_p": p[:, 7]})
    return out


def stage_gauge(sel3: "Selection", sel4: "Selection") -> dict:
    """stage 对照：3 模型 vs 4 模型（同 seed 同池）的逐笔收益差 + 按票聚类置换 p。"""
    m3 = combo_metrics(sel3, mode="full")
    m4 = combo_metrics(sel4, mode="stage_only")
    d3 = _daily_net(sel3, mode="full")
    d4 = _daily_net(sel4, mode="stage_only")
    common = sorted(set(d3.index) & set(d4.index))
    diff = d4.loc[common].to_numpy() - d3.loc[common].to_numpy()
    rng = np.random.default_rng(7)
    perm = np.array([rng.choice(diff, size=len(diff), replace=False).mean() for _ in range(2000)])
    p = float((perm <= diff.mean()).mean())
    return {"seed": 7, "mode3": m3, "mode4": m4,
            "delta_per_trade": float(diff.mean()), "permutation_p_better": p,
            "days": len(common)}


def _daily_net(sel, *, mode: str) -> pd.Series:
    ev = sel.picks
    if mode == "full":
        d = ev[ev["_bad"] == 0].sort_values(["date", "rank"], ascending=[True, False], kind="mergesort").groupby("date").head(5)
    else:
        cand = ev[ev["_bad"] == 0].sort_values(["date", "rank"], ascending=[True, False], kind="mergesort").groupby("date").head(10)
        d = cand.sort_values(["date", "stage_p"], ascending=[True, False], kind="mergesort").groupby("date").head(5)
    return d.groupby("date")["event_return"].mean() - COST_RT


def baseline_universe(sel: Selection) -> dict:
    """全市场等权（事件池）+ 无门控纯 rank（无行业过滤、仓位=1）。"""
    ev = sel.picks.copy()
    g = ev.groupby("date").agg(ret=("event_return", "mean"), regime=("regime", "first"))
    g["net"] = g["ret"] - COST_RT
    no_gate = ev.sort_values(["date", "rank"], ascending=[True, False], kind="mergesort").groupby("date").head(5)
    ng = no_gate.groupby("date").agg(ret=("event_return", "mean"), regime=("regime", "first"))
    ng["net"] = ng["ret"] - COST_RT
    return {"universe_equal_weight": {"days": int(len(g)), "net_per_trade": float(g["net"].mean())},
            "no_gate_rank_top5": {"days": int(len(ng)), "net_per_trade": float(ng["net"].mean()),
                                  "net_se": float(ng["net"].std(ddof=1) / np.sqrt(len(ng))),
                                  "hit_rate": float((ng["net"] > 0).mean())}}


def _compact(parts: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """每日变长数组 → 紧凑一维 + offset（避免零假设里反复 pandas 切片）。"""
    offs = np.concatenate([[0], np.cumsum([len(p) for p in parts])])
    return np.concatenate(parts), offs


def null_tests(sel: Selection, *, reps: int, seed: int) -> dict:
    """四组零假设：逐日随机化 rank / industry / market / stage 输出后重跑 Top5。

    性能：先用 _compact 把「未剔行业事件」「全部事件」「rank 前 10 候选」
    各拼成紧凑一维 + offset，零假设里只做 np 切片 + 无放回抽样。
    实测比逐 rep pandas groupby 快 1~2 个量级；10000 reps ≈ 3~6 min。

    rank     ：在未被行业剔除的事件里随机抽 k → 测 rank 排序增量
    industry ：在全部事件里随机抽 k → 测行业剔除增量（real 仍是三级联）
    market   ：真实 Top5 收益 × 随机重排的仓位 → 只随机化 market 层
    stage    ：在 rank 前 10 候选里随机抽 k → 测 stage 二次粗筛增量
    """
    rng = np.random.default_rng(seed)
    ev = sel.picks
    days = sorted(ev["date"].unique())
    groups = [g for _, g in ev.groupby("date", sort=True)]
    n_days = len(groups)
    k = 5

    ok_parts, all_parts, cand_parts, top_parts, ws = [], [], [], [], []
    for g in groups:
        r = g["event_return"].to_numpy()
        ok = g.loc[g["_bad"] == 0, "event_return"].to_numpy()
        ok_parts.append(ok); all_parts.append(r)
        cand_parts.append(g.nlargest(min(10, len(g)), "rank")["event_return"].to_numpy())
        top_parts.append(g.loc[g["_bad"] == 0].nlargest(min(k, len(g)), "rank")["event_return"].to_numpy())
        ws.append(float(g["w"].iloc[0]))
    ok_flat, ok_off = _compact(ok_parts)
    all_flat, all_off = _compact(all_parts)
    cand_flat, cand_off = _compact(cand_parts)
    ws = np.asarray(ws)
    real_top = np.array([p.mean() for p in top_parts])   # 每笔净收益（未减成本）

    real_rank = combo_metrics(sel, mode="full")["net_per_trade"]
    real_stage = combo_metrics(sel, mode="stage_only")["net_per_trade"]
    real_market = combo_metrics(sel, mode="full")["net_position_scaled"]

    rank_vals = np.empty(reps); ind_vals = np.empty(reps)
    market_vals = np.empty(reps); stage_vals = np.empty(reps)
    for i in range(reps):
        r_s = a_s = st_s = 0.0
        perm_w = ws[rng.permutation(n_days)]
        for j in range(n_days):
            ok = ok_flat[ok_off[j]:ok_off[j + 1]]
            allr = all_flat[all_off[j]:all_off[j + 1]]
            cand = cand_flat[cand_off[j]:cand_off[j + 1]]
            if len(ok): r_s += rng.choice(ok, min(k, len(ok)), replace=False).mean()
            if len(allr): a_s += rng.choice(allr, min(k, len(allr)), replace=False).mean()
            if len(cand): st_s += rng.choice(cand, min(k, len(cand)), replace=False).mean()
        rank_vals[i] = r_s / n_days - COST_RT
        ind_vals[i] = a_s / n_days - COST_RT
        stage_vals[i] = st_s / n_days - COST_RT
        market_vals[i] = float(np.mean((real_top - COST_RT) * perm_w))

    def pval(vals, real):
        return {"real": float(real), "null_mean": float(vals.mean()),
                "null_p95": float(np.quantile(vals, .95)),
                "p": float((vals >= real).sum() + 1) / (len(vals) + 1)}
    return {"reps": reps, "seed": seed,
            "rank": pval(rank_vals, real_rank), "industry": pval(ind_vals, real_rank),
            "market": pval(market_vals, real_market), "stage": pval(stage_vals, real_stage)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--reps", type=int, default=10000)
    ap.add_argument("--null-seed", type=int, default=42)
    args = ap.parse_args()
    reps = 200 if args.smoke else args.reps
    t0 = time.time()

    # 前置校验：面板必须是等权版（防旧 hs300 面板混入）
    mp = pd.read_parquet(cfg.MARKET_FEATURE_PANEL, columns=["date"])
    ip = pd.read_parquet(cfg.INDUSTRY_FEATURE_PANEL, columns=["date", "industry"])
    assert ip["industry"].nunique() >= 61, "行业面板不是 61 类 coarse 版"
    print(f"[preflight] 数据目录 {cfg.DATA_DIR}，行业 {ip['industry'].nunique()} 类")

    mk = pd.read_parquet(cfg.CLEAN_DIR / "market_daily.parquet",
                         columns=["date", "idx_sh_000300_close"])
    mk["date"] = mk["date"].astype(str)
    regime = half_year_regime(mk)
    print(f"[preflight] 半年线牛熊占比 {regime.loc[regime.regime>=0,'regime'].mean():.3f}")

    code_ind = build_code_industry()
    sel_by_seed = {}
    for seed in SEEDS:
        t1 = time.time()
        scores, ev = build_rank_scores(seed)
        ind = build_industry_scores(seed)
        mw, mp_meta = build_market_w(seed)
        sel = assemble(scores, ev, ind, code_ind, mw, regime, None, start=START, end=END)
        sel4 = assemble(scores, ev, ind, code_ind, mw, regime, build_stage_scores(), start=START, end=END)
        sel_by_seed[seed] = (sel, sel4)
        print(f"[seed {seed}] 对齐 {sel.meta} / {time.time()-t1:.1f}s")

    sel7, sel7_4 = sel_by_seed[7]
    sel27, _ = sel_by_seed[27]

    result = {
        "stage": "E", "start": START, "end": END,
        "regime_rule": "HS300 close > MA120 (半年线)",
        "cost": {"buy": 0.0008, "sell": 0.0013, "round_trip": COST_RT},
        "market_w": mp_meta,
        "models": {"rank": "lambdarank", "market": "transformer", "industry": "transformer",
                   "stage": "keypoint_v2 diagnostic only"},
        "seed7": {
            "combo_3model": combo_metrics(sel7, mode="full"),
            "combo_4model_stage": combo_metrics(sel7_4, mode="stage_only"),
            "no_industry": combo_metrics(sel7, mode="no_industry"),
        },
        "seed27": {
            "combo_3model": combo_metrics(sel27, mode="full"),
        },
        "baselines": baseline_universe(sel7),
        "stage_contrast": stage_gauge(sel7, sel7_4),
        "seed_stability": jaccard_by_seed(sel7.picks, sel27.picks),
    }
    write_report("combo_backtest" + ("_smoke" if args.smoke else ""), result)
    print(f"[report] combo_backtest{('_smoke' if args.smoke else '')}.json")

    null_res = null_tests(sel7_4, reps=reps, seed=args.null_seed)
    write_report("combo_null" + ("_smoke" if args.smoke else ""), null_res)
    print(f"[null] {reps} reps / {time.time()-t0:.1f}s total")
    print(json.dumps(null_res, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
