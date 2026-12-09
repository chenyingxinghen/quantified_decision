"""stage 预测状态下的 rank 条件期望诊断（工作日志 63；承接用户 2026-12-09 提问）。

**问题**：在 stage 预测结果的不同条件下，rank 独立回测的平均持有天数与
rank 结果的未来收益条件期望是否分层？这有评估作用吗？

**无前视约束（硬，执行前写死）**
1. stage 概率只用 `date` 当天的模型输出（val_logp 是 train 训练后在 val 的 OOS 预测）；
   不用未来日、不用未来枢轴、不用 event_return 构造条件变量。
2. rank 分数同样只用 `date` 当天输出（rank_gbdt_causal bundle 推理）。
3. 条件变量（stage 概率）绝依赖 event_return / hold_days / 任何未来标签。
4. **日内分位、日内分组**：只在当日 rank Top5 横截面内按 stage 概率分组，
   不跨日 pool（日志 47 §5.1：stage 事件扎堆暴跌日，全局分位是跨日构成伪象）。
5. event_return / hold_days 只作被解释量（评估用），不进任何决策或选择。
6. 不读 OOS 2025–2026；窗口与 eval_ruler 一致（2023-01-01~2024-10-08）。
7. 不改标签/模型/配置/组合层；产物另存 data/experiments/。

**预注册（写死，不扫参）**
- 样本：每日 rank Top5 入选事件（can_enter=1, event_observed=1, is_censored=0,
  event_return 有限），rank_gbdt_causal 双 seed 7/27。
- 条件变量：stage 6 个连续概率 S/M/L × U/D；argmax 99.9% 为 N，故不用类别标签。
- 口径 A（主，日内高低组）：当日 Top5 内按某 stage 概率排序，高组 vs 低组比较
  event_return 与 hold_days 均值。Top5 分 top2/bottom3（固定，不扫阈值）。
- 口径 B（状态组合）：stage 概率按当日 Top5 内分位组合（如 S-U 排名靠前 & M-U 靠前），
  比较组合组 vs 其余的收益。
- 随机基线：同日打乱 stage 概率后走同样分组，重复 5 次取均值。
- 显著性：按日分块自助 500 次，报差值与 95% CI。双 seed 同号才算稳健。
- 判定：若高低组收益差 CI 跨 0 且双 seed 不一致 → 无分层，stage 条件期望无评估价值，
  不进入可操作规则；若显著分层 → 仅证明相关，能否转成增量须另写预注册回测。

性能：rank 分数推理 ~24s/seed；stage 概率加载 ~1s；事件级计算向量化；500 次自助秒级。

用法：
    python scripts/diagnostics/79_stage_conditional_expectation.py --bootstrap 500
    python scripts/diagnostics/79_stage_conditional_expectation.py --bootstrap 100 --out <path>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from config import pipeline as cfg
from core.data.panels import RANK_EXTRA_COLS, rank_pool_columns, load_rank_panel
from core.models.artifact import latest, load_bundle
from core.eval.ruler import VAL_CUT

ART = cfg.ROOT / "artifacts" / "models" / "stage_keypoint"
SEED_DIRS = {
    7: "stage_keypoint_7_20261207_003917",
    27: "stage_keypoint_27_20261207_010406",
}
RANK_MODEL = "rank_gbdt_causal"
SEEDS = (7, 27)
TOP_K = 5
HIGH_N = 2                       # Top5 内取前 2 为高组，后 3 为低组（固定，不扫参）
RANDOM_REPS = 5
BOOT_REPS = 500
DEFAULT_OUT = (cfg.ROOT / "data" / "experiments" / "stage_conditional_expectation"
               / "conditional_expectation.json")
PROBS = [f"{s}{c}" for s in ("S", "M", "L") for c in ("U", "D")]


# ---------------------------------------------------------------- 数据加载

def load_stage_pred(seed: int) -> pd.DataFrame:
    """stage date 当天输出的 9 个 logits → 6 个连续概率（U/D），softmax 按尺度。"""
    d = ART / SEED_DIRS[seed]
    idx = pd.read_parquet(d / "val_index.parquet")
    logp = np.load(d / "val_logp.npy").astype(np.float64)
    if len(idx) != len(logp):
        raise SystemExit(f"stage 预测长度不一致 seed={seed}")
    p = np.exp(logp).reshape(-1, 3, 3)
    p = p / p.sum(axis=2, keepdims=True)
    out = idx.copy()
    for i, s in enumerate(("S", "M", "L")):
        out[f"{s}U"] = p[:, i, 1]
        out[f"{s}D"] = p[:, i, 2]
    return out[["code", "date"] + PROBS]


def load_rank_score(seed: int) -> pd.DataFrame:
    """rank_gbdt_causal 在 2023-24 全样本的 date 当日分数。"""
    panel = load_rank_panel((2023, 2024), feature_cols=rank_pool_columns(),
                            only_events=False, extra_cols=RANK_EXTRA_COLS)
    pth = latest(RANK_MODEL, seed)
    if pth is None:
        raise SystemExit(f"缺 {RANK_MODEL} seed={seed}")
    b = load_bundle(pth)
    X = b["norm"].transform(panel[b["features"]].to_numpy(float))
    return pd.DataFrame({"date": panel["date"].astype(str),
                         "code": panel["code"].astype(str),
                         "rank": b["booster"].predict(X)})


def load_causal_events() -> pd.DataFrame:
    """因果尺可入场事件，窗口与 eval_ruler 一致。event_return/hold_days 只作被解释量。"""
    fs = [pd.read_parquet(cfg.DATA_DIR / "labels_causal" / f"labels_causal_{y}.parquet",
                          columns=["date", "code", "can_enter", "event_observed",
                                   "is_censored", "event_return", "hold_days"])
          for y in (2023, 2024)]
    d = pd.concat(fs, ignore_index=True)
    d["date"] = d["date"].astype(str)
    d["code"] = d["code"].astype(str)
    d = d[(d["date"] >= "2023-01-01") & (d["date"] <= VAL_CUT)]
    d = d[(d["can_enter"] == 1) & (d["event_observed"] == 1) & (d["is_censored"] == 0)]
    return d[np.isfinite(d["event_return"]) & np.isfinite(d["hold_days"])].reset_index(drop=True)


# ---------------------------------------------------------------- 统计工具

def boot_diff(ha: np.ndarray, na: np.ndarray, hb: np.ndarray, nb: np.ndarray,
              reps: int, seed: int) -> tuple[float, float, float, float]:
    """配对分块自助：A−B（单元一一对应，按日）。"""
    ha, na, hb, nb = (np.asarray(v, float) for v in (ha, na, hb, nb))
    keep = (na > 0) & (nb > 0)
    ha, na, hb, nb = ha[keep], na[keep], hb[keep], nb[keep]
    if len(ha) == 0:
        return 0.0, 0.0, 0.0, 1.0
    point = float(ha.sum() / na.sum() - hb.sum() / nb.sum())
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(ha), size=(reps, len(ha)))
    vals = ha[ix].sum(1) / na[ix].sum(1) - hb[ix].sum(1) / nb[ix].sum(1)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    p = min(1.0, 2.0 * min(float((vals > 0).mean()), float((vals < 0).mean())))
    return point, float(lo), float(hi), p


def boot_mean(h: np.ndarray, n: np.ndarray, reps: int, seed: int) -> tuple[float, float, float]:
    h, n = np.asarray(h, float), np.asarray(n, float)
    keep = n > 0
    h, n = h[keep], n[keep]
    if len(h) == 0:
        return 0.0, 0.0, 0.0
    point = float(h.sum() / n.sum())
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(h), size=(reps, len(h)))
    vals = h[ix].sum(1) / n[ix].sum(1)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return point, float(lo), float(hi)


# ---------------------------------------------------------------- 主分析

def build_top5(events: pd.DataFrame, stage: pd.DataFrame, score: pd.DataFrame) -> pd.DataFrame:
    """每日 rank Top5 入选事件，merge 当日 stage 概率。全为 date 当日可得信息。"""
    m = events.merge(score, on=["date", "code"], how="inner", validate="one_to_one")
    m = m.merge(stage, on=["date", "code"], how="left", validate="many_to_one")
    if m[PROBS].isna().any().any():
        m = m.dropna(subset=PROBS)
    m = m.sort_values(["date", "rank"], ascending=[True, False], kind="mergesort")
    m["rk"] = m.groupby("date")["rank"].rank(ascending=False, method="first")
    return m[m["rk"] <= TOP_K].copy()


def daily_high_low(m: pd.DataFrame, col: str, seed: int, bootstrap: int) -> dict:
    """口径 A：当日 Top5 内按 stage 概率分高低组，比较收益/持有期。

    单次遍历按日收集高组/低组的 (sum, n) 与随机基线，按日分块自助配对。
    低组基准是同日 Top5 的其余 3 个（固定 HIGH_N=2，不扫参）。
    """
    ret_h, ret_n, hold_h, hold_n = [], [], [], []     # 高组逐日 sum/n
    ret_l, ret_ln, hold_l, hold_ln = [], [], [], []   # 低组逐日 sum/n
    rand_h, rand_n = [], []                           # 随机高组逐日均值/n
    rng = np.random.default_rng(seed)
    for _, g in m.groupby("date", sort=False):
        n = len(g)
        if n < TOP_K:
            continue
        g = g.sort_values(col, ascending=False, kind="mergesort")
        hi = g.iloc[:HIGH_N]
        lo = g.iloc[HIGH_N:TOP_K]
        ret_h.append(hi["event_return"].sum()); ret_n.append(len(hi))
        hold_h.append(hi["hold_days"].sum()); hold_n.append(len(hi))
        ret_l.append(lo["event_return"].sum()); ret_ln.append(len(lo))
        hold_l.append(lo["hold_days"].sum()); hold_ln.append(len(lo))
        # 随机基线：同日打乱该 stage 概率的顺序，同样取前 HIGH_N
        v = g[col].to_numpy()
        rv = g["event_return"].to_numpy()
        rr = [float(rv[np.argsort(-v[rng.permutation(n)], kind="stable")[:HIGH_N]].mean())
              for _ in range(RANDOM_REPS)]
        rand_h.append(float(np.mean(rr))); rand_n.append(1.0)

    dret = boot_diff(ret_h, ret_n, ret_l, ret_ln, bootstrap, 1001)
    mret = boot_mean(ret_h, ret_n, bootstrap, 1002)
    dret_rand = boot_diff(rand_h, rand_n, ret_l, ret_ln, bootstrap, 1003)
    dhold = boot_diff(hold_h, hold_n, hold_l, hold_ln, bootstrap, 1004)
    return {
        "n_days": len(ret_h), "n_high_events": int(np.sum(ret_n)),
        "high_group": {"event_return": round(mret[0], 5),
                       "event_return_ci": [round(mret[1], 5), round(mret[2], 5)],
                       "hold_days": round(float(np.sum(hold_h) / max(np.sum(hold_n), 1)), 3)},
        "diff_high_minus_low": {"event_return": round(dret[0], 5),
                                "ci": [round(dret[1], 5), round(dret[2], 5)],
                                "p_two_sided": round(dret[3], 4)},
        "diff_random_high_minus_low": {"event_return": round(dret_rand[0], 5),
                                       "ci": [round(dret_rand[1], 5), round(dret_rand[2], 5)],
                                       "p_two_sided": round(dret_rand[3], 4)},
        "diff_hold_high_minus_low": {"hold_days": round(dhold[0], 3),
                                     "ci": [round(dhold[1], 3), round(dhold[2], 3)],
                                     "p_two_sided": round(dhold[3], 4)},
    }


def state_combo(m: pd.DataFrame, bootstrap: int) -> dict:
    """口径 B：stage 概率日内组合状态（S-U 与 M-U 均排 Top5 前半）下的 rank 收益。"""
    out = {}
    for name, cols in (("S_U_M_U", ("SU", "MU")), ("S_D_M_D", ("SD", "MD")),
                       ("S_U_L_U", ("SU", "LU"))):
        hs, ns, os_, on = [], [], [], []
        for _, g in m.groupby("date", sort=False):
            if len(g) < TOP_K:
                continue
            g = g.copy()
            for c in cols:
                g[f"_r_{c}"] = g[c].rank(pct=True)
            both = np.ones(len(g), bool)
            for c in cols:
                both &= (g[f"_r_{c}"] >= 0.6).to_numpy()
            if both.any() and (~both).any():
                hs.append(g.loc[both, "event_return"].sum()); ns.append(int(both.sum()))
                os_.append(g.loc[~both, "event_return"].sum()); on.append(int((~both).sum()))
        d = boot_diff(np.asarray(hs), np.asarray(ns),
                      np.asarray(os_), np.asarray(on), bootstrap, 2001)
        out[name] = {"n_days": len(hs), "n_events": int(np.sum(ns)),
                     "diff_both_minus_rest": {"event_return": round(d[0], 5),
                                              "ci": [round(d[1], 5), round(d[2], 5)],
                                              "p_two_sided": round(d[3], 4)}}
    return out


def analyze(seed: int, m: pd.DataFrame, bootstrap: int) -> dict:
    return {
        "n_top5_events": int(len(m)), "n_days": int(m.date.nunique()),
        "mean_event_return": round(float(m.event_return.mean()), 5),
        "mean_hold_days": round(float(m.hold_days.mean()), 3),
        "by_prob_high_low": {c: daily_high_low(m, c, seed, bootstrap) for c in PROBS},
        "state_combo": state_combo(m, bootstrap),
    }


def verdict(rep: dict) -> dict:
    """收益分层与持有期分层分开判定（两者结论可能不同，不可混为一谈）。

    收益分层需双 seed 同号、CI 不过 0、且随机基线不显著；持有期分层只需双 seed 同号且
    CI 不过 0（持有期的随机基线不单独判，因为持有期由出场规则决定而非分数排序）。
    """
    ret_sig, hold_sig = {}, {}
    for s, r in rep["seeds"].items():
        for c in PROBS:
            v = r["by_prob_high_low"][c]
            d, dr = v["diff_high_minus_low"], v["diff_random_high_minus_low"]
            dh = v["diff_hold_high_minus_low"]
            ret_sig[(s, c)] = (d["ci"][0] > 0 or d["ci"][1] < 0) and \
                              (dr["ci"][0] <= 0 <= dr["ci"][1])
            hold_sig[(s, c)] = (dh["ci"][0] > 0 or dh["ci"][1] < 0)
    ret_layered = [c for c in PROBS if all(ret_sig.get((s, c), False) for s in rep["seeds"])]
    hold_layered = [c for c in PROBS if all(hold_sig.get((s, c), False) for s in rep["seeds"])]
    if ret_layered:
        decision = "CONDITIONAL_RETURN_LAYERING"
    elif hold_layered:
        decision = "HOLD_ONLY_LAYERING_NO_RETURN_GAIN"
    else:
        decision = "NO_CONDITIONAL_LAYERING"
    return {
        "return_layered_probs": ret_layered,
        "hold_layered_probs": hold_layered,
        "decision": decision,
        "note": ("持有期分层≠收益增量：stage 概率高可能对应更长持仓，但在因果尺上不转化为"
                 "超额收益。本脚本只读诊断，不产出准入结论；能否转成增量须另写预注册规则回测。"),
    }


# ---------------------------------------------------------------- 主流程

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", type=int, default=BOOT_REPS)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args()

    print("[load] 因果尺事件（只作被解释量）...", flush=True)
    events = load_causal_events()
    print(f"  {len(events):,} 事件 / {events.date.nunique()} 天", flush=True)

    rep: dict = {
        "config": {
            "val": ["2023-01-01", VAL_CUT], "rank_model": RANK_MODEL,
            "top_k": TOP_K, "high_group_n": HIGH_N, "random_reps": RANDOM_REPS,
            "bootstrap_reps": a.bootstrap, "probs": PROBS,
            "antilookahead": ("stage/rank 分数均为 date 当日 OOS 输出；日内分组不跨日；"
                              "event_return/hold_days 仅作被解释量；不读 OOS 2025-26"),
        },
        "seeds": {},
    }
    for seed in SEEDS:
        print(f"[load] stage seed={seed} + rank seed={seed} ...", flush=True)
        stage = load_stage_pred(seed)
        score = load_rank_score(seed)
        m = build_top5(events, stage, score)
        print(f"[calc] seed={seed}: {len(m):,} Top5 事件 / {m.date.nunique()} 天", flush=True)
        rep["seeds"][str(seed)] = analyze(seed, m, a.bootstrap)
        su = rep["seeds"][str(seed)]["by_prob_high_low"]["SU"]
        print(f"  SU 高−低 收益差 {su['diff_high_minus_low']['event_return']:+.5f} "
              f"CI {su['diff_high_minus_low']['ci']} | 随机基线差 "
              f"{su['diff_random_high_minus_low']['event_return']:+.5f}", flush=True)
        print(f"  SU 高−低 持有期差 {su['diff_hold_high_minus_low']['hold_days']:+.3f} 日", flush=True)

    rep["verdict"] = verdict(rep)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[verdict] {rep['verdict']['decision']} "
          f"return={rep['verdict']['return_layered_probs']} "
          f"hold={rep['verdict']['hold_layered_probs']}", flush=True)
    print(f"[write] {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
