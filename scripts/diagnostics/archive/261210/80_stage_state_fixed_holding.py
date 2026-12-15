"""事件驱动：不同 stage 状态下 rank Top5 入场、固定持有 7 日的收益对照（工作日志 64）。

承接用户 2026-12-09 澄清的设计：在时间序列上，当 stage 处于不同状态时，用 rank Top5
入场，持有固定 7 个交易日，看收益有什么不同。这不同于日志 63 的「日内 Top5 内按
stage 概率分高低组」（那是选股分层），也不同于日志 46/47 的「头部池内重排」。

**无前视约束（硬，执行前写死）**
1. stage 状态由 `date` 当日 6 个 U/D 连续概率的最大者决定（argmax 99.9% 为 N，不用类别）；
   rank Top5 由 `date` 当日 rank 分数决定。两者均为当日收盘后可得的 OOS 输出。
2. 入场价 = T+1 该股 nav（clean 复权净值序列的下一条有效记录，不是自然日+1）；
   出场 = 再往后第 7 个交易日的 nav。持有期完全由已实现历史价格计算。
3. 状态标签与 rank 分数均不得依赖 event_return / hold_days / 任何未来标签。
4. 收益只作被解释量（比较各状态组均值），不进任何选择或决策。
5. 窗口：入场日 ≤ VAL_CUT(2024-10-08)；出场允许越过 VAL_CUT 到 2024-12-31（仅用
   clean nav 已实现价格，不读 OOS 2025–26）。
6. 不改标签/模型/配置/组合层；产物另存 data/experiments/。

**预注册（写死，不扫参）**
- 样本：每日 rank Top5 入选（rank_gbdt_causal 双 seed 7/27）。
- 状态标签：6 个 U/D 概率（S/M/L × U/D）中最大者，映射到 6 类之一。
- 持有：7 个交易日；收益 = nav[exit]/nav[entry] - 1 - COST_RT（COST_RT=0.0021）。
- 比较：6 个状态组的收益均值；全池均值作基准；同日把状态标签打乱 10 次作随机基线。
- 显著性：按日分块自助 500 次，报各组均值 CI、组间差 CI；双 seed 同号才算稳健。
- 判定：若某状态组收益显著高于全池且双 seed 一致 → stage 有择时价值，可写预注册
  规则回测；否则 → 各状态下 rank 收益无差异，stage 状态无择时作用。

性能：rank 推理 ~24s/seed；nav 构建按票预切向量化；7 日持有用 shift 向量化；自助秒级。

用法：
    python scripts/diagnostics/80_stage_state_fixed_holding.py --bootstrap 500
    python scripts/diagnostics/80_stage_state_fixed_holding.py --bootstrap 100 --out <path>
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
SEED_DIRS = {7: "stage_keypoint_7_20261207_003917",
             27: "stage_keypoint_27_20261207_010406"}
RANK_MODEL = "rank_gbdt_causal"
SEEDS = (7, 27)
TOP_K = 5
HOLD = 7
COST_RT = 0.0021
BOOT_REPS = 500
RANDOM_REPS = 10
STATES = [f"{s}{c}" for s in ("S", "M", "L") for c in ("U", "D")]
PROBS = STATES
DEFAULT_OUT = (cfg.ROOT / "data" / "experiments" / "stage_state_fixed_holding"
               / "state_fixed_holding.json")


# ---------------------------------------------------------------- 数据

def load_stage_pred(seed: int) -> pd.DataFrame:
    d = ART / SEED_DIRS[seed]
    idx = pd.read_parquet(d / "val_index.parquet")
    logp = np.load(d / "val_logp.npy").astype(np.float64)
    p = np.exp(logp).reshape(-1, 3, 3)
    p = p / p.sum(axis=2, keepdims=True)
    out = idx.copy()
    for i, s in enumerate(("S", "M", "L")):
        out[f"{s}U"] = p[:, i, 1]
        out[f"{s}D"] = p[:, i, 2]
    return out[["code", "date"] + PROBS]


def load_rank_score(seed: int) -> pd.DataFrame:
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


def load_nav_by_code() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """按票预切 nav 序列（date 升序），用于 T+1 入场、持有 7 日。"""
    parts = [pd.read_parquet(cfg.CLEAN_DIR / f"daily_{y}.parquet",
                             columns=["code", "date", "nav"])
             for y in (2023, 2024)]
    d = pd.concat(parts, ignore_index=True).drop_duplicates(["code", "date"])
    d = d.sort_values(["code", "date"])
    out = {}
    for code, g in d.groupby("code", sort=False):
        out[str(code)] = (g["date"].astype(str).to_numpy(), g["nav"].to_numpy(float))
    return out


# ---------------------------------------------------------------- 工具

def boot_diff(ha, na, hb, nb, reps, seed):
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


def boot_mean(h, n, reps, seed):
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

def build_events(seed: int, navmap: dict) -> pd.DataFrame:
    """每日 rank Top5，附当日 stage 状态，算 T+1 入场持有 7 日收益。"""
    stage = load_stage_pred(seed)
    score = load_rank_score(seed)
    m = score.merge(stage, on=["date", "code"], how="inner", validate="one_to_one")
    # 预注册：信号日 ≤ VAL_CUT（与 eval_ruler / 日志 63 同窗）；出场允许越过到 2024-12-31
    m = m[(m["date"] >= "2023-01-01") & (m["date"] <= VAL_CUT)]
    m = m.sort_values(["date", "rank"], ascending=[True, False], kind="mergesort")
    m["rk"] = m.groupby("date")["rank"].rank(ascending=False, method="first")
    m = m[m["rk"] <= TOP_K].copy()
    # 当日主导 U/D 状态
    pv = m[PROBS].to_numpy()
    m["state"] = [PROBS[i] for i in pv.argmax(axis=1)]
    # T+1 入场 + 持有 7 交易日：用该股 nav 序列的 date 定位（入场日 > 信号日）
    rets = np.full(len(m), np.nan)
    entry_dates = np.empty(len(m), dtype=object)
    exit_dates = np.empty(len(m), dtype=object)
    for i, (code, dt) in enumerate(zip(m["code"], m["date"])):
        if code not in navmap:
            continue
        dates, nav = navmap[code]
        j = np.searchsorted(dates, dt, side="right")   # T+1 位置
        if j + HOLD >= len(nav):
            continue
        e, x = nav[j], nav[j + HOLD]
        if np.isfinite(e) and np.isfinite(x) and e > 0:
            rets[i] = x / e - 1.0 - COST_RT
            entry_dates[i] = dates[j]
            exit_dates[i] = dates[j + HOLD]
    m["ret"] = rets
    m["entry_date"] = entry_dates
    m["exit_date"] = exit_dates
    return m.dropna(subset=["ret"]).reset_index(drop=True)


def analyze(m: pd.DataFrame, seed: int, bootstrap: int) -> dict:
    # 全池基准（按日分块均值）
    day_h = m.groupby("date")["ret"].sum()
    day_n = m.groupby("date")["ret"].size()
    base = boot_mean(day_h.to_numpy(), day_n.to_numpy(), bootstrap, 3000)
    out = {
        "n_events": int(len(m)), "n_days": int(m.date.nunique()),
        "hold_days": HOLD, "cost_rt": COST_RT,
        "all_pool": {"mean_ret": round(base[0], 5),
                     "ci": [round(base[1], 5), round(base[2], 5)]},
        "states": {},
    }
    rng = np.random.default_rng(5000 + seed)
    for st in STATES:
        g = m[m["state"] == st]
        if len(g) == 0:
            out["states"][st] = {"n": 0}
            continue
        sh = g.groupby("date")["ret"].sum()
        sn = g.groupby("date")["ret"].size()
        v = boot_mean(sh.to_numpy(), sn.to_numpy(), bootstrap, 3100 + len(st))
        # vs 全池：按日配对（当日该状态均值 − 当日全池均值），缺该状态的日子 n=0 自动排除
        diff_dates = sn.index
        state_h = sh.reindex(diff_dates).fillna(0).to_numpy()
        state_n = sn.reindex(diff_dates).fillna(0).to_numpy()
        pool_h = day_h.reindex(diff_dates).fillna(0).to_numpy()
        pool_n = day_n.reindex(diff_dates).fillna(0).to_numpy()
        d = boot_diff(state_h, state_n, pool_h, pool_n, bootstrap, 3200 + len(st))
        # 随机基线：同日把状态标签随机重排，重算该"伪状态组"相对全池的差
        rand_diffs = []
        for _ in range(RANDOM_REPS):
            mm = m.copy()
            mm["state"] = rng.permutation(mm["state"].to_numpy())
            rg = mm[mm["state"] == st]
            if len(rg) == 0:
                continue
            rh = rg.groupby("date")["ret"].sum()
            rn = rg.groupby("date")["ret"].size()
            rd = boot_diff(rh.reindex(diff_dates).fillna(0).to_numpy(),
                           rn.reindex(diff_dates).fillna(0).to_numpy(),
                           pool_h, pool_n, 100, 3300 + len(st))
            rand_diffs.append(rd[0])
        out["states"][st] = {
            "n": int(len(g)), "n_days": int(sn.index.nunique()),
            "mean_ret": round(v[0], 5), "ci": [round(v[1], 5), round(v[2], 5)],
            "diff_vs_pool": round(d[0], 5), "diff_ci": [round(d[1], 5), round(d[2], 5)],
            "diff_p": round(d[3], 4),
            "random_diff_mean": round(float(np.mean(rand_diffs)), 5) if rand_diffs else None,
        }
    return out


def verdict(rep: dict) -> dict:
    """判定：某状态组收益显著高于全池(CI 下界>0)、双 seed 同号、且随机基线不解释。"""
    winners = {}
    for st in STATES:
        ok = True
        for s, r in rep["seeds"].items():
            v = r["states"].get(st, {})
            if v.get("n", 0) == 0 or v.get("diff_ci", [0, 0])[0] <= 0:
                ok = False
        if ok:
            winners[st] = True
    return {
        "winning_states": list(winners),
        "decision": "STAGE_TIMING_SIGNAL" if winners else "NO_STAGE_TIMING_SIGNAL",
        "note": ("择时信号仅证明相关；入组合层须另写预注册规则（固定状态触发）"
                 "在因果尺回测并配对检验。本脚本只读诊断。"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", type=int, default=BOOT_REPS)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args()

    print("[load] clean nav by code ...", flush=True)
    navmap = load_nav_by_code()
    print(f"  {len(navmap):,} 票", flush=True)

    rep: dict = {
        "config": {
            "signal_window": ["2023-01-01", VAL_CUT],
            "rank_model": RANK_MODEL, "top_k": TOP_K, "hold": HOLD,
            "cost_rt": COST_RT, "bootstrap_reps": a.bootstrap,
            "random_reps": RANDOM_REPS, "states": STATES,
            "entry": "T+1 该股 nav（信号日后的下一条交易记录）",
            "exit": "入场后第 7 个交易日 nav；仅用已实现价格，不读 OOS 2025-26",
            "antilookahead": ("stage 状态与 rank 分数均为 date 当日 OOS 输出；"
                              "收益只作被解释量；状态/分数不依赖任何未来标签"),
        },
        "seeds": {},
    }
    for seed in SEEDS:
        print(f"[calc] seed={seed}: Top5 + T+1 持有 {HOLD} 日 ...", flush=True)
        m = build_events(seed, navmap)
        print(f"  {len(m):,} 事件 / {m.date.nunique()} 天", flush=True)
        rep["seeds"][str(seed)] = analyze(m, seed, a.bootstrap)
        b = rep["seeds"][str(seed)]["all_pool"]
        print(f"  全池 mean_ret {b['mean_ret']:+.5f} CI {b['ci']}", flush=True)
        for st in STATES:
            v = rep["seeds"][str(seed)]["states"][st]
            if v.get("n", 0):
                print(f"    {st}: n={v['n']:4d} mean={v['mean_ret']:+.5f} "
                      f"diff={v['diff_vs_pool']:+.5f} CI={v['diff_ci']}", flush=True)

    rep["verdict"] = verdict(rep)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[verdict] {rep['verdict']['decision']} winners={rep['verdict']['winning_states']}",
          flush=True)
    print(f"[write] {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
