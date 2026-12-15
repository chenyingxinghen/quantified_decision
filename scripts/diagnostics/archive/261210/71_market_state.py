"""market 目标重构 B：滚动分位下的赚钱效应状态（预注册 H2，见 09 文档）。

文献依据：
  - alphanume《How to Classify Risk-On vs Risk-Off Days》给出状态分类器的四条性质
    （稳定性 / 覆盖度 / 预测含量 / 稳健性），并强调「状态分类不是方向预测」。
  - Equity Sector Rebalancing via ML（CORE）用**过去 2 年滚动分位**把收益二值化，
    唯一理由是让标签平稳，使不同年代的收益尺度可比。

本脚本**先只评标签自身（判据 A）**，A 全过才评可学习性（判据 B）。
不看模型、不看 IC 也能给出结论，这是与之前 Y1–Y5 那批实验的关键差别。

候选（只有两个，不做第三个）：
  Z1_pct  未来 5 日全池等权收益在**过去 500 个交易日**同序列分布中的分位 ∈ [0,1]
  Z2_bin  未来 5 日全池等权收益 > 过去 500 个交易日同序列中位数 → 1/0

产物：`_meta/market_state_probe.json`
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config import pipeline as cfg

HORIZON = 5
ROLL = 500              # 过去 500 个交易日 ≈ 2 年
MIN_PERIODS = 250
BLOCK = 20              # fwd5 重叠 5 日 ⇒ 用 20 日分块自助
REPS = 10000
VAL_START, VAL_END = "2023-01-01", "2024-10-08"
TRAIN_END = "2022-12-31"


def load_series() -> pd.DataFrame:
    d = pd.read_parquet(cfg.CLEAN_DIR / "market_daily.parquet",
                        columns=["date", "mkt_ret_ew"],
                        filters=[("date", "<=", cfg.SPLIT["val_end"])])
    d["date"] = d["date"].astype(str)
    d = d.sort_values("date").reset_index(drop=True)
    r = d["mkt_ret_ew"].to_numpy(float)
    # 未来 5 日复利
    fwd = np.full(len(r), np.nan)
    for h in range(1, HORIZON + 1):
        nxt = np.r_[r[h:], np.full(h, np.nan)]
        fwd = nxt if h == 1 else (1 + fwd) * (1 + nxt) - 1
    # 当期 5 日复利（状态定义用）
    cur = pd.Series(r, index=d.index).rolling(HORIZON).apply(lambda x: np.prod(1 + x) - 1,
                                                             raw=True).to_numpy()
    d["fwd5"] = fwd
    d["cur5"] = cur
    s = pd.Series(d["fwd5"].to_numpy(), index=d.index)
    # 过去 ROLL 日（含当日）的滚动分位与中位数 —— 只用 t 及以前，不看未来
    d["fwd5_pct"] = s.rolling(ROLL, min_periods=MIN_PERIODS).apply(
        lambda x: rankdata(x)[-1] / len(x), raw=True)
    d["fwd5_med"] = s.rolling(ROLL, min_periods=MIN_PERIODS).median()
    c = pd.Series(d["cur5"].to_numpy(), index=d.index)
    d["cur5_med"] = c.rolling(ROLL, min_periods=MIN_PERIODS).median()
    return d


def run_length(state: np.ndarray) -> dict:
    s = np.asarray(state, int)
    s = s[~np.isnan(s)]
    if len(s) == 0:
        return {"mean_run": 0.0, "n_runs": 0}
    change = np.r_[True, s[1:] != s[:-1]]
    idx = np.flatnonzero(change)
    lens = np.diff(np.r_[idx, len(s)])
    return {"mean_run": float(lens.mean()), "n_runs": int(len(lens))}


def block_bootstrap_diff(a: np.ndarray, b: np.ndarray, block: int = BLOCK,
                         reps: int = REPS, seed: int = 42) -> dict:
    """两组均值差的块自助。两组共用同一条时间轴，按块联合重采样。"""
    rng = np.random.default_rng(seed)
    n = len(a)
    starts = np.arange(0, n, block)
    nb = len(starts)
    diffs = np.empty(reps)
    for i in range(reps):
        pick = rng.choice(nb, size=nb, replace=True)
        idx = np.concatenate([np.arange(starts[j], min(starts[j] + block, n)) for j in pick])
        aa, bb = a[idx], b[idx]
        sa, sb = aa[np.isfinite(aa)], bb[np.isfinite(bb)]
        diffs[i] = (sa.mean() if len(sa) else np.nan) - (sb.mean() if len(sb) else np.nan)
    diffs = diffs[np.isfinite(diffs)]
    return {"diff": float(np.nanmean(a) - np.nanmean(b)),
            "ci_lo": float(np.quantile(diffs, 0.025)),
            "ci_hi": float(np.quantile(diffs, 0.975))}


def gate_a(panel: pd.DataFrame) -> dict:
    """判据 A：只评标签自身的可用性，不碰任何模型。

    两个不同的量必须分清（首次实现把 A3 写成了对标签自身的条件均值，属实现 bug，
    见 09 文档 §6 勘误）：
      标签   Z2 = 未来 5 日收益 > 过去 500 日中位数   → 评 A1 平衡度、A2 持续性
      状态   st = 过去 5 日收益 > 过去 500 日中位数   → 评 A3 预测含量、A4 稳健性
    A3 必须用**因果状态**给未来分组；用标签给标签分组是同义反复。
    """
    ok = panel.dropna(subset=["fwd5", "fwd5_med", "cur5_med"]).reset_index(drop=True)
    z2 = (ok["fwd5"] > ok["fwd5_med"]).astype(int)
    minority = float(min(z2.mean(), 1 - z2.mean()))
    rl_label = run_length(z2.to_numpy())                 # 标签的持续性
    st = (ok["cur5"] > ok["cur5_med"]).astype(int).to_numpy()
    rl_state = run_length(st)                            # 状态本身的持续性

    # A3：因果状态 → 未来收益。state 只用 t 及以前，fwd5 是 t→t+5。
    full = ok["fwd5"].to_numpy(float)
    stat = block_bootstrap_diff(np.where(st == 1, full, np.nan),
                                np.where(st == 0, full, np.nan))
    s1 = float(np.nanmean(np.where(st == 1, full, np.nan)))
    s0 = float(np.nanmean(np.where(st == 0, full, np.nan)))

    # A4：状态阈值在滚动中位数 ±5 分位点内变动，符号是否稳定
    signs = []
    for dq in (-0.05, 0.0, 0.05):
        zz = (ok["fwd5_pct"] > 0.5 + dq).astype(int)     # 占位对照（下同）
        sd = (ok["cur5"].rank(pct=True) > 0.5 + dq).astype(int).to_numpy()
        if len(np.unique(sd)) < 2:
            signs.append(None)
            continue
        signs.append(float(np.nanmean(full[sd == 1]) - np.nanmean(full[sd == 0])))
    robust = all(s is not None and np.sign(s) == np.sign(stat["diff"]) for s in signs)

    gates = {
        # A1 勘误（09 文档 §5）：原写「少数类 ∈ [15%,45%]」在逻辑上排除了平衡标签，
        # 真实意图是排除 95/5 退化标签 → 改为「最大类占比 ≤ 85%」。
        "A1_max_class_le_85pct": bool(1 - minority <= 0.85),
        "A2_mean_run_ge_5": bool(rl_label["mean_run"] >= 5.0),
        "A3_state_diff_ci_lo_gt_0": bool(stat["ci_lo"] > 0),
        "A4_robust_pm5pct": bool(robust),
    }
    return {"n": int(len(ok)), "minority_share": minority,
            "run_label": rl_label, "run_state": rl_state,
            "state1_fwd5": s1, "state0_fwd5": s0,
            "diff": stat, "robust_signs": signs, "gates": gates,
            "all_pass": all(gates.values())}


def gate_b(panel: pd.DataFrame) -> dict:
    """可学习性：现有 19 列特征能不能预测 Z1/Z2。val 单次。

    注意：面板必须从 `market_panel_dev.parquet` join 进来，
    不能只用 `market_daily.parquet` 的 mkt_ret_ew（那只够算标签）。
    """
    import lightgbm as lgb
    from sklearn.linear_model import Ridge

    mk = pd.read_parquet(cfg.MARKET_FEATURE_PANEL)
    mk["date"] = mk["date"].astype(str)
    feats = [c for c in mk.columns if c != "date"]
    d = panel.merge(mk, on="date", how="left").dropna(subset=["fwd5_pct"]).reset_index(drop=True)
    tr = d["date"] <= TRAIN_END
    va = (d["date"] >= VAL_START) & (d["date"] <= VAL_END)
    med = d.loc[tr, feats].median()
    Xtr = d.loc[tr, feats].fillna(med).to_numpy(np.float32)
    Xva = d.loc[va, feats].fillna(med).to_numpy(np.float32)
    out = {}
    for name, y in (("Z1_pct", d["fwd5_pct"].to_numpy(float)),
                    ("Z2_bin", (d["fwd5"] > d["fwd5_med"]).astype(float).to_numpy())):
        ytr, yva = y[tr.to_numpy()], y[va.to_numpy()]
        for mk, model in (("ridge", Ridge(alpha=10.0)),
                          ("gbdt", lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03,
                                                     num_leaves=7, min_child_samples=50,
                                                     subsample=0.8, subsample_freq=1,
                                                     random_state=7, n_jobs=8, verbose=-1))):
            model.fit(Xtr, ytr)
            p = model.predict(Xva)
            ic = float(spearmanr(p, yva).statistic)
            # 逐日 IC 在这里退化为单点 → 用 20 日分块的 IC 序列自助刻画稳定性
            ic_blocks = []
            for i in range(0, len(p), BLOCK):
                sl = slice(i, min(i + BLOCK, len(p)))
                if len(p[sl]) > 5:
                    ic_blocks.append(spearmanr(p[sl], yva[sl]).statistic)
            ic_blocks = np.asarray([x for x in ic_blocks if np.isfinite(x)], float)
            rng = np.random.default_rng(42)
            boots = np.array([ic_blocks[rng.integers(0, len(ic_blocks), len(ic_blocks))].mean()
                              for _ in range(2000)]) if len(ic_blocks) else np.array([np.nan])
            out[f"{name}_{mk}"] = {
                "val_ic": ic,
                "block_ic_mean": float(ic_blocks.mean()) if len(ic_blocks) else None,
                "ci_lo": float(np.nanquantile(boots, 0.025)),
                "ci_hi": float(np.nanquantile(boots, 0.975)),
                "gate_ci_lo_gt_0": bool(np.nanquantile(boots, 0.025) > 0),
            }
    return out


def main() -> None:
    panel = load_series()
    a = gate_a(panel)
    out = {"spec": "market 赚钱效应状态（预注册 H2，09 文档）",
           "split": [f"train<={TRAIN_END}", f"val={VAL_START}..{VAL_END}"],
           "roll_window": ROLL, "horizon": HORIZON,
           "gate_a_label_quality": a}
    print("=== 判据 A：标签/状态自身可用性 ===")
    print(f"样本 {a['n']} 天  标签少数类 {a['minority_share']:.1%}  "
          f"标签平均持续 {a['run_label']['mean_run']:.1f} 日 / {a['run_label']['n_runs']} 段  "
          f"状态平均持续 {a['run_state']['mean_run']:.1f} 日")
    print(f"因果状态=1 的 fwd5 {a['state1_fwd5']*100:+.3f}%  =0 {a['state0_fwd5']*100:+.3f}%  "
          f"差 {a['diff']['diff']*100:+.3f}pp  "
          f"块CI [{a['diff']['ci_lo']*100:+.3f}, {a['diff']['ci_hi']*100:+.3f}]pp")
    print(f"±5 分位点符号：{[None if s is None else round(s*100,3) for s in a['robust_signs']]}")
    print(f"判据 A：{a['gates']}  →  {'全过' if a['all_pass'] else '未全过'}")

    if a["all_pass"]:
        b = gate_b(panel)
        out["gate_b_learnability"] = b
        print("\n=== 判据 B：可学习性（val 单次）===")
        for k, v in b.items():
            print(f"  {k:16s} val_ic {v['val_ic']:+.4f}  块CI "
                  f"[{v['ci_lo']:+.4f}, {v['ci_hi']:+.4f}]  "
                  f"{'过' if v['gate_ci_lo_gt_0'] else '不过'}")
        passed = any(v["gate_ci_lo_gt_0"] for v in b.values())
        out["verdict"] = ("H2成立（状态可分且可学）" if passed
                          else "H2部分成立：状态可分但现有特征不足")
        out["action"] = ("market 可进入阶段 C 门禁" if passed
                         else "转 04 外部源（M1 估值 / M2 利率）扩容特征后重测")
    else:
        out["verdict"] = "H2否证：赚钱效应状态在日频上不存在可分的两态"
        out["action"] = "market 维持 BLOCKED；语义迁移为 rank 的日期级状态特征（日志 53）"

    p = cfg.META_DIR / "market_state_probe.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\n结论：{out['verdict']}")
    print(f"[saved] {p}")


if __name__ == "__main__":
    main()
