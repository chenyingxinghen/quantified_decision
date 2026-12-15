"""stage v2-causal 的 §6.3 / §6.4 评估（训练产物读取侧）。

前置：`scripts/models/train_stage_keypoint_causal.py` 已跑完，`artifacts/models/stage_keypoint_causal/`
下有 `model.pt` / `val_logp.npy` / `val_index.parquet`。

三项检验（`docs/design/03_关键点趋势标签设计.md`）：
- §6.3 回撤识别：`L=N 且 S=D 且 L段方向=上升`（回撤）与 `L=D 且 S=D`（真反转）两组的
  后续 20 日收益分布应显著不同；若相同，跨尺度组合没有信息。
- §6.3 方向项必要性：`L=N 且 S=D` 在「大段上升」与「大段下降」两子格的后续收益应显著不同；
  若无差异，`L段方向` 这一维白加（§3.3）。
- §6.4 用途有效性：`P_L(U)` 十分位的 `P(energy>0)` 须单调递增，Spearman ≥ +0.03，
  Top5 事件收益 ≥ 随机基线。**这是唯一能判死活的检验**（形态准 ≠ 赚钱）。

用法：
    python scripts/diagnostics/64_keypoint_causal_eval.py
    python scripts/diagnostics/64_keypoint_causal_eval.py --seed-dir <path>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import labels as lb  # noqa: E402
from config import pipeline as cfg  # noqa: E402

ART = cfg.ROOT / "artifacts" / "models" / "stage_keypoint_causal"
OUT = cfg.META_DIR / "stage_keypoint_causal_eval.json"
FWD = 20
RANDOM_RET = 0.0475          # 01/02 里沿用的随机抽样事件收益基线


def latest_dirs() -> list[Path]:
    if not ART.exists():
        raise SystemExit(f"没有训练产物 {ART}")
    ds = sorted([d for d in ART.iterdir() if (d / "val_logp.npy").exists()],
                key=lambda p: p.stat().st_mtime)
    if not ds:
        raise SystemExit(f"{ART} 下没有 val_logp.npy")
    return ds


def load_pred(d: Path) -> tuple[pd.DataFrame, np.ndarray]:
    idx = pd.read_parquet(d / "val_index.parquet")
    logp = np.load(d / "val_logp.npy").astype(np.float32)
    if len(idx) != len(logp):
        raise SystemExit(f"{d} 索引 {len(idx)} 与预测 {len(logp)} 不一致")
    return idx, logp


def add_probs(idx: pd.DataFrame, logp: np.ndarray) -> pd.DataFrame:
    n = len(lb.KEYPOINT_CLASSES)
    out = idx.copy()
    for i, s in enumerate(lb.KEYPOINT_SCALES):
        p = np.exp(logp[:, i * n:(i + 1) * n])
        out[f"p{s}_U"] = p[:, 1].astype(np.float32)
        out[f"p{s}_D"] = p[:, 2].astype(np.float32)
        out[f"a{s}"] = p.argmax(axis=1).astype(np.int8)
    return out


def load_energy(years=(2023, 2024)) -> pd.DataFrame:
    frames = []
    for y in years:
        p = cfg.SAMPLES_DIR / f"stage_panel_{y}.parquet"
        if p.exists():
            frames.append(pd.read_parquet(p, columns=["date", "code", "energy_label",
                                                      "event_observed"]))
    if not frames:
        raise SystemExit("缺少 stage_panel 年度面板（energy_label 来源）")
    return pd.concat(frames, ignore_index=True)


def load_fwd(years=(2023, 2024), horizon: int = FWD) -> pd.DataFrame:
    """按 code 分组算 nav 的前瞻 horizon 日收益（含跨年，故多读一年）。"""
    frames = []
    for y in years:
        p = cfg.CLEAN_DIR / f"daily_{y}.parquet"
        if p.exists():
            frames.append(pd.read_parquet(p, columns=["code", "date", "nav"]))
    df = pd.concat(frames, ignore_index=True).drop_duplicates(["code", "date"])
    df = df.sort_values(["code", "date"])
    g = df.groupby("code", sort=False)["nav"]
    df[f"fwd{FWD}"] = g.shift(-horizon) / df["nav"] - 1.0
    return df[["code", "date", f"fwd{FWD}"]]


def ldir_series(df: pd.DataFrame, span: int = 40) -> np.ndarray:
    """L 段方向 = sign(nav[t] / nav[t-40] − 1)，即 §7 的 `dir_L` 因果版本。

    **不用「最近一次 L 事件」递推**：那需要模型能输出 U/D，而 argmax 在 90% N 的
    稀疏任务上恒为 N（实测），方向会全是 0。`dir_L` 是纯价格量，实盘当天可算，
    且和标签侧的「大段方向」语义一致，两边可比（§3.3）。
    """
    out = np.full(len(df), 0, dtype=np.int8)
    for _, g in df.groupby("code", sort=False):
        nav = g["nav"].to_numpy(dtype=float) if "nav" in g else None
        pos = g.index.to_numpy()
        if nav is None or len(nav) <= span:
            continue
        prev = np.concatenate([np.full(span, np.nan), nav[:-span]])
        d = nav / prev - 1.0
        out[pos] = np.where(~np.isfinite(d), 0, np.where(d > 0, 1, np.where(d < 0, 2, 0))).astype(np.int8)
    return out


def load_nav(years=(2022, 2023, 2024)) -> pd.DataFrame:
    frames = []
    for y in years:
        p = cfg.CLEAN_DIR / f"daily_{y}.parquet"
        if p.exists():
            frames.append(pd.read_parquet(p, columns=["code", "date", "nav"]))
    df = pd.concat(frames, ignore_index=True).drop_duplicates(["code", "date"])
    return df.sort_values(["code", "date"]).reset_index(drop=True)


def load_true_codes(years=(2023, 2024)) -> pd.DataFrame:
    """val 的真值 argmax 标签（真值侧 §6.3 对照）。"""
    frames = []
    for y in years:
        p = cfg.LABELS_DIR / "keypoint_causal" / f"keypoint_val_{y}.parquet"
        if p.exists():
            frames.append(pd.read_parquet(p, columns=["code", "date", "cS", "cM", "cL"]))
    if frames:
        return pd.concat(frames, ignore_index=True)
    fs = sorted((cfg.LABELS_DIR / "keypoint_causal").glob("keypoint_val_batch*.parquet"))
    if not fs:
        raise SystemExit("缺少 val 面板")
    return pd.concat([pd.read_parquet(f, columns=["code", "date", "cS", "cM", "cL"])
                      for f in fs], ignore_index=True)


def mann_whitney(a: np.ndarray, b: np.ndarray) -> dict:
    from scipy.stats import mannwhitneyu
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 30 or len(b) < 30:
        return {"n_a": int(len(a)), "n_b": int(len(b)), "p": None, "note": "样本不足"}
    u, p = mannwhitneyu(a, b, alternative="two-sided")
    return {"n_a": int(len(a)), "n_b": int(len(b)),
            "mean_a": round(float(a.mean()), 5), "mean_b": round(float(b.mean()), 5),
            "median_a": round(float(np.median(a)), 5), "median_b": round(float(np.median(b)), 5),
            "p": float(f"{p:.3g}"), "significant_5pct": bool(p < 0.05)}


def clustered_diff(df: pd.DataFrame, mask_a: pd.Series, mask_b: pd.Series, col: str,
                   n_boot: int = 2000, seed: int = 0) -> dict:
    """按**票**聚类的两组差异检验。

    为什么不能用行级 Mann-Whitney 当主 p 值：同一只票的 `fwd20` 在相邻交易日高度重叠
    （窗口互相遮盖），且同票内本来就强序列相关。把 3.8 万个重叠行当独立样本，p 值会
    虚高好几个数量级（实测行级 p=2.6e-129，聚类后仍显著但没有那个量级）。

    做法：先按票求两组均值，得到配对样本 (mean_a_i, mean_b_i)，再对「均值差」做
    **符号翻转置换检验**（票内配对，票间独立），并给 bootstrap 95% CI。
    p 值口径与行级一样是双侧。
    """
    a = df.loc[mask_a, ["code", col]].dropna()
    b = df.loc[mask_b, ["code", col]].dropna()
    if len(a) < 30 or len(b) < 30:
        return {"n_a": int(len(a)), "n_b": int(len(b)), "p": None, "note": "样本不足"}
    ga = a.groupby("code")[col].agg(["mean", "size"])
    gb = b.groupby("code")[col].agg(["mean", "size"])
    # 只保留两组都出现的票（配对），单边票无法做配对符号翻转
    common = ga.index.intersection(gb.index)
    if len(common) < 30:
        return {"n_a": int(len(a)), "n_b": int(len(b)), "p": None,
                "note": f"配对票不足（{len(common)}）"}
    d = (ga.loc[common, "mean"] - gb.loc[common, "mean"]).to_numpy(dtype=float)
    obs = float(d.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_boot, len(d)))
    null = (signs * d).mean(axis=1)
    p = float((np.abs(null) >= abs(obs)).mean())
    boot = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "n_a": int(len(a)), "n_b": int(len(b)), "n_stocks_paired": int(len(common)),
        "mean_a": round(float(a[col].mean()), 5), "mean_b": round(float(b[col].mean()), 5),
        "cluster_mean_diff": round(obs, 6),
        "ci95": [round(float(lo), 6), round(float(hi), 6)],
        "p": float(f"{p:.3g}"), "significant_5pct": bool(p < 0.05),
        "test": "按票配对 + 符号翻转置换（2000 次）；行级 p 仅作参考",
    }


def eval_pullback(df: pd.DataFrame) -> dict:
    """§6.3 跨尺度结构：标签侧（结构是否成立）+ 预测侧（模型是否学到）。

    标签侧用真值 `cS/cL`；预测侧不能用 argmax（恒为 N），改用概率分位：
        回撤候选   = pS_D 前 10% 且 pL_D 后 50%（模型认为短尺度有下行、长尺度没有）
        真反转候选 = pS_D 前 10% 且 pL_D 前 10%
    """
    f = f"fwd{FWD}"
    out: dict = {}

    # --- 标签侧 ---
    pull_t = (df.cL == 0) & (df.cS == 2) & (df.ldir == 1)
    cont_t = (df.cL == 0) & (df.cS == 2) & (df.ldir == 2)
    rev_t = (df.cL == 2) & (df.cS == 2)
    out["truth"] = {
        "pullback_vs_real_reversal": clustered_diff(df, pull_t, rev_t, f),
        "dir_necessity_bull_vs_bear": clustered_diff(df, pull_t, cont_t, f),
        "rowwise_reference": {
            "pullback_vs_real_reversal": mann_whitney(df.loc[pull_t, f].to_numpy(),
                                                      df.loc[rev_t, f].to_numpy()),
            "dir_necessity_bull_vs_bear": mann_whitney(df.loc[pull_t, f].to_numpy(),
                                                       df.loc[cont_t, f].to_numpy()),
            "note": "行级口径（重叠样本当独立）仅供与旧报告对齐，不作判据",
        },
        "counts": {"pullback": int(pull_t.sum()), "continue_down": int(cont_t.sum()),
                   "real_reversal": int(rev_t.sum())},
    }
    out["pass_reversal_truth"] = bool(out["truth"]["pullback_vs_real_reversal"].get("significant_5pct"))
    out["pass_dir_truth"] = bool(out["truth"]["dir_necessity_bull_vs_bear"].get("significant_5pct"))

    # --- 预测侧（分位口径）---
    q_sd = df["pS_D"].quantile(0.90)
    q_ld_lo = df["pL_D"].quantile(0.50)
    q_ld_hi = df["pL_D"].quantile(0.90)
    pull_p = (df.pS_D >= q_sd) & (df.pL_D < q_ld_lo)
    rev_p = (df.pS_D >= q_sd) & (df.pL_D >= q_ld_hi)
    out["pred"] = {
        "pullback_vs_real_reversal": clustered_diff(df, pull_p, rev_p, f),
        "rowwise_reference": mann_whitney(df.loc[pull_p, f].to_numpy(),
                                          df.loc[rev_p, f].to_numpy()),
        "counts": {"pullback": int(pull_p.sum()), "real_reversal": int(rev_p.sum())},
        "rule": "pullback = pS_D≥q90 & pL_D<q50；real_reversal = pS_D≥q90 & pL_D≥q90",
    }
    out["pass_reversal_pred"] = bool(out["pred"]["pullback_vs_real_reversal"].get("significant_5pct"))
    out["criterion"] = ("两组 fwd20 分布须显著不同（p<0.05）；标签侧证明结构成立，"
                        "预测侧证明模型学到")
    return out


def eval_energy(df: pd.DataFrame) -> dict:
    """§6.4 用途有效性。

    **主口径用 fwd20 而非 energy**：energy_label 只在事件样本上有值（实测覆盖 19.4%），
    在它上面做十分位等于在事件子集里排序，会丢掉「绝大多数日子不该入场」这一半信息。
    fwd20 全样本可得，直接对应「此刻买入持有 20 日赚不赚」。energy 口径作为辅助保留。

    **基线必须同量纲**：早先版本把 `fwd20 Top5%` 与 `RANDOM_RET=0.0475` 比，后者是
    `(r/hold_days)·path_eff` 的**事件收益净值**（round-trip 成本后），和「买入后持有 20 日
    的原始收益」不是一个东西，比较无意义。这里改用同期全样本 fwd20 均值作基线
    （即「随机买一只、持有 20 日」的期望），并把旧口径保留在报告里备查。
    """
    from scipy.stats import spearmanr
    out: dict = {}
    d = df[np.isfinite(df[f"fwd{FWD}"].to_numpy())].copy()
    out["n_fwd"] = int(len(d))
    if len(d) < 1000:
        return {"note": "样本不足", "pass": False}

    p = d["pL_U"].to_numpy()
    fwd = d[f"fwd{FWD}"].to_numpy()

    # 主口径：fwd20
    rho_f, pf = spearmanr(p, fwd)
    dec = pd.qcut(pd.Series(p), 10, labels=False, duplicates="drop")
    g = pd.DataFrame({"dec": dec, "fwd": fwd}).groupby("dec").agg(
        n=("fwd", "size"), fwd_mean=("fwd", "mean"), fwd_pos_rate=("fwd", lambda x: float((x > 0).mean())))
    seq = g["fwd_mean"].to_numpy()
    out["fwd_spearman_rho"] = round(float(rho_f), 4)
    out["fwd_spearman_p"] = float(f"{pf:.3g}")
    out["fwd_deciles"] = {int(k): {kk: round(float(vv), 5) for kk, vv in v.items()}
                          for k, v in g.to_dict("index").items()}
    out["fwd_monotone_inc"] = bool((np.diff(seq) >= -0.001).all())
    top = d.nlargest(max(100, int(len(d) * 0.05)), "pL_U")
    out["fwd_top5pct_mean"] = round(float(top[f"fwd{FWD}"].mean()), 5)
    out["fwd_all_mean"] = round(float(fwd.mean()), 5)
    # 同量纲基线：同期全样本 fwd20 均值（= 随机买入持有 20 日的期望）
    out["baseline_same_unit"] = out["fwd_all_mean"]
    out["top5pct_vs_all"] = round(out["fwd_top5pct_mean"] / out["fwd_all_mean"], 2) \
        if out["fwd_all_mean"] else None
    out["legacy_baseline_incomparable"] = {
        "value": RANDOM_RET,
        "why": "事件收益净值（(r/hold_days)·path_eff，扣 round-trip），与 fwd20 原始收益不同量纲",
    }

    # U 形检验：两端 vs 中间十分位（按票聚类，避免重叠样本当独立）
    lo_q, hi_q = dec == dec.min(), dec == dec.max()
    mid_q = dec.isin([4, 5])
    d = d.assign(_lo=lo_q.to_numpy(), _hi=hi_q.to_numpy(), _mid=mid_q.to_numpy())
    out["u_shape"] = {
        "hi_vs_mid": clustered_diff(d, d._hi, d._mid, f"fwd{FWD}"),
        "lo_vs_mid": clustered_diff(d, d._lo, d._mid, f"fwd{FWD}"),
        "note": "十分位曲线若两端都高于中间即为 U 形；注意 lo 组是「模型认为最不像低点」的日子",
    }

    # 辅助口径：energy（仅事件子集）
    ok = np.isfinite(d["energy_label"].to_numpy())
    if ok.sum() > 1000:
        de = d[ok]
        en = de["energy_label"].to_numpy()
        pe = de["pL_U"].to_numpy()
        rho_e, pev = spearmanr(pe, en)
        ge = pd.DataFrame({"dec": pd.qcut(pd.Series(pe), 5, labels=False, duplicates="drop"),
                           "pos": (en > 0).astype(float)}).groupby("dec")["pos"].mean()
        out["energy_spearman_rho"] = round(float(rho_e), 4)
        out["energy_n"] = int(ok.sum())
        out["energy_quintile_pos"] = [round(float(v), 4) for v in ge.to_numpy()]
    out["criterion"] = (f"pL_U 十分位 fwd20 均值单调递增；Spearman ≥ +0.03；"
                        f"Top5% fwd20 ≥ 同期全样本均值（同量纲基线）")
    out["pass_monotone"] = bool(out["fwd_monotone_inc"])
    out["pass_spearman"] = bool(rho_f >= 0.03)
    out["pass_abs"] = bool(out["fwd_top5pct_mean"] >= out["baseline_same_unit"])
    out["pass"] = bool(out["pass_monotone"] and out["pass_spearman"] and out["pass_abs"])
    return out


def eval_cross_scale_corr(df: pd.DataFrame) -> dict:
    """§6.3 粗尺度冗余：三尺度「事件概率」的逐日相关须 < 0.9。"""
    ev = {s: df[f"p{s}_U"] + df[f"p{s}_D"] for s in lb.KEYPOINT_SCALES}
    corr = {}
    for i, a in enumerate(lb.KEYPOINT_SCALES):
        for b in lb.KEYPOINT_SCALES[i + 1:]:
            corr[f"{a}_{b}"] = round(float(np.corrcoef(ev[a], ev[b])[0, 1]), 4)
    return {"corr": corr, "gate": 0.9,
            "pass": all(v < 0.9 for v in corr.values())}


def eval_consistency_pred(df: pd.DataFrame) -> dict:
    """§6.3 粗尺度冗余的**预测侧**：模型判为 `L=D` 的日子，小尺度是否也判 `S=D`。

    **不能用 argmax**：N 占 96%，`aL` 恒为 N（实测 argmax_pred_nonN_rate=0.0），
    该字段在训练脚本里恒为 `null`。改用概率分位：`pL_D ≥ q90` 视为「L 尺度有下行」。
    真值侧对照 `P(cS=D | cL=D)` 由 `consistency_true` 给出。
    """
    q = df["pL_D"].quantile(0.90)
    m = df.pL_D >= q
    if not m.any():
        return {"n": 0, "pass": False, "note": "无候选"}
    q_s = df["pS_D"].quantile(0.90)
    share = float((df.loc[m, "pS_D"] >= q_s).mean())
    return {"n": int(m.sum()), "rule": "pL_D ≥ q90",
            "pS_D_also_top10pct": round(share, 4),
            "truth_reference": 0.9123,
            "note": "描述项，不设门禁：预测侧分位口径天然比真值侧（cS/cL argmax）松，"
                    "只用于判断「模型判 L 下行时小尺度是否同向」，与 0.9123 比大小无判据意义"}


def eval_recall_sensitivity(df: pd.DataFrame, logp: np.ndarray,
                           base_tol: dict[str, int]) -> dict:
    """§6.2 recall 对**匹配容差**的敏感性（判据口径复核，不改门禁）。

    门禁的容差取 `max(5, r_k)`，其中 5 来自「S 尺度 zigzag 确认延迟 2–5 日」（03 §12.3）。
    但确认延迟随尺度放大：T=40 的 L 尺度不该和 T=10 用同一个 5 日容差。本表把匹配容差
    从 5 扫到 20，用于区分「模型没学到 L 事件」与「容差比 L 的确认延迟还小」。
    非极大抑制半径固定为 `base_tol`（只动匹配窗口，不动提名口径）。
    """
    from scripts.models.train_stage_keypoint import topk_nms, matched_recall_precision
    n_cls = len(lb.KEYPOINT_CLASSES)
    out: dict = {}
    for i, s in enumerate(lb.KEYPOINT_SCALES):
        p = np.exp(logp[:, i * n_cls:(i + 1) * n_cls])
        rec = {}
        for cls, name in ((1, "U"), (2, "D")):
            t = np.flatnonzero(df[f"c{s}"].to_numpy() == cls)
            pred = topk_nms(p[:, cls], len(t), base_tol[s])
            row = {}
            for tol in (5, 10, 15, 20):
                rc, pr = matched_recall_precision(t, pred, tol)
                row[f"tol{tol}"] = round(rc, 4)
            rec[name] = {"n_true": int(len(t)), "recall_by_tol": row}
        out[s] = rec
    out["base_tol"] = dict(base_tol)
    out["criterion"] = "仅用于解释门禁结果，不替代 §6.2 的 tol=max(5,r) 口径"
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-dir", nargs="*", default=None, dest="seed_dir")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()

    dirs = [Path(p) for p in a.seed_dir] if a.seed_dir else latest_dirs()[-2:]
    print(f"[artifact] {len(dirs)} 个: {[d.name for d in dirs]}")
    en = load_energy()
    fw = load_fwd()
    nav = load_nav()
    tru = load_true_codes()
    print(f"[labels] energy {len(en):,} 行, fwd{FWD} {len(fw):,} 行, nav {len(nav):,} 行, "
          f"真值标签 {len(tru):,} 行")

    report: dict = {"horizon": FWD, "seeds": {}}
    for d in dirs:
        idx, logp = load_pred(d)
        df = add_probs(idx, logp)
        df = (df.merge(en, on=["code", "date"], how="left")
                .merge(fw, on=["code", "date"], how="left")
                .merge(nav, on=["code", "date"], how="left")
                .merge(tru, on=["code", "date"], how="left"))
        df = df.sort_values(["code", "date"]).reset_index(drop=True)
        df["ldir"] = ldir_series(df)
        print(f"\n[{d.name}] {len(df):,} 行, energy {df['energy_label'].notna().mean():.3f}, "
              f"fwd{FWD} {df[f'fwd{FWD}'].notna().mean():.3f}, 真值标签 {df['cL'].notna().mean():.3f}")

        cs = eval_cross_scale_corr(df)
        con = eval_consistency_pred(df)
        rsen = eval_recall_sensitivity(df, logp, {s: max(5, lb.SCALE_T[s] // 10)
                                                 for s in lb.KEYPOINT_SCALES})
        pb = eval_pullback(df)
        enr = eval_energy(df)
        print(f"  §6.3 粗尺度冗余 {cs['corr']} → {'PASS' if cs['pass'] else 'FAIL'}")
        print(f"  §6.3 预测侧一致性 P(pS_D top10 | pL_D top10) = {con['pS_D_also_top10pct']} "
              f"(n={con['n']:,}，真值侧对照 0.9123，描述项)")
        print("  §6.2 recall 容差敏感性: " + " | ".join(
            f"{s} {k} " + "/".join(f"{v}" for v in rsen[s][k]["recall_by_tol"].values())
            for s in lb.KEYPOINT_SCALES for k in ("U", "D")) + "  (tol 5/10/15/20)")
        t = pb["truth"]
        tr_ = t["pullback_vs_real_reversal"]
        print(f"  §6.3 回撤 vs 真反转 [真值] p={tr_.get('p')} Δ={tr_.get('cluster_mean_diff')} "
              f"CI95={tr_.get('ci95')} ({t['counts']['pullback']:,} vs "
              f"{t['counts']['real_reversal']:,} 行, {tr_.get('n_stocks_paired')} 票配对) "
              f"→ {'PASS' if pb['pass_reversal_truth'] else 'FAIL'}")
        dn = t["dir_necessity_bull_vs_bear"]
        print(f"  §6.3 方向项必要性 [真值] p={dn.get('p')} Δ={dn.get('cluster_mean_diff')} "
              f"CI95={dn.get('ci95')} → {'PASS' if pb['pass_dir_truth'] else 'FAIL'}")
        pr = pb["pred"]
        pr_ = pr["pullback_vs_real_reversal"]
        print(f"  §6.3 回撤 vs 真反转 [预测] p={pr_.get('p')} Δ={pr_.get('cluster_mean_diff')} "
              f"CI95={pr_.get('ci95')} ({pr['counts']['pullback']:,} vs "
              f"{pr['counts']['real_reversal']:,}) "
              f"→ {'PASS' if pb['pass_reversal_pred'] else 'FAIL'}")
        if "fwd_spearman_rho" in enr:
            print(f"  §6.4 fwd20 Spearman {enr['fwd_spearman_rho']} 单调 {enr['fwd_monotone_inc']} "
                  f"Top5% {enr['fwd_top5pct_mean']} vs 全样本 {enr['baseline_same_unit']} "
                  f"({enr['top5pct_vs_all']}x) → {'PASS' if enr.get('pass') else 'FAIL'}")
            dd = enr["fwd_deciles"]
            print("       十分位 fwd20 均值: " +
                  " ".join(f"{dd[k]['fwd_mean']:+.4f}" for k in sorted(dd)))
            u = enr.get("u_shape", {})
            if u:
                print(f"       U 形检验 hi-mid Δ={u['hi_vs_mid'].get('cluster_mean_diff')} "
                      f"p={u['hi_vs_mid'].get('p')} | lo-mid "
                      f"Δ={u['lo_vs_mid'].get('cluster_mean_diff')} p={u['lo_vs_mid'].get('p')}")
            if "energy_quintile_pos" in enr:
                print(f"       energy 五分位 P(>0): {enr['energy_quintile_pos']}")
        report["seeds"][d.name] = {"cross_scale": cs, "consistency_pred": con,
                                   "recall_sensitivity": rsen,
                                   "pullback": pb, "energy": enr,
                                   "rows": int(len(df))}

    verdict = {
        "gate_6_3": all(v["cross_scale"]["pass"] and v["pullback"]["pass_reversal_truth"]
                        and v["pullback"]["pass_reversal_pred"] for v in report["seeds"].values()),
        "gate_6_4": all(v["energy"].get("pass") for v in report["seeds"].values()),
    }
    verdict["conclusion"] = (
        "6.4 通过 → 可作为准入过滤进组合层；" if verdict["gate_6_4"] else
        "6.4 未通过 → 按 03 §6.4 定为诊断项，不进组合层门控（与 02 §3.4 一致）")
    verdict["gate_6_3_direction"] = all(v["pullback"]["pass_dir_truth"]
                                        for v in report["seeds"].values())
    report["verdict"] = verdict
    Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[结论] §6.3 {'PASS' if verdict['gate_6_3'] else 'FAIL'} · "
          f"§6.4 {'PASS' if verdict['gate_6_4'] else 'FAIL'}")
    print(f"  {verdict['conclusion']}")
    print(f"[write] {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
