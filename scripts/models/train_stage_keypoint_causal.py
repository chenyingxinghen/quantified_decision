"""stage v2（关键点趋势标签）训练与 §6.2 / §6.3 评估。

口径（`docs/design/03_关键点趋势标签设计.md`）：
- 输出 = 3 组 × 3 类（S/M/L 各一组 N/U/D），共享 trunk，三组 soft-CE 等权求和（§5.1）；
- 目标是**软标签**，所以 loss 必须用 `-Σ y·logp`，不能用 `CrossEntropyLoss(hard)`——
  硬 CE 会把 §4 的软扩散丢掉，退化成「邻域日也是正类」的硬扩（§4 约束 2 明令禁止）；
- §6.2 recall 必须把 zigzag 的确认延迟计入容差（§12.3：S 尺度 2–5 日，r_S 只覆盖 ±1）。

**不与旧 `train_stage.py` 复用**：旧口径是 7 类单头互斥 + `stage_label`，标签源完全不同，
两套口径不得互相替代（`docs/design/03_关键点趋势标签设计.md` §10）。

用法：
    python scripts/models/train_stage_keypoint_causal.py --smoke
    python scripts/models/train_stage_keypoint_causal.py --seeds 7 27 --amp bf16
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import labels as lb  # noqa: E402
from config import models as mcfg  # noqa: E402
from config import pipeline as cfg  # noqa: E402
from core.features.keypoint import feature_names  # noqa: E402
from core.models import NormStats, TrainSpec, build_group_model, fit_model, predict  # noqa: E402
from scripts.models.common import SMOKE_WINDOW, keypoint_causal_batches  # noqa: E402

MODEL = "stage_keypoint_causal"
SMOKE_ROWS = {"train": 20_000, "val": 5_000}
AUC_MIN_CLASS_COUNT = 50
PROB_SUM_ATOL = 1e-5
# 提名规则：`nms` = Top-K + ±tol 非极大抑制（现行），`locmax` = 局部极大值优先。
# **2026-12-07 实测否定了 locmax，默认保持 nms**：同预算（k = round(alpha·n_true)）
# A/B 见 `scripts/diagnostics/52_local_maxima.py` 与 `03` §15——
#   recall@±5 全面下降（S-U 0.572→0.514，M-D 0.537→0.479）；
#   每次提名的 fwd20 超额 5/6 格显著变差（−0.02~−0.22pp，幅度虽小但方向一致）。
# 原因是 **NMS(5) 的互不重叠约束本身就在最大化「被覆盖事件数」**，而 score 的峰宽
# 与 NMS 半径同量级，局部极大值只是把名额挤在同一段，等于浪费组合槽位。
# 保留 `locmax` 实现只作后续对照，**不要**在不跑 52 的情况下切过去。
PICK_MODE = "nms"
LOCMAX_HALF = {"S": 1, "M": 2, "L": 2}   # 峰窗口半宽，按软扩散半径 r=1/2/4 取
FEATS = feature_names()
SOFT = [f"y{s}_{c}" for s in lb.KEYPOINT_SCALES for c in lb.KEYPOINT_CLASSES]
CODE_COLS = [f"c{s}" for s in lb.KEYPOINT_SCALES]

# §7 的「共享基座」：趋势斜率/R²、距高点位置、上涨日占比、trend_age（features 面板）
# + MA 排列/反压、布林带宽、RSI/KDJ（stage_ts_features，已落在 samples/stage_panel_*.parquet）。
# 只有这 19 列才能让模型区分「同形态但所处大环境不同」——18 列关键点特征全是对 T_k 窗口
# 的几何统计，没有量能、没有中期位置、没有震荡收敛，预测力上限被自己封死了。
BASE_FEATURE_COLS = [
    "slope20", "r2_20", "dist_high20", "dist_high60", "up_ratio_20",
    "ts_pos_250", "ts_pos_120", "trend_age", "age_since_local_low",
    "ma5_over_ma10", "ma10_over_ma20", "ma5_over_ma20", "ma_pressure",
    "boll_width", "boll_width_chg20", "rsi14", "kdj_k", "kdj_d", "kdj_j",
]


def load_base(years: list[int]) -> pd.DataFrame:
    """读基座特征（features 面板 9 列 + stage 面板 10 列），按 (code, date) 对齐。"""
    fe_parts, ts_parts = [], []
    for y in years:
        p = cfg.FEATURES_DIR / f"features_{y}.parquet"
        if p.exists():
            fe_parts.append(pd.read_parquet(p, columns=["code", "date"] + BASE_FEATURE_COLS[:9]))
        q = cfg.SAMPLES_DIR / f"stage_panel_{y}.parquet"
        if q.exists():
            ts_parts.append(pd.read_parquet(q, columns=["code", "date"] + BASE_FEATURE_COLS[9:]))
    if not fe_parts or not ts_parts:
        raise SystemExit("基座特征缺失（features_*.parquet 或 stage_panel_*.parquet）")
    fe = pd.concat(fe_parts, ignore_index=True).drop_duplicates(["code", "date"])
    ts = pd.concat(ts_parts, ignore_index=True).drop_duplicates(["code", "date"])
    return fe.merge(ts, on=["code", "date"], how="inner")


def load_split(split: str, rows: int = 0, seed: int = 7, with_base: bool = True,
               *, smoke: bool = False) -> tuple[pd.DataFrame, list[str]]:
    fs = keypoint_causal_batches(split)
    if not fs:
        raise SystemExit(f"缺少因果关键点 {split} 面板：{cfg.LABELS_DIR / 'keypoint_causal'}")
    filters = None
    if smoke:
        filters = [("date", ">=", SMOKE_WINDOW[0]), ("date", "<=", SMOKE_WINDOW[1])]
        filters.append(("date", "<=" if split == "train" else ">", cfg.SPLIT["train_end"]))
        if split == "val":
            filters.append(("date", "<=", cfg.SPLIT["val_end"]))
    df = pd.concat([pd.read_parquet(f, columns=["code", "date"] + FEATS + SOFT + CODE_COLS,
                                    filters=filters) for f in fs], ignore_index=True)
    if smoke and df.empty:
        raise ValueError(f"因果关键点 {split} 在 smoke 窗口内无样本")
    if rows and len(df) > rows:
        df = df.sample(rows, random_state=seed)
    cols = list(FEATS)
    if with_base:
        years = sorted({int(str(x)[:4]) for x in df["date"].unique()})
        base = load_base(years)
        df = df.merge(base, on=["code", "date"], how="left")
        cols += BASE_FEATURE_COLS
        miss = df[cols].isna().mean()
        worst = miss[miss > 0.05]
        if len(worst):
            print(f"[warn] {split} 特征缺失率 >5%: " +
                  ", ".join(f"{k}={v:.1%}" for k, v in worst.items()))
    df = df.sort_values(["code", "date"]).reset_index(drop=True)
    return df, cols


def group_soft_ce(logp, target):
    """三组软目标交叉熵之和（§5.1）。logp/target 都是 (B, G*C)。"""
    import torch
    return -(target * logp).sum(dim=1).mean()


def scale_probs(logp: np.ndarray) -> dict[str, np.ndarray]:
    """(N, 9) → {scale: (N, 3) 概率}。"""
    out = {}
    n_classes = len(lb.KEYPOINT_CLASSES)
    for i, s in enumerate(lb.KEYPOINT_SCALES):
        out[s] = np.exp(logp[:, i * n_classes:(i + 1) * n_classes])
    return out


def auc_u_d(c: np.ndarray, p: np.ndarray, cls: int) -> float | None:
    from sklearn.metrics import roc_auc_score
    y = (c == cls).astype(np.int8)
    if min(y.sum(), len(y) - y.sum()) < AUC_MIN_CLASS_COUNT:
        return None
    return float(roc_auc_score(y, p[:, cls]))


def matched_recall_precision(true_idx: np.ndarray, pred_idx: np.ndarray, tol: int) -> tuple[float, float]:
    """带容差的命中率（§6.2，把确认延迟计入）。

    recall = 真值中心被某个预测命中（|p−t| ≤ tol）的比例
    precision = 预测被某个真值中心认领的比例

    为什么必须带容差：标签中心回填到枢轴当天（低点/高点），而 zigzag 要等价格反向
    走出 θ_k 才确认，S 尺度实测延迟 2–5 日（§12.3）。逐日严格比对会把可用模型判死。
    容差取 max(5, r)——5 是 S 尺度延迟上界，r 是本尺度软目标半径。
    """
    if len(true_idx) == 0 or len(pred_idx) == 0:
        return 0.0, 0.0
    t = np.asarray(true_idx)
    p = np.asarray(pred_idx)
    hit_t = np.zeros(len(t), dtype=bool)
    hit_p = np.zeros(len(p), dtype=bool)
    j0 = 0
    for i, ti in enumerate(t):
        while j0 < len(p) and p[j0] < ti - tol:
            j0 += 1
        j = j0
        while j < len(p) and p[j] <= ti + tol:
            hit_p[j] = True
            hit_t[i] = True
            j += 1
    return float(hit_t.mean()), float(hit_p.mean())


def topk_nms(prob: np.ndarray, k: int, tol: int) -> np.ndarray:
    """按概率降序取 k 个**互不重叠**的提名（±tol 非极大抑制）。

    为什么不能直接用 argmax 算 recall：N 占 90–96%，argmax 恒为 N，recall 必为 0
    （实测 8 epoch 后 argmax 全部落到 N）。稀疏检测的正确口径是「在固定预算内谁排得前」，
    即 Top-K + NMS；这与实际用法（选 Top-K 票而非 argmax）也一致。
    不做 NMS 则提名会堆在同一段连续日上（软扩散造成），precision 被稀释成无意义值。
    """
    if k <= 0:
        return np.empty(0, dtype=np.int64)
    order = np.argsort(-prob, kind="stable")
    n = len(prob)
    dead = np.zeros(n, dtype=bool)
    picked: list[int] = []
    for i in order:
        i = int(i)
        if dead[i]:
            continue
        picked.append(i)
        dead[max(0, i - tol):min(n, i + tol + 1)] = True
        if len(picked) >= k:
            break
    return np.sort(np.asarray(picked, dtype=np.int64))


def locmax_pick(prob: np.ndarray, k: int, half: int = 2, min_gap: int = 1,
                fill: bool = True) -> np.ndarray:
    """局部极大值提名（2026-12-07 替代 `topk_nms`，见 `03` §14.9.4 / §15）。

    **为什么改**：`topk_nms` 用固定 ±tol 抑制，有两个副作用
      1. 相隔 ≈tol 日的两个真事件会被并成一个提名（第二个名额被挤走）；
      2. 被挤走的名额只能落到序列别处，实测正是**远离任何事件**的低分日
         （§14.9.1 的 FP 远，fwd20 超额 −1.9%~−3.4%）。
    改成「先只承认峰」后，相邻日的重复提名问题交给峰的自然间隔，每个名额都落在
    分数结构上的拐点，而不是被 NMS 逼到别处去找位置。

    **预算不变**：仍取 `k` 个（`k = round(alpha·n_true)`，`alpha` 与软标签 alpha 均不动），
    所以这是同预算下的换点，不是「多提名」。

    峰判据：`p[i] >= max(p[i-half .. i+half])` 且 `p[i] > p[i-half]`
    （左侧严格，避免平台产生多个峰）；先按分数降序取峰并做 `min_gap` 稀疏化，
    不足 `k` 时用全局降序补足（仍守 `min_gap`）。`fill=False` 时不补足、只返回峰，
    供诊断脚本比较「峰数由数据决定」的密度口径。
    """
    n = len(prob)
    if k <= 0 or n == 0:
        return np.empty(0, dtype=np.int64)
    half = max(1, int(half))
    # 左右窗口最大值（不含自身）；越界保持 -inf，故边界点仍可成为峰
    lmax = np.full(n, -np.inf)
    rmax = np.full(n, -np.inf)
    for d in range(1, half + 1):
        lmax[d:] = np.maximum(lmax[d:], prob[:-d])
        rmax[:-d] = np.maximum(rmax[:-d], prob[d:])
    left_strict = np.ones(n, dtype=bool)
    left_strict[half:] = prob[half:] > prob[:-half]
    is_max = (prob >= lmax) & (prob >= rmax) & left_strict
    # **边界不给峰**：序列首尾凑不满窗口，`-inf` 填充会让「地板上的平段」被判成峰
    # （实测会把下标 0 选进来，且它会在按分数排序前占掉名额）。这两段留给 fill 处理。
    is_max[:half] = False
    is_max[max(0, n - half):] = False

    order_max = np.argsort(-prob, kind="stable")
    order_max = order_max[is_max[order_max]]
    dead = np.zeros(n, dtype=bool)
    picked: list[int] = []
    for i in order_max:
        i = int(i)
        if dead[i]:
            continue
        picked.append(i)
        dead[max(0, i - min_gap):min(n, i + min_gap + 1)] = True
        if len(picked) >= k:
            break
    if len(picked) < k and fill:
        for i in np.argsort(-prob, kind="stable"):
            i = int(i)
            if dead[i]:
                continue
            picked.append(i)
            dead[max(0, i - min_gap):min(n, i + min_gap + 1)] = True
            if len(picked) >= k:
                break
    return np.sort(np.asarray(picked[:k], dtype=np.int64))


def pick_events(prob: np.ndarray, k: int, tol: int, scale: str | None = None) -> np.ndarray:
    """按 `PICK_MODE` 分发提名，供 §6.2 门禁与诊断脚本统一调用。"""
    if PICK_MODE == "locmax":
        half = LOCMAX_HALF.get(scale or "", 2)
        return locmax_pick(prob, k, half=half)
    return topk_nms(prob, k, tol)


def average_precision(scores: np.ndarray, true_mask: np.ndarray, tol: int) -> float | None:
    """事件检测的 AP：沿概率降序逐个接受提名，算 PR 曲线面积（带 tol 命中）。

    比 recall@k 更稳（不受 k 预算影响），作为 §6.2 的辅助指标。
    """
    n = len(scores)
    pos = np.flatnonzero(true_mask)
    if len(pos) == 0:
        return None
    order = np.argsort(-scores, kind="stable")
    dead = np.zeros(n, dtype=bool)
    tp = 0
    ap = 0.0
    taken = 0
    for i in order:
        i = int(i)
        if dead[i]:
            continue
        lo, hi = max(0, i - tol), min(n, i + tol + 1)
        hit = bool(true_mask[lo:hi].any())
        dead[lo:hi] = True
        taken += 1
        if hit:
            tp += 1
            ap += tp / taken
    return float(ap / len(pos)) if tp else 0.0


def eval_split(df: pd.DataFrame, logp: np.ndarray, r_by_scale: dict[str, int],
               seed: int = 7) -> dict:
    """§6.2 可学习性 + §6.3 跨尺度结构（不含回撤识别，那需要后续收益，见 47 脚本）。"""
    probs = scale_probs(logp)
    argmax = {s: probs[s].argmax(axis=1) for s in lb.KEYPOINT_SCALES}
    out: dict = {"per_scale": {}, "pick_mode": PICK_MODE,
                 "locmax_half": dict(LOCMAX_HALF) if PICK_MODE == "locmax" else None}
    for s in lb.KEYPOINT_SCALES:
        c = df[f"c{s}"].to_numpy()
        tol = max(5, int(r_by_scale[s]))
        n = len(c)
        rec = {
            "auc_U_vs_rest": auc_u_d(c, probs[s], 1),
            "auc_D_vs_rest": auc_u_d(c, probs[s], 2),
            "argmax_acc": round(float((argmax[s] == c).mean()), 4),
            "argmax_pred_nonN_rate": round(float((argmax[s] != 0).mean()), 4),
        }
        for cls, name in ((1, "U"), (2, "D")):
            t_idx = np.flatnonzero(c == cls)
            k = len(t_idx)
            p_idx = pick_events(probs[s][:, cls], k, tol, scale=s)
            rc, pc = matched_recall_precision(t_idx, p_idx, tol)
            # 零假设基线：打乱概率后同样的 Top-K 流程，给出「随机提名能命中多少」
            rng = np.random.default_rng(seed + cls)
            base = []
            for _ in range(3):
                perm = probs[s][rng.permutation(n), cls]
                b_idx = pick_events(perm, k, tol, scale=s)
                base.append(matched_recall_precision(t_idx, b_idx, tol)[0])
            rec[f"recall_{name}_topk_tol{tol}"] = round(rc, 4)
            rec[f"precision_{name}_topk_tol{tol}"] = round(pc, 4)
            rec[f"recall_{name}_random"] = round(float(np.mean(base)), 4)
            rec[f"ap_{name}"] = round(v := (average_precision(probs[s][:, cls], c == cls, tol) or 0.0), 4)
            rec[f"n_true_{name}"] = int(k)
            rec[f"n_pred_{name}"] = int(len(p_idx))
        out["per_scale"][s] = rec

    # §6.3 粗尺度冗余：三尺度「事件概率向量」的逐日相关
    ev = {s: probs[s][:, 1] + probs[s][:, 2] for s in lb.KEYPOINT_SCALES}
    corr = {}
    for i, a in enumerate(lb.KEYPOINT_SCALES):
        for b in lb.KEYPOINT_SCALES[i + 1:]:
            corr[f"{a}_{b}"] = round(float(np.corrcoef(ev[a], ev[b])[0, 1]), 4)
    out["event_prob_corr"] = corr

    cL, cS = df["cL"].to_numpy(), df["cS"].to_numpy()
    # **预测侧不能用 argmax**：N 占 96%，argmax 恒为 N（实测 argmax_pred_nonN_rate≈0），
    # 该字段恒为 null。改用概率分位；分位口径天然比真值侧松，只作描述项，不设门禁。
    q_ld = np.quantile(probs["L"][:, 2], 0.90)
    q_sd = np.quantile(probs["S"][:, 2], 0.90)
    m_pred = probs["L"][:, 2] >= q_ld
    m_real = cL == 2
    out["consistency_pred_L_D_to_S_D"] = round(float((probs["S"][m_pred, 2] >= q_sd).mean()), 4) \
        if m_pred.any() else None
    out["consistency_true_L_D_to_S_D"] = round(float((cS[m_real] == 2).mean()), 4) if m_real.any() else None
    out["consistency_pred_note"] = "预测侧用 pL_D≥q90 定义（argmax 恒为 N）；真值侧为结构对照"
    return out


def gate_6_2_multi(rep: dict, r_by_scale: dict) -> dict:
    """§6.2：每尺度 AUC ≥ 0.65；recall_U / recall_D ≥ 0.25（Top-K + 容差口径）。

    Recall 判据必须是 Top-K 而非 argmax：N 占 90–96%，argmax 恒为 N（实测 recall 恒 0），
    那是判据口径错，不是模型错。Top-K 与实盘用法一致（选 Top-K 票）。
    """
    checks = {}
    for s, rec in rep.items():
        for tag, key in (("auc_U", "auc_U_vs_rest"), ("auc_D", "auc_D_vs_rest")):
            v = rec.get(key)
            checks[f"{s}_{tag}"] = {"value": v, "gate": 0.65,
                                    "status": "PASS" if v is not None and v >= 0.65 else "FAIL"}
        tol = max(5, r_by_scale[s])
        for tag in ("U", "D"):
            key = f"recall_{tag}_topk_tol{tol}"
            v = rec.get(key)
            b = rec.get(f"recall_{tag}_random")
            checks[f"{s}_recall_{tag}"] = {"value": v, "gate": 0.25,
                                           "random_baseline": b,
                                           "lift": round(v / b, 2) if v and b else None,
                                           "status": "PASS" if v is not None and v >= 0.25 else "FAIL"}
    return {"checks": checks,
            "pass": all(c["status"] == "PASS" for c in checks.values()),
            "tolerance_note": "Top-K + max(5, r) 非极大抑制与容差匹配，计入 zigzag 确认延迟（§12.3）"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", nargs="*", type=int, default=[7])
    ap.add_argument("--epochs", type=int, default=mcfg.TRANSFORMER["epochs"])
    ap.add_argument("--batch-size", type=int, default=1024, dest="batch_size")
    ap.add_argument("--lr", type=float, default=mcfg.TRANSFORMER["lr"])
    ap.add_argument("--amp", choices=["off", "bf16"], default="bf16",
                    help="bs=1024 时 bf16 实测 1.7x（日志 43 §8 基准）")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--max-rows", type=int, default=0, dest="max_rows",
                    help="train 抽样行数（0=全量）；val 恒用全量以免指标抖动")
    ap.add_argument("--max-val-rows", type=int, default=0, dest="max_val_rows")
    ap.add_argument("--pack-days", type=int, default=1, dest="pack_days",
                    help="逐票面板已是「一行一天一票」，不需要按日打包")
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--no-base", action="store_true", dest="no_base",
                    help="只用工 18 列关键点特征（消融对照；默认启用 §7 的 19 列基座）")
    ap.add_argument("--report", default=None, help="报告输出路径（默认 data/_meta/<name>.json）")
    a = ap.parse_args()

    if not a.seeds or len(set(a.seeds)) != len(a.seeds):
        ap.error("--seeds 需要至少一个 seed，且不能重复")
    if a.smoke:
        import torch
        torch.set_num_threads(min(4, torch.get_num_threads()))

    tag = "_smoke" if a.smoke else ""
    t0 = time.time()
    tr, feat_cols = load_split("train", SMOKE_ROWS["train"] if a.smoke else a.max_rows,
                               with_base=not a.no_base, smoke=a.smoke)
    va, _ = load_split("val", SMOKE_ROWS["val"] if a.smoke else a.max_val_rows,
                       with_base=not a.no_base, smoke=a.smoke)
    print(f"[load] train {len(tr):,} / val {len(va):,}  特征 {len(feat_cols)} "
          f"(关键点 {len(FEATS)} + 基座 {len(feat_cols) - len(FEATS)})  标签 {len(SOFT)}  "
          f"({time.time()-t0:.0f}s)")

    splits = {}
    if a.smoke:
        for split, df in (("train", tr), ("val", va)):
            target = df[SOFT].to_numpy(dtype=np.float32).reshape(len(df), len(lb.KEYPOINT_SCALES), -1)
            if (not np.isfinite(target).all() or np.any((target < 0) | (target > 1))
                    or not np.allclose(target.sum(axis=2), 1.0, rtol=0, atol=PROB_SUM_ATOL)
                    or not np.array_equal(target.argmax(axis=2), df[CODE_COLS].to_numpy())):
                raise ValueError(f"因果关键点 {split} 软目标未按尺度归一化，或与类别代码不一致")
            dates = df["date"].astype(str)
            splits[split] = {"rows": len(df), "start": dates.min(), "end": dates.max()}

    # 归一化后立刻把 train 转成 float32 裸数组，并释放 DataFrame：
    # 一千万行 × 37 列 float32 是 1.5 GB，DataFrame 本身还要再占一份（日志 43 §8）。
    n_train = len(tr)
    norm = NormStats.fit(tr[feat_cols].to_numpy(dtype=np.float32))
    Xtr = norm.transform(tr[feat_cols].to_numpy(dtype=np.float32))
    ytr = tr[SOFT].to_numpy(np.float32)
    del tr
    import gc
    gc.collect()
    Xva = norm.transform(va[feat_cols].to_numpy(dtype=np.float32))
    yva = va[SOFT].to_numpy(np.float32)

    r_by_scale = {s: lb.SCALE_T[s] // 10 for s in lb.KEYPOINT_SCALES}
    r_by_scale = {s: int(np.clip(v, lb.KEYPOINT_R_MIN, lb.KEYPOINT_R_MAX))
                  for s, v in r_by_scale.items()}

    spec = TrainSpec(epochs=1 if a.smoke else a.epochs, lr=a.lr,
                     weight_decay=mcfg.TRANSFORMER["weight_decay"],
                     batch_size=a.batch_size, patience=a.patience,
                     pack_days=a.pack_days, amp=a.amp, shuffle=True, seed=0)
    print(f"[spec] epochs={spec.epochs} bs={spec.batch_size} lr={spec.lr} amp={spec.amp} "
          f"shuffle={spec.shuffle}")

    reports = {}
    for seed in a.seeds:
        ts = time.time()
        model = build_group_model(len(feat_cols), len(lb.KEYPOINT_SCALES), len(lb.KEYPOINT_CLASSES), seed=seed)
        hist = fit_model(model, Xtr, ytr, spec, group_soft_ce,
                         X_val=Xva, y_val=yva, device=a.device)
        logp = predict(model, Xva, device=None)
        output = {}
        if a.smoke:
            if logp.shape != (len(va), len(SOFT)) or not np.isfinite(logp).all():
                raise ValueError(f"seed {seed} 的关键点预测形状或数值不合法")
            prob = np.exp(logp.astype(np.float64)).reshape(len(va), len(lb.KEYPOINT_SCALES), -1)
            error = float(np.abs(prob.sum(axis=2) - 1.0).max())
            if not error <= PROB_SUM_ATOL:
                raise ValueError(f"seed {seed} 的输出不是逐尺度归一化概率：{error}")
            output = {"shape": list(logp.shape), "max_group_sum_error": error}
        rep = eval_split(va, logp, r_by_scale, seed=seed)
        if a.smoke:
            rep["output"] = output
        rep["loss_history"] = [round(float(x), 5) for x in hist]
        rep["train_s"] = round(time.time() - ts, 1)
        reports[str(seed)] = rep
        print(f"\n[seed {seed}] {len(hist)} epoch, {rep['train_s']}s  loss {hist[0]:.4f}→{hist[-1]:.4f}")
        for s, r in rep["per_scale"].items():
            tol = max(5, r_by_scale[s])
            f4 = lambda v: "—" if v is None else f"{v:.4f}"
            f3 = lambda v: "—" if v is None else f"{v:.3f}"
            print(f"  {s}: AUC U={f4(r['auc_U_vs_rest'])} D={f4(r['auc_D_vs_rest'])}  "
                  f"AP U={f3(r['ap_U'])} D={f3(r['ap_D'])}  "
                  f"recall@k U={f3(r[f'recall_U_topk_tol{tol}'])}(随机 {f3(r[f'recall_U_random'])}) "
                  f"D={f3(r[f'recall_D_topk_tol{tol}'])}(随机 {f3(r[f'recall_D_random'])})")
        print(f"  事件概率跨尺度相关 {rep['event_prob_corr']}")
        print(f"  L=D→S=D 预测 {rep['consistency_pred_L_D_to_S_D']} / 真值 {rep['consistency_true_L_D_to_S_D']}")
        if not a.smoke:
            from core.models.artifact import save_transformer
            d = save_transformer(model, MODEL, seed, feat_cols,
                                 norm, {"seed": seed, **{k: v for k, v in rep.items()
                                                         if k != "loss_history"}},
                                 {"label": "keypoint_v2_causal", "scales": list(lb.KEYPOINT_SCALES),
                                  "classes": list(lb.KEYPOINT_CLASSES),
                                  "rows": {"train": int(n_train), "val": int(len(va))},
                                  "amp": a.amp, "epochs_run": len(hist)})
            np.save(Path(d) / "val_logp.npy", logp.astype(np.float16))
            va[["code", "date"]].to_parquet(Path(d) / "val_index.parquet", index=False)
            print(f"  [artifact] {d}")

    gate = gate_6_2_multi(reports[str(a.seeds[0])]["per_scale"], r_by_scale)
    out = {"model": MODEL, "stage": "stage-v2-train" + tag,
           "seeds": reports, "features": feat_cols, "soft_cols": SOFT,
           "r_by_scale": r_by_scale, "spec": vars(spec), "gate_6_2": gate,
           "elapsed_s": round(time.time() - t0, 1)}
    if a.smoke:
        out.update(norm=norm.to_dict(), window=SMOKE_WINDOW, splits=splits)
    path = Path(a.report) if a.report else cfg.META_DIR / f"{MODEL}_train{tag}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[§6.2] {'PASS' if gate['pass'] else 'FAIL'}  → {path}  ({out['elapsed_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
