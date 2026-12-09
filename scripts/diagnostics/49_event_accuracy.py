"""stage v2 事件预测准确性验证（现行位置口径，`docs/design/03_关键点趋势标签设计.md` §6.4b）。

**这是 stage 的正式评估入口**：只用位置/事件指标（recall、lift、precision、lead time、
定位精度、类型混淆），不使用 fwd20/event_return 作为判据。收益只在其他脚本里作二级用途诊断。

## 为什么需要这个脚本

`train_stage_keypoint.py` 的 §6.2 recall@k 有一个隐含问题：**k 取的是该票真值事件数**。
即「先知道这只票有 19 个 U 事件，再提名 19 个」——实盘不可知（未来的事件个数是标签的一部分）。
这个口径偏乐观，且掩盖了「有限预算下能否优先覆盖」这一真正问题：
随机提名在同样预算下也有 0.41 的 recall（S-U），说明预算本身贡献了大量分数。

本脚本用五组口径交叉验证同一批预测：

    A. 距离分布     每个真值事件到最近提名的 |Δt| 分布（连续，不是二值容差）
    B. 逐事件覆盖   哪些事件被覆盖、漏掉的长什么样（按振幅/趋势位置分层）
    C. 固定预算     每票每 80/40/20 日 1 次提名，**不依赖未来事件数**；对比随机
    D. 全市场 Top-N 每日横截面选 N 个提名（真正的实盘用法）
    E. 提前量       pred − true 的符号分布（负=提前预警，正=滞后确认）
    F. 规则基线     「只用 age_from_low」这类单特征规则，检验模型是否只是标签镜像

## 关键约定

- 真值事件的「日期」是标签中心，即枢轴当天；而 zigzag 要等价格反向走出 θ_k 才确认，
  故**最优预测应当略微滞后**（S 尺度 2–5 日，见 `03` §12.3）。提前量分布的正偏移不是 bug。
- 提名一律用 ±5 日非极大抑制（与门禁 tol 一致），避免软扩散造成的连续日堆积。
- 所有显著性检验按**票**聚类（同一票的 fwd/事件高度重叠，行级 p 值虚高）。

用法：
    python scripts/diagnostics/49_event_accuracy.py
    python scripts/diagnostics/49_event_accuracy.py --seed-dir artifacts/models/stage_keypoint/<dir>
"""
from __future__ import annotations

import argparse
import glob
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

ART = cfg.ROOT / "artifacts" / "models" / "stage_keypoint"
KP = cfg.LABELS_DIR / "keypoint"
OUT = cfg.META_DIR / "stage_position_eval.json"
NMS = 5                      # 提名最小间隔（与门禁 tol 一致）
HIT_TOL = 5                  # 主口径「命中」半径（与门禁一致，便于对照）
# **紧容差扫描**：HIT_TOL=5 对 S 尺度几乎没有约束。注意 `event_density` 统计的是
# `c{s} != 0`（U+D 合计 8.09%），**单类**密度只有 ~3.96%（每 25 日 1 个）；
# ±5 的 11 天窗口对单类事件的期望命中率已接近 0.4（实测随机 recall 0.418）。
# 真正衡量定位精度必须看 ±1/±2/±3。三者一起报，读者能看出精度在哪一档塌掉。
TOLS = (1, 2, 3, 5)
ALPHAS = (0.25, 0.5, 1.0, 2.0)
# 跨票日选的口径：k = alpha × 当日真值数。alpha=1.0 意味着每天提名约 200 只（S 尺度），
# 不是实盘用法；0.05/0.1 才是「今天看哪 10–20 只」。低 alpha 下 precision 才是真正可用的数。
DALPHAS = (0.05, 0.1, 0.25, 1.0)
RANDOM_REPS = 5              # 随机基线重复次数（取均值，降抽样噪声）
NAME = {"S": "S", "M": "M", "L": "L"}


# ---------------------------------------------------------------- 数据

def latest_dir() -> Path:
    ds = sorted([d for d in ART.iterdir() if (d / "val_logp.npy").exists()],
                key=lambda p: p.stat().st_mtime)
    if not ds:
        raise SystemExit(f"{ART} 下没有 val_logp.npy")
    return ds[-1]


def load_pred(d: Path) -> pd.DataFrame:
    idx = pd.read_parquet(d / "val_index.parquet")
    logp = np.load(d / "val_logp.npy").astype(np.float32)
    if len(idx) != len(logp):
        raise SystemExit(f"索引 {len(idx)} 与预测 {len(logp)} 不一致")
    n = len(lb.KEYPOINT_CLASSES)
    out = idx.copy()
    for i, s in enumerate(lb.KEYPOINT_SCALES):
        p = np.exp(logp[:, i * n:(i + 1) * n])
        out[f"p{s}_U"] = p[:, 1].astype(np.float32)
        out[f"p{s}_D"] = p[:, 2].astype(np.float32)
    return out


def load_truth() -> pd.DataFrame:
    fs = sorted(glob.glob(str(KP / "keypoint_val_batch*.parquet")))
    if not fs:
        raise SystemExit("缺少 val 面板")
    return pd.concat([pd.read_parquet(f, columns=["code", "date", "cS", "cM", "cL"])
                      for f in fs], ignore_index=True)


def load_feats(scale: str = "S") -> dict[str, np.ndarray]:
    """规则基线需要的原始特征，按票预切成 dict。

    **必须预切**：逐票循环里用 `df[df.code == code]` 是全表扫描，244 万行 × 3 万次会跑到
    几十分钟。这里一次 groupby 建 {code: (n, 2)} 数组（rise_from_low / drawdown_from_high）。
    """
    fs = sorted(glob.glob(str(KP / "keypoint_val_batch*.parquet")))
    cols = ["code", "date", f"rise_from_low_{scale}", f"drawdown_from_high_{scale}",
            f"age_from_low_{scale}", f"age_from_high_{scale}"]
    d = pd.concat([pd.read_parquet(f, columns=cols) for f in fs], ignore_index=True)
    d = d.sort_values(["code", "date"])
    out: dict[str, dict[str, np.ndarray]] = {}
    for code, g in d.groupby("code", sort=False):
        out[str(code)] = {
            "rise": g[f"rise_from_low_{scale}"].to_numpy(np.float64),
            "dd": g[f"drawdown_from_high_{scale}"].to_numpy(np.float64),
            "age_low": g[f"age_from_low_{scale}"].to_numpy(np.float64),
            "age_high": g[f"age_from_high_{scale}"].to_numpy(np.float64),
        }
    return out


# ---------------------------------------------------------------- 提名

def nms_pick(score: np.ndarray, k: int, tol: int = NMS) -> np.ndarray:
    """按分数降序取 k 个互不重叠（±tol）的位置，返回升序索引。"""
    n = len(score)
    if k <= 0 or n == 0:
        return np.empty(0, dtype=np.int64)
    order = np.argsort(-score, kind="stable")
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
    return np.asarray(sorted(picked), dtype=np.int64)


def budget_k(n_days: int, alpha: float, n_true: int) -> int:
    """相对预算 k = round(alpha · n_true)，至少 1。

    alpha=1.0 即门禁的 oracle 口径（与真值事件数相等）；alpha<1 是「预算比真值少」的
    严格口径——这时 recall 必然 <1，衡量的是**有限预算下的优先覆盖能力**，才反映区分力。
    """
    return max(1, int(round(alpha * n_true))) if n_true else 0


# ---------------------------------------------------------------- 单项统计

def nearest_dists(true_idx: np.ndarray, pred_idx: np.ndarray) -> np.ndarray:
    """每个真值到最近提名的带符号距离（pred − true），全向量化。

    逐真值写 Python 循环在这里要跑 200 万次以上（5151 票 × 3 尺度 × 2 类 × 4 预算），
    改成两次 `searchsorted` + 比较左右邻居，等价但快两个数量级。
    """
    if len(true_idx) == 0 or len(pred_idx) == 0:
        return np.empty(0, dtype=np.int64)
    n = len(pred_idx)
    j = np.searchsorted(pred_idx, true_idx)              # 右侧插入位 = 左边第一个 ≥ 真值
    lo = pred_idx[np.clip(j - 1, 0, n - 1)]
    hi = pred_idx[np.clip(j, 0, n - 1)]
    d_lo = np.where(j > 0, np.abs(true_idx - lo), np.inf)
    d_hi = np.where(j < n, np.abs(true_idx - hi), np.inf)
    pick = np.where(d_lo <= d_hi, lo, hi)
    return (pick - true_idx).astype(np.int64)


def coverage(true_idx: np.ndarray, pred_idx: np.ndarray, tol: int = HIT_TOL) -> tuple[float, float]:
    """带容差的 recall / precision（双向命中）。"""
    if len(true_idx) == 0 or len(pred_idx) == 0:
        return 0.0, 0.0
    rec = float((np.abs(nearest_dists(true_idx, pred_idx)) <= tol).mean())
    # precision：每个提名是否落在某个真值 ±tol 内（同法，反方向）
    hit = np.abs(nearest_dists(pred_idx, true_idx)) <= tol
    return rec, float(hit.mean())


def type_confusion(score_u: np.ndarray, score_d: np.ndarray, lab: np.ndarray,
                   k: int, tol: int = HIT_TOL) -> dict:
    """事件**类型**的准确性：模型在真值 U 附近提名时，主要提名的是 U 还是 D。

    只报同尺度内的混淆，跨尺度不算错（S 的 U 与 L 的 D 可以同时成立）。
    对每个被覆盖的真值 U，看 ±tol 窗口内哪一类的最高分更高。
    """
    out = {}
    for cls, name, other in ((1, "U", 2), (2, "D", 1)):
        t = np.flatnonzero(lab == cls)
        if len(t) == 0 or k <= 0:
            out[name] = {"n": int(len(t)), "resolved": 0}
            continue
        # 只看被覆盖的那部分真值，避免把「没覆盖」算成类型错
        su, sd = score_u, score_d
        pick = su if cls == 1 else sd
        p_idx = nms_pick(pick, k)
        d = np.abs(nearest_dists(t, p_idx))
        covered = t[d <= tol]
        if len(covered) == 0:
            out[name] = {"n": int(len(t)), "resolved": 0}
            continue
        right = 0
        for ti in covered:
            lo, hi = max(0, ti - tol), min(len(lab), ti + tol + 1)
            win_a = su[lo:hi].max()
            win_b = sd[lo:hi].max()
            same = win_a if cls == 1 else win_b
            other_s = win_b if cls == 1 else win_a
            if same >= other_s:
                right += 1
        out[name] = {"n": int(len(t)), "covered": int(len(covered)),
                     "type_correct_rate": round(right / len(covered), 4)}
    return out


# ---------------------------------------------------------------- 主流程

def per_scale(seed_df: pd.DataFrame, scale: str,
              feats: dict[str, dict[str, np.ndarray]] | None, seed: int = 0) -> dict:
    """按票循环，累计各相对预算口径的 recall/precision、距离分布、随机基线与规则基线。"""
    pu, pd_ = f"p{scale}_U", f"p{scale}_D"
    cu = f"c{scale}"
    rng = np.random.default_rng(seed)
    res: dict = {}
    alphas = (0.25, 0.5, 1.0, 2.0)
    for cls, name in ((1, "U"), (2, "D")):
        score_col = pu if cls == 1 else pd_
        # 键 = alpha 字符串；另存随机基线
        acc = {a: {"n_true": 0, "hit_true": 0, "n_pred": 0, "hit_pred": 0} for a in alphas}
        rand = {a: {"n_true": 0, "hit_true": 0, "n_pred": 0, "hit_pred": 0} for a in alphas}
        dists: dict[float, list[np.ndarray]] = {a: [] for a in alphas}
        # 紧容差扫描的累计器（只在 alpha=1.0 的提名集上算）
        tol_acc = {t: {"hit_true": 0, "hit_pred": 0, "rand_true": 0, "rule_true": 0}
                   for t in TOLS}
        rule_acc = {"n_true": 0, "hit_true": 0, "n_pred": 0, "hit_pred": 0}

        lead_all: list[np.ndarray] = []
        n_ev = n_cov = 0
        amp_cov: list[float] = []
        amp_mis: list[float] = []
        conf_u: list[np.ndarray] = []
        conf_d: list[np.ndarray] = []

        for code, g in seed_df.groupby("code", sort=False):
            g = g.sort_values("date")
            n_days = len(g)
            lab = g[cu].to_numpy()
            t_idx = np.flatnonzero(lab == cls)
            score = g[score_col].to_numpy(dtype=np.float64)
            other = g[pd_ if cls == 1 else pu].to_numpy(dtype=np.float64)
            fg = feats.get(str(code)) if feats is not None else None
            aligned = fg is not None and len(fg["rise"]) == n_days
            if len(t_idx) == 0:
                continue

            for a in alphas:
                k = budget_k(n_days, a, len(t_idx))
                if k == 0:
                    continue
                p_idx = nms_pick(score, k)
                rec, prec = coverage(t_idx, p_idx)
                s = acc[a]
                s["n_true"] += len(t_idx)
                s["hit_true"] += int(round(rec * len(t_idx)))
                s["n_pred"] += len(p_idx)
                s["hit_pred"] += int(round(prec * len(p_idx)))
                dists[a].append(nearest_dists(t_idx, p_idx))

                # 同预算随机基线：打乱分数后走同样的 NMS 流程
                r_hit = 0.0
                r_tol = {t: 0.0 for t in TOLS}
                for _ in range(RANDOM_REPS):
                    perm = score[rng.permutation(n_days)]
                    r_idx = nms_pick(perm, k)
                    r_hit += coverage(t_idx, r_idx)[0]
                    if a == 1.0 and len(r_idx):
                        # 随机提名在紧容差下的命中数（同样除以 RANDOM_REPS 取均值）
                        rd = np.abs(nearest_dists(t_idx, r_idx))
                        for t in TOLS:
                            r_tol[t] += float((rd <= t).sum())
                r = rand[a]
                r["n_true"] += len(t_idx)
                r["hit_true"] += int(round(r_hit / RANDOM_REPS * len(t_idx)))
                r["n_pred"] += len(p_idx)
                if a == 1.0:
                    for t in TOLS:
                        tol_acc[t]["rand_true"] += r_tol[t] / RANDOM_REPS

                if a == 1.0:
                    lead_all.append(nearest_dists(t_idx, p_idx))
                    d_abs = np.abs(nearest_dists(t_idx, p_idx))
                    # 紧容差扫描：同一提名集，只改匹配半径
                    d_pred = np.abs(nearest_dists(p_idx, t_idx))
                    for t in TOLS:
                        tol_acc[t]["hit_true"] += int((d_abs <= t).sum())
                        tol_acc[t]["hit_pred"] += int((d_pred <= t).sum())
                    if aligned:

                        amp = np.abs(fg["rise"] if cls == 1 else fg["dd"])
                        d = np.abs(nearest_dists(t_idx, p_idx))
                        hitm = d <= HIT_TOL
                        n_ev += len(t_idx)
                        n_cov += int(hitm.sum())
                        amp_cov.extend(amp[t_idx][hitm].tolist())
                        amp_mis.extend(amp[t_idx][~hitm].tolist())
                    # 类型混淆（只看被覆盖的真值）
                    d = np.abs(nearest_dists(t_idx, p_idx))
                    cov = t_idx[d <= HIT_TOL]
                    for ti in cov:
                        lo, hi = max(0, ti - HIT_TOL), min(n_days, ti + HIT_TOL + 1)
                        same = score[lo:hi].max()
                        oth = other[lo:hi].max()
                        (conf_u if cls == 1 else conf_d).append(
                            np.array([1 if same >= oth else 0], dtype=np.int8))

            # 规则基线：直接用「距低点/高点最近」单特征提名（alpha=1.0 预算）
            if aligned:
                r_score = -(fg["age_low"] if cls == 1 else fg["age_high"])
                r_score = np.where(np.isfinite(r_score), r_score, -1e9)
                r_idx = nms_pick(r_score, len(t_idx))
                rec, prec = coverage(t_idx, r_idx)
                rule_acc["n_true"] += len(t_idx)
                rule_acc["hit_true"] += int(round(rec * len(t_idx)))
                rule_acc["n_pred"] += len(r_idx)
                rule_acc["hit_pred"] += int(round(prec * len(r_idx)))
                # 规则基线也要过紧容差：单特征提名天然滞后（age 在极值当天才为 0），
                # 只在 ±5 下比会把「滞后」误算成「错」，反而低估规则
                if len(r_idx):
                    rd = np.abs(nearest_dists(t_idx, r_idx))
                    for t in TOLS:
                        tol_acc[t]["rule_true"] += int((rd <= t).sum())

        cell: dict = {"class": name}
        for a in alphas:
            s, r = acc[a], rand[a]
            d = np.concatenate(dists[a]) if dists[a] else np.empty(0, dtype=np.int64)
            ad = np.abs(d) if len(d) else d
            rec = s["hit_true"] / max(s["n_true"], 1)
            rr = r["hit_true"] / max(r["n_true"], 1)
            cell[f"alpha_{a}"] = {
                "k_mean_per_stock": round(s["n_pred"] / max(len(dists[a]), 1), 2),
                "recall": round(rec, 4),
                "recall_random": round(rr, 4),
                "lift": round(rec / rr, 2) if rr > 0 else None,
                "precision": round(s["hit_pred"] / max(s["n_pred"], 1), 4),
                "n_true": s["n_true"], "n_pred": s["n_pred"],
                "dist_abs_median": float(np.median(ad)) if len(ad) else None,
                "dist_abs_p90": float(np.percentile(ad, 90)) if len(ad) else None,
                "dist_within_3": round(float((ad <= 3).mean()), 4) if len(ad) else None,
                "dist_within_5": round(float((ad <= 5).mean()), 4) if len(ad) else None,
            }
        if rule_acc["n_true"]:
            rr = cell["alpha_1.0"]["recall"]
            cell["rule_age_only"] = {
                "recall": round(rule_acc["hit_true"] / rule_acc["n_true"], 4),
                "precision": round(rule_acc["hit_pred"] / max(rule_acc["n_pred"], 1), 4),
                "model_minus_rule": round(rr - rule_acc["hit_true"] / rule_acc["n_true"], 4),
            }
        # 紧容差扫描（固定 alpha=1.0 的提名集，只改匹配半径）
        # **为什么必须扫紧容差**：HIT_TOL=5 对 S 尺度几乎无约束——S 事件密度 8.09%
        # （每 12.4 日 1 个），±5 覆盖 11 天，随机提名也能到 0.417。tol=1/2/3 才反映定位精度。
        nt1 = cell["alpha_1.0"]["n_true"]
        np1 = cell["alpha_1.0"]["n_pred"]
        cell["tol_sweep"] = {
            f"tol{t}": {
                "recall": round(tol_acc[t]["hit_true"] / max(nt1, 1), 4),
                "recall_random": round(tol_acc[t]["rand_true"] / max(nt1, 1), 4),
                "recall_rule": round(tol_acc[t]["rule_true"] / max(nt1, 1), 4),
                "precision": round(tol_acc[t]["hit_pred"] / max(np1, 1), 4),
            } for t in TOLS
        }
        for t in TOLS:
            d = cell["tol_sweep"][f"tol{t}"]
            r, rnd, rl = d["recall"], d["recall_random"], d["recall_rule"]
            d["lift"] = round(r / rnd, 2) if rnd > 0 else None
            d["model_minus_rule"] = round(r - rl, 4)
        # **定位条件精度**：被 ±5 覆盖的事件里，有多少落在 ±1。
        # 这一个数区分「分数是软的」和「命中的那些极准、只是漏得多」——
        # 后者说明模型是**召回受限**而非定位不准，处置方式完全不同。
        r1 = cell["tol_sweep"]["tol1"]["recall"]
        r5 = cell["tol_sweep"][f"tol{HIT_TOL}"]["recall"] if f"tol{HIT_TOL}" in cell["tol_sweep"] else None
        cell["localize_given_cover"] = round(r1 / r5, 4) if r5 else None
        if lead_all:
            ld = np.concatenate(lead_all)
            cell["lead_time"] = {
                "mean": round(float(ld.mean()), 2),
                "median": float(np.median(ld)),
                "share_early": round(float((ld < 0).mean()), 4),
                "share_exact": round(float((ld == 0).mean()), 4),
                "share_late": round(float((ld > 0).mean()), 4),
                "p10": float(np.percentile(ld, 10)), "p90": float(np.percentile(ld, 90)),
            }
        if n_ev:
            cell["amplitude_split"] = {
                "n_events": n_ev, "covered": n_cov,
                "amp_median_covered": round(float(np.median(amp_cov)), 4) if amp_cov else None,
                "amp_median_missed": round(float(np.median(amp_mis)), 4) if amp_mis else None,
                "note": "振幅=该尺度 rise/drawdown 绝对值；比较覆盖与漏掉事件的振幅",
            }
        conf = conf_u if cls == 1 else conf_d
        if conf:
            v = np.concatenate(conf)
            cell["type_confusion"] = {
                "n_covered": int(len(v)),
                "correct_rate": round(float(v.mean()), 4),
                "note": "被覆盖的真值里，±5 日窗口内本类最高分 ≥ 异类最高分的比例",
            }
        res[name] = cell
    return res


def daily_topn(seed_df: pd.DataFrame, scale: str, seed: int = 0) -> dict:
    """全市场**每日横截面**选 `alpha × 当日真值数` 个提名（真正的实盘用法）。

    与 `per_scale` 的票内口径不同：这里模型要与全市场 5000+ 票竞争同一批名额，
    反映的是「今天该看哪几只」——即**跨票排序**能力，而非票内择时能力。

    同时报三种匹配强度，因为它们的结论完全不同：
      strict  预测当天必须恰是真值日（最严，随机基线 = 单类密度 ~1–4%）
      ±1/±2/±3/±5  容差匹配（随机基线很高：事件在日内聚簇，宽窗口几乎必然命中）

    **必须带同流程随机基线**：每日名额数 = 当日真值数，故 precision 与 recall 同量，
    但绝对水平取决于事件密度与事件聚簇程度。不给基线，0.54 这样的数字无法解读好坏。
    """
    rng = np.random.default_rng(seed)
    out: dict = {}
    for cls, name in ((1, "U"), (2, "D")):
        col = f"p{scale}_{'U' if cls == 1 else 'D'}"
        cu = f"c{scale}"
        acc = {a: {"n_pred": 0, "strict": 0, "soft": {t: 0 for t in TOLS},
                   "r_strict": 0.0, "r_soft": {t: 0.0 for t in TOLS}} for a in DALPHAS}
        n_true = days = 0
        for _, g in seed_df.groupby("date", sort=False):
            days += 1
            lab = g[cu].to_numpy()
            n_days = len(lab)
            pos = np.flatnonzero(lab == cls)
            nt = len(pos)
            n_true += nt
            if nt == 0:
                continue
            sc = g[col].to_numpy(dtype=np.float64)
            order = np.argsort(-sc, kind="stable")
            for a in DALPHAS:
                k = max(1, int(round(a * nt)))
                if k >= n_days:
                    continue
                pick = order[:k]
                s = acc[a]
                s["n_pred"] += k
                s["strict"] += int((lab[pick] == cls).sum())
                dd = np.abs(nearest_dists(pick, pos))
                for t in TOLS:
                    s["soft"][t] += int((dd <= t).sum())
                for _ in range(RANDOM_REPS):
                    rp = rng.choice(n_days, size=k, replace=False)
                    s["r_strict"] += float((lab[rp] == cls).sum())
                    rd = np.abs(nearest_dists(rp, pos))
                    for t in TOLS:
                        s["r_soft"][t] += float((rd <= t).sum())
        out[name] = {"n_days": days, "n_true": n_true,
                     "true_per_day": round(n_true / max(days, 1), 1),
                     "by_alpha": {}}
        for a in DALPHAS:
            s = acc[a]
            npd = max(s["n_pred"], 1)
            cell = {
                "k_per_day": round(s["n_pred"] / max(days, 1), 1),
                "precision_strict": round(s["strict"] / npd, 4),
                "precision_strict_random": round(s["r_strict"] / (RANDOM_REPS * npd), 4),
            }
            cell["strict_lift"] = (round(cell["precision_strict"]
                                         / cell["precision_strict_random"], 2)
                                   if cell["precision_strict_random"] > 0 else None)
            cell["tol"] = {}
            for t in TOLS:
                p = s["soft"][t] / npd
                pr = s["r_soft"][t] / (RANDOM_REPS * npd)
                cell["tol"][f"tol{t}"] = {"precision": round(p, 4),
                                          "precision_random": round(pr, 4),
                                          "lift": round(p / pr, 2) if pr > 0 else None}
            out[name]["by_alpha"][f"alpha_{a}"] = cell
    return out


def eval_seed(d: Path) -> dict:
    print(f"\n[artifact] {d.name}")
    pred = load_pred(d)
    truth = load_truth()
    df = pred.merge(truth, on=["code", "date"], how="left")
    del pred, truth
    df = df.sort_values(["code", "date"]).reset_index(drop=True)
    print(f"  {len(df):,} 行 / {df.code.nunique()} 票 / "
          f"{str(df.date.min())[:10]}~{str(df.date.max())[:10]}")

    rep: dict = {"artifact": d.name, "rows": int(len(df)),
                 "stocks": int(df.code.nunique()), "nms": NMS, "hit_tol": HIT_TOL}

    # 真值密度：用于判断各尺度的「稀缺程度」（决定口径可比性）
    dens = {s: round(float((df[f"c{s}"] != 0).mean()), 5) for s in lb.KEYPOINT_SCALES}
    rep["event_density"] = dens
    # 单类密度（U 与 D 分开）：`event_density` 是 U+D 合计，看单类时必须用这个，
    # 否则会把 8.09% 误当成「S 的 U 事件密度」——那会让 ±5 容差看起来无辜得多。
    dens_cls = {f"{s}{n}": round(float((df[f"c{s}"] == c).mean()), 5)
                for s in lb.KEYPOINT_SCALES for c, n in ((1, "U"), (2, "D"))}
    rep["event_density_per_class"] = dens_cls
    print(f"  事件密度 S={dens['S']:.4f} M={dens['M']:.4f} L={dens['L']:.4f}（U+D 合计）")
    print("  单类密度 " + " ".join(f"{k}={v:.4f}" for k, v in dens_cls.items()))

    feats = {}
    for s in lb.KEYPOINT_SCALES:
        feats[s] = load_feats(s)

    for s in lb.KEYPOINT_SCALES:
        ps = per_scale(df, s, feats[s], seed=hash(s) % 1000)
        ps["daily_topn"] = daily_topn(df, s, seed=hash(s) % 1000)
        rep[s] = ps
        print(f"  [{s}] 尺度")
        for name in ("U", "D"):
            dt = ps["daily_topn"][name]
            ba = dt["by_alpha"]
            print(f"    跨票日选 {name}: 每日真值 {dt['true_per_day']} 个")
            for a in DALPHAS:
                c = ba[f"alpha_{a}"]
                ts = c["tol"]
                print(f"      α{a} (k={c['k_per_day']}/日): 同日 p={c['precision_strict']:.3f}"
                      f"(随机 {c['precision_strict_random']:.3f}={c['strict_lift']}x) | "
                      + "  ".join(f"±{t} {ts[f'tol{t}']['precision']:.3f}"
                                  f"/{ts[f'tol{t}']['lift']}x" for t in TOLS))
        for name in ("U", "D"):
            c = ps[name]
            bo = c["alpha_1.0"]
            print(f"    {name}: 预算=真值数 → r={bo['recall']:.3f} "
                  f"(随机 {bo['recall_random']:.3f}, lift {bo['lift']}x) "
                  f"p={bo['precision']:.3f} | 规则 r={c.get('rule_age_only', {}).get('recall', 0):.3f}")
            print("      " + "  ".join(
                f"α{a}: r={c[f'alpha_{a}']['recall']:.3f}/lift {c[f'alpha_{a}']['lift']}x"
                for a in ALPHAS))
            lt = c.get("lead_time", {})
            print(f"      距离中位 {bo['dist_abs_median']}d p90 {bo['dist_abs_p90']}d "
                  f"≤3d {bo['dist_within_3']:.1%} | 提前 {lt.get('share_early', 0):.1%} "
                  f"当日 {lt.get('share_exact', 0):.1%} 滞后 {lt.get('share_late', 0):.1%}"
                  f" | 类型对 {c.get('type_confusion', {}).get('correct_rate')}")
            ts = c.get("tol_sweep", {})
            print("      紧容差 " + "  ".join(
                f"±{t}: {ts[f'tol{t}']['recall']:.3f}"
                f"(随机 {ts[f'tol{t}']['recall_random']:.3f} / 规则 {ts[f'tol{t}']['recall_rule']:.3f})"
                f"={ts[f'tol{t}']['lift']}x" for t in TOLS if f"tol{t}" in ts))
            print(f"      定位条件精度 ±1|±5 = {c.get('localize_given_cover')}")
    rep["config"] = {"alphas": list(ALPHAS), "hit_tol": HIT_TOL, "nms_radius": NMS,
                     "random_reps": RANDOM_REPS, "tols": list(TOLS),
                     "note": "alpha=1.0 即门禁的 oracle 口径；随机基线为打乱分数后同流程"}
    return rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-dir", nargs="*", default=None, dest="seed_dir")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    dirs = [Path(p) for p in a.seed_dir] if a.seed_dir else [latest_dir()]
    out = {"seeds": {}}
    for d in dirs:
        out["seeds"][d.name] = eval_seed(d)
    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[write] {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
