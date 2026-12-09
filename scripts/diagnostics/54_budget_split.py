"""固定预算下名额去哪了：一个事件吃掉几个提名？（`03` §14.12）

## 要回答的机制问题

§14.11 发现模型输出是**右偏 6 日长尾**。但「形状」为什么会影响召回？
召回是在**固定预算 k**（= 该票真值事件数）下按分数降序取前 k 个、再过 NMS。
所以真正的问题是：**这 k 个名额，最后分给了多少个不同的事件？**

预算守恒给出一个恒等式：

    k_total = 覆盖到的事件数 × (名额/事件 的均值)

若 `名额/事件 = 1`，则 recall = 命中事件数 / 事件数 ≈ 1。若一个事件因为尾巴宽
而吃掉 m 个名额（m>1），则同样 k 只能覆盖 n/m 个事件，**recall 上限就是 1/m**。
这不是「模型指错」，而是「同一段被点了两次」。

本脚本测三件事：

    A. count 分布      每个真事件在 ±10 日内被分配了几个提名（0 / 1 / 2 / 3+）
    B. 重复提名间隔    count>=2 的那些提名之间相隔几天（应 ≈ 尾巴长度）
    C. NMS 半径扫描    tol ∈ {5,6,7,8,10,12} 下的 recall（同预算）。**决定性实验**：
                       若加大半径能把 m 压回 1 且 recall 上升，则根因就是「NMS 太窄」；
                       若 recall 反而降，说明事件本身间隔就短，合并会误伤。
    D. oracle 上界     每事件只保留最高分的一个提名，看 recall 能到多少

用法：
    python scripts/diagnostics/54_budget_split.py
    python scripts/diagnostics/54_budget_split.py --seed-dir artifacts/models/stage_keypoint/<dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import labels as lb  # noqa: E402
from config import pipeline as cfg  # noqa: E402

m49 = import_module("scripts.diagnostics.49_event_accuracy")
load_pred, load_truth = m49.load_pred, m49.load_truth
nearest_dists, budget_k = m49.nearest_dists, m49.budget_k

ART = cfg.ROOT / "artifacts" / "models" / "stage_keypoint"
OUT = cfg.META_DIR / "stage_keypoint_budget_split.json"
TOLS = (5, 6, 7, 8, 10, 12)      # NMS 半径扫描
SCOPE = 10                       # 归属窗口：提名落在真值 ±SCOPE 内才归属该事件
REC_TOL = 5                      # recall 主口径（与门禁一致）


def nms(score: np.ndarray, k: int, tol: int) -> np.ndarray:
    """与生产同实现的 Top-K + NMS；单独放一份是为了能扫任意 tol。"""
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
    return np.sort(np.asarray(picked, dtype=np.int64))


def attribute(p_idx: np.ndarray, t_idx: np.ndarray) -> np.ndarray:
    """把每个提名归属到最近的真事件（无事件则 -1）。返回每个提名对应的事件下标。"""
    if len(t_idx) == 0:
        return np.full(len(p_idx), -1, dtype=np.int64)
    d = nearest_dists(p_idx, t_idx)          # pred − true
    j = np.searchsorted(t_idx, p_idx)
    lo = np.clip(j - 1, 0, len(t_idx) - 1)
    hi = np.clip(j, 0, len(t_idx) - 1)
    pick = np.where(np.abs(p_idx - t_idx[lo]) <= np.abs(t_idx[hi] - p_idx), lo, hi)
    out = pick.astype(np.int64)
    out[np.abs(d) > SCOPE] = -1              # 超出归属窗口：算「无所属」
    return out


def one_cell(df: pd.DataFrame, scale: str, cls: int) -> dict:
    cu, col = f"c{scale}", f"p{scale}_{'U' if cls == 1 else 'D'}"
    tol_acc = {t: {"n_true": 0, "hit": 0, "n_pred": 0, "hitp": 0} for t in TOLS}
    cnt_all = {0: 0, 1: 0, 2: 0, 3: 0}
    gaps: list[int] = []
    per_ev_count: list[int] = []
    oracle = {"n_true": 0, "hit": 0, "n_pred": 0}
    n_stock = 0
    for _, g in df.groupby("code", sort=False):
        lab = g[cu].to_numpy()
        t_idx = np.flatnonzero(lab == cls)
        if len(t_idx) == 0:
            continue
        n_stock += 1
        score = g[col].to_numpy(dtype=np.float64)
        k = budget_k(len(g), 1.0, len(t_idx))
        if k == 0:
            continue
        for t in TOLS:
            p_idx = nms(score, k, t)
            s = tol_acc[t]
            s["n_true"] += len(t_idx)
            s["n_pred"] += len(p_idx)
            d_true = np.abs(nearest_dists(t_idx, p_idx))
            s["hit"] += int((d_true <= REC_TOL).sum())
            s["hitp"] += int((np.abs(nearest_dists(p_idx, t_idx)) <= REC_TOL).sum())
            if t != TOLS[0]:
                continue
            # ---- 只在基准半径（第一个 tol）上做归属分解
            att = attribute(p_idx, t_idx)
            c = np.bincount(att[att >= 0], minlength=len(t_idx))
            per_ev_count.extend(c.tolist())
            for ev, m in enumerate(c):
                cnt_all[min(int(m), 3)] += 1
                if m >= 2:
                    member = np.sort(p_idx[att == ev])
                    gaps.extend(np.diff(member).tolist())
            # oracle：每事件保留离它最近（分数最高）的一个提名
            keep = []
            for ev in range(len(t_idx)):
                m = p_idx[att == ev]
                if len(m):
                    keep.append(int(m[0]))
            keep = np.asarray(sorted(set(keep)), dtype=np.int64)
            oracle["n_true"] += len(t_idx)
            oracle["n_pred"] += len(keep)
            if len(keep):
                oracle["hit"] += int((np.abs(nearest_dists(t_idx, keep)) <= REC_TOL).sum())
    n_ev = max(sum(cnt_all.values()), 1)
    gv = np.asarray(gaps) if gaps else np.empty(0)
    res = {
        "n_stocks": n_stock,
        "by_tol": {f"tol{t}": {
            "n_true": s["n_true"], "n_pred": s["n_pred"],
            "recall": round(s["hit"] / max(s["n_true"], 1), 4),
            "precision": round(s["hitp"] / max(s["n_pred"], 1), 4),
            "pred_per_event": round(s["n_pred"] / max(s["n_true"], 1), 3),
        } for t, s in tol_acc.items()},
        "count_share": {f"c{k_}": round(v / n_ev, 4) for k_, v in cnt_all.items()},
        "pred_per_event_mean": round(float(np.mean(per_ev_count)) if per_ev_count else 0, 3),
        "dup_share_of_budget": round(
            (sum(max(0, c - 1) for c in per_ev_count)) / max(sum(per_ev_count), 1), 4),
        "gap_when_dup": {
            "n": int(len(gv)),
            "p25": float(np.percentile(gv, 25)) if len(gv) else None,
            "p50": float(np.percentile(gv, 50)) if len(gv) else None,
            "p75": float(np.percentile(gv, 75)) if len(gv) else None,
        },
        "oracle_one_per_event": {
            "recall": round(oracle["hit"] / max(oracle["n_true"], 1), 4),
            "n_pred": oracle["n_pred"],
        },
    }
    return res


def one_seed(d: Path) -> dict:
    print(f"\n[artifact] {d.name}")
    pred = load_pred(d)
    truth = load_truth()
    df = pred.merge(truth, on=["code", "date"], how="left")
    del pred, truth
    df = df.sort_values(["code", "date"]).reset_index(drop=True)
    print(f"  {len(df):,} 行 / {df.code.nunique()} 票")
    rep: dict = {"artifact": d.name, "tols": list(TOLS), "rec_tol": REC_TOL,
                 "scope": SCOPE, "per_scale": {}}
    for s in lb.KEYPOINT_SCALES:
        rep["per_scale"][s] = {}
        for cls, name in ((1, "U"), (2, "D")):
            r = one_cell(df, s, cls)
            rep["per_scale"][s][name] = r
            bt = r["by_tol"]
            print(f"  [{s}-{name}] 每事件提名 {r['pred_per_event_mean']} 个，"
                  f"重复占预算 {r['dup_share_of_budget']:.1%}")
            print("      事件被分配提名数: " + "  ".join(
                f"{k_}个 {v:.1%}" for k_, v in r["count_share"].items()))
            g = r["gap_when_dup"]
            if g["n"]:
                print(f"      重复提名间隔 中位 {g['p50']:.0f}d (p25 {g['p25']:.0f} "
                      f"p75 {g['p75']:.0f})")
            print("      NMS 半径扫描 recall@±5: " + "  ".join(
                f"NMS{t} {bt[f'tol{t}']['recall']:.3f}" for t in TOLS)
                + f" | oracle(每事件1个) {r['oracle_one_per_event']['recall']:.3f}")
    return rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-dir", nargs="*", default=None, dest="seed_dir")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    dirs = ([Path(p) for p in a.seed_dir] if a.seed_dir else [m49.latest_dir()])
    out = {"seeds": {}}
    for d in dirs:
        out["seeds"][d.name] = one_seed(d)
    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[write] {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
