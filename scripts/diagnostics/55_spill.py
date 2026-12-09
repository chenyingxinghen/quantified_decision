"""外溢预算的解剖：那 26% 能不能收回来（`03` §14.13）。

## 要回答的问题

§14.12 测出 S-U 有 26.2% 的名额落在「10 日外、附近无事件」的区域（外溢）。
用户的问题是「这 26% 怎么挖」。挖不挖得动，取决于一个此前没测过的量：

    **未覆盖事件在 ±5 内的最高分，离「票内第 k 名」这个门槛差多少？**

    ratio = max(score[事件±TOL]) / score[票内第 k 名]

- ratio 中位 ≈ 0.9 → 差一口气。降底薪 / 加 U 权重就能把它推过门槛，属于**可挖**。
- ratio 中位 ≈ 0.5 → 差一个数量级。说明该事件附近根本没有信号，属于**不可挖**，
  只能靠加特征（信息增量）。

## 三组对照

    A 外溢画像      外溢提名到最近真值的距离、票内分数分位、与第 k 名的比值
    B 未覆盖事件    它的 ratio（缺口有多大）
    C 已覆盖事件    同一 ratio 作对照（应 ≈ 1 或 >1）

## 外加两条

## D 预算边际曲线

固定 k 是 oracle 预算（实盘不可知）。真正该问的是「多给/少给预算的边际收益」：
k × {0.5, 0.75, 1, 1.5, 2, 3} 下的 recall / precision / 外溢占比。
若 k×1.5 能大幅提 recall 而 precision 只小降，则「加预算」比「改模型」便宜。

## E 可分性（**决定性**）

外溢点是票内顶尖分（分位 0.005–0.06），不是凑数。要判断「能不能挖」，本质是问：

    **外溢点与真事件点，在现有特征上可分吗？**

- 单特征 AUC 明显 > 0.5 → 信息在，模型没学到 → 加特征/加权**能挖**；
- 单特征 AUC ≈ 0.5 → 两者同分布，模型只是"看到 U 形就给高分" → **挖不动**，
  必须引入新信息（新特征、更长历史、或换标签语义）。

用法：
    python scripts/diagnostics/55_spill.py
    python scripts/diagnostics/55_spill.py --seed-dir artifacts/models/stage_keypoint/<dir>
"""
from __future__ import annotations

import argparse
import glob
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
nearest_dists, budget_k, nms_pick = (m49.nearest_dists, m49.budget_k, m49.nms_pick)

ART = cfg.ROOT / "artifacts" / "models" / "stage_keypoint"
KP = cfg.LABELS_DIR / "keypoint"
OUT = cfg.META_DIR / "stage_keypoint_spill.json"
TOL = 5                  # 命中半径（与门禁一致）
NMS = 10                 # §14.12 实测的最优半径；外溢解剖用新口径
SPILL = 10               # 距真值 >SPILL 视为外溢
KMULT = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0)   # 预算边际曲线：k 的倍数
# 可分性用的关键点特征（同尺度），全部是因果可算的
FEAT_TAIL = ("age_from_low", "rise_from_low", "age_from_high",
             "drawdown_from_high", "dir", "retr_ratio")


def load_feats(scale: str) -> dict[str, dict[str, np.ndarray]]:
    """按票预切特征，供 E 部分做可分性测试。"""
    fs = sorted(glob.glob(str(KP / "keypoint_val_batch*.parquet")))
    cols = ["code", "date"] + [f"{c}_{scale}" for c in FEAT_TAIL]
    d = pd.concat([pd.read_parquet(f, columns=cols) for f in fs], ignore_index=True)
    d = d.sort_values(["code", "date"])
    out: dict[str, dict[str, np.ndarray]] = {}
    for code, g in d.groupby("code", sort=False):
        out[str(code)] = {c: g[f"{c}_{scale}"].to_numpy(np.float64) for c in FEAT_TAIL}
    return out


def auc_of(x: np.ndarray, pos: np.ndarray) -> float | None:
    """单特征 AUC（Mann-Whitney）；pos 为 1 的样本应得高分才算有区分力。"""
    ok = np.isfinite(x)
    x, pos = x[ok], pos[ok]
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 < 50 or n0 < 50:
        return None
    rk = pd.Series(x).rank().to_numpy()
    a = (rk[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    return round(float(max(a, 1 - a)), 4)     # 取绝对值方向，AUC 与 1-AUC 对称


def pct(v, q):
    return round(float(np.percentile(v, q)), 4) if len(v) else None


def one_cell(df: pd.DataFrame, scale: str, cls: int,
             feats: dict[str, dict[str, np.ndarray]] | None = None) -> dict:
    cu, col = f"c{scale}", f"p{scale}_{'U' if cls == 1 else 'D'}"
    spill_dist: list[int] = []
    spill_ratio: list[float] = []        # 外溢提名分数 / 票内第 k 名分数
    spill_rank: list[float] = []         # 外溢提名的票内百分位（0=最高）
    cov_ratio: list[float] = []          # 已覆盖事件：±TOL 内最高分 / 第 k 名
    unc_ratio: list[float] = []          # 未覆盖事件：同上
    n_cov = n_unc = 0
    n_pred = n_spill = 0
    # D 预算边际：倍数 → (提名数, 覆盖事件数, 外溢数)
    th = {m: {"n_pred": 0, "hit": 0, "spill": 0} for m in KMULT}
    n_true = 0
    # E 可分性：gather 外溢点 / 事件点的特征值
    feat_spill: dict[str, list[np.ndarray]] = {c: [] for c in FEAT_TAIL}
    feat_event: dict[str, list[np.ndarray]] = {c: [] for c in FEAT_TAIL}
    for code, g in df.groupby("code", sort=False):
        lab = g[cu].to_numpy()
        t_idx = np.flatnonzero(lab == cls)
        if len(t_idx) == 0:
            continue
        score = g[col].to_numpy(dtype=np.float64)
        n = len(score)
        k = budget_k(n, 1.0, len(t_idx))
        if k == 0:
            continue
        n_true += len(t_idx)
        p_idx = nms_pick(score, k, tol=NMS)
        if len(p_idx) == 0:
            continue
        n_pred += len(p_idx)
        thr_k = float(np.sort(score)[::-1][k - 1])      # 票内第 k 名分数

        d_true = np.abs(nearest_dists(t_idx, p_idx))
        d_pred = np.abs(nearest_dists(p_idx, t_idx))
        covered = d_true <= TOL
        n_cov += int(covered.sum())
        n_unc += int((~covered).sum())

        # A 外溢画像
        sp = d_pred > SPILL
        if sp.any():
            n_spill += int(sp.sum())
            spill_dist.extend(d_pred[sp].tolist())
            order = np.sort(score)
            pos = np.searchsorted(order, score[p_idx[sp]], side="left")
            spill_rank.extend((1.0 - pos / n).tolist())
            if thr_k > 0:
                spill_ratio.extend((score[p_idx[sp]] / thr_k).tolist())

        # B/C 未覆盖 vs 已覆盖事件的缺口
        for t, cv in zip(t_idx, covered):
            lo, hi = max(0, t - TOL), min(n, t + TOL + 1)
            best = float(score[lo:hi].max())
            if thr_k <= 0:
                continue
            (cov_ratio if cv else unc_ratio).append(best / thr_k)

        # E 可分性取样：外溢提名 vs 被覆盖事件当天
        fg = feats.get(str(code)) if feats is not None else None
        if fg is not None and len(next(iter(fg.values()))) == n:
            if sp.any():
                for c in FEAT_TAIL:
                    feat_spill[c].append(fg[c][p_idx[sp]])
            ev = t_idx[covered]
            if len(ev):
                for c in FEAT_TAIL:
                    feat_event[c].append(fg[c][ev])

        # D 预算边际曲线：k 的倍数
        for m in KMULT:
            kk = max(1, int(round(k * m)))
            p2 = nms_pick(score, kk, tol=NMS)
            if len(p2) == 0:
                continue
            s = th[m]
            s["n_pred"] += len(p2)
            # recall 分子必须是「被覆盖的事件数」
            s["hit"] += int((np.abs(nearest_dists(t_idx, p2)) <= TOL).sum())
            s["spill"] += int((np.abs(nearest_dists(p2, t_idx)) > SPILL).sum())

    def pq(v, name):
        return {f"{name}_p10": pct(v, 10), f"{name}_p25": pct(v, 25),
                f"{name}_p50": pct(v, 50), f"{name}_p75": pct(v, 75),
                f"{name}_p90": pct(v, 90)} if len(v) else {}

    res = {
        "n_pred": n_pred, "n_true": n_true, "n_spill": n_spill,
        "spill_share": round(n_spill / max(n_pred, 1), 4),
        "coverage": round(n_cov / max(n_true, 1), 4),
        "A_spill": {
            "n": n_spill,
            **{k: v for k, v in pq(spill_dist, "dist").items()},
            **{k: v for k, v in pq(spill_rank, "rank_pct").items()},
            **{k: v for k, v in pq(spill_ratio, "score_over_kth").items()},
        },
        "B_uncovered": {**{"n": len(unc_ratio)}, **pq(unc_ratio, "ratio")},
        "C_covered": {**{"n": len(cov_ratio)}, **pq(cov_ratio, "ratio")},
        "D_budget": {},
        "E_separable": {},
    }
    # 未覆盖事件的缺口分级：ratio 落在哪一档
    if unc_ratio:
        u = np.asarray(unc_ratio)
        res["B_uncovered"]["share_ratio_ge_0.95"] = round(float((u >= 0.95).mean()), 4)
        res["B_uncovered"]["share_ratio_ge_0.8"] = round(float((u >= 0.8).mean()), 4)
        res["B_uncovered"]["share_ratio_lt_0.5"] = round(float((u < 0.5).mean()), 4)
    for m in KMULT:
        s = th[m]
        npd = max(s["n_pred"], 1)
        res["D_budget"][f"k_x{m}"] = {
            "pred_per_event": round(s["n_pred"] / max(n_true, 1), 3),
            "recall": round(s["hit"] / max(n_true, 1), 4),
            "precision": round(s["hit"] / npd, 4),
            "spill_share": round(s["spill"] / npd, 4),
        }
    # E 可分性：外溢点(1) vs 事件点(0)，单特征 AUC + 分数自身作参照
    for c in FEAT_TAIL:
        if not feat_spill[c] or not feat_event[c]:
            continue
        xs = np.concatenate(feat_spill[c])
        xe = np.concatenate(feat_event[c])
        a = auc_of(np.concatenate([xs, xe]),
                   np.concatenate([np.ones(len(xs), bool), np.zeros(len(xe), bool)]))
        res["E_separable"][c] = a
    return res


def one_seed(d: Path) -> dict:
    print(f"\n[artifact] {d.name}")
    pred = load_pred(d)
    truth = load_truth()
    df = pred.merge(truth, on=["code", "date"], how="left")
    del pred, truth
    # fwd 不需要：本节只看分数与位置结构
    df = df.sort_values(["code", "date"]).reset_index(drop=True)
    print(f"  {len(df):,} 行 / {df.code.nunique()} 票 / NMS={NMS} TOL={TOL}")
    rep: dict = {"artifact": d.name, "nms": NMS, "tol": TOL, "spill_thresh": SPILL,
                 "kmult": list(KMULT), "per_scale": {}}
    for s in lb.KEYPOINT_SCALES:
        print(f"  [feat] 读取 {s} 尺度特征")
        feats = load_feats(s)
        rep["per_scale"][s] = {}
        for cls, name in ((1, "U"), (2, "D")):
            r = one_cell(df, s, cls, feats)
            rep["per_scale"][s][name] = r
            a, b, c = r["A_spill"], r["B_uncovered"], r["C_covered"]
            print(f"  [{s}-{name}] 覆盖 {r['coverage']:.3f} | 外溢占 {r['spill_share']:.1%}")
            print(f"      外溢: 距真值中位 {a.get('dist_p50')}d (p90 {a.get('dist_p90')}) "
                  f"票内分位 {a.get('rank_pct_p50')} "
                  f"分数/第k名 {a.get('score_over_kth_p50')}")
            print(f"      未覆盖事件缺口 ratio 中位 {b.get('ratio_p50')} "
                  f"(p10 {b.get('ratio_p10')}) | ≥0.95 占 {b.get('share_ratio_ge_0.95')} "
                  f"<0.5 占 {b.get('share_ratio_lt_0.5')}")
            print(f"      已覆盖事件 ratio 中位 {c.get('ratio_p50')}")
            print("      预算边际: " + "  ".join(
                f"k×{m}: r={r['D_budget'][f'k_x{m}']['recall']:.3f}"
                f"/p={r['D_budget'][f'k_x{m}']['precision']:.3f}"
                f"/提名{r['D_budget'][f'k_x{m}']['pred_per_event']:.2f}"
                for m in KMULT))
            print("      可分性 AUC(外溢 vs 事件): " + "  ".join(
                f"{k}={v}" for k, v in r["E_separable"].items()))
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
