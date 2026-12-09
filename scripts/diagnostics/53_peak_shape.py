"""峰形诊断：模型把「事件日」和「事件前后几日」区分到了什么程度（`03` §14.11）。

## 要回答的问题

「召回上不去」到底是**优化不够（梯度稀释）**，还是**目标/信息本身不可分**？
两者处置完全相反：前者加权/focal/多训有效，后者只能改标签或改解码。

## 判据

梯度稀释（类不平衡主导）在 CE 上有一个**必然的可观测后果**：模型会向先验收缩，
即输出概率系统性低于真实频率。§14.8.2 已测 `model/soft = 0.90–1.23`（无系统低估），
这一条基本已排除梯度稀释。本脚本补上更直接的证据：**峰形**。

对每一天算「到最近真事件的带符号距离 d」，按 d 分箱统计

    model(d)  模型给该天的概率
    soft(d)   软标签给该天的目标值（模型应有的期望）
    hard(d)   硬标签（只有 d=0 为 1）

若 `model(d) / soft(d)` 在各 d 上接近常数 → 模型把软目标学准了，
剩下的钝化是**软标签自己摊出来的**（目标侧）；
若 model 在 d=0 处被显著压低（比值 <1 且随 |d| 上升）→ 才是梯度稀释式的收缩。

再看 **峰锐度**：`model(0) / mean(model(|d|>=4))` 与软标签的同口径之比。
`soft` 的峰锐度就是「完美优化能做到的上限」，模型越接近它，越说明瓶颈不在训练。

用法：
    python scripts/diagnostics/53_peak_shape.py
    python scripts/diagnostics/53_peak_shape.py --seed-dir artifacts/models/stage_keypoint/<dir>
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
load_pred = m49.load_pred

ART = cfg.ROOT / "artifacts" / "models" / "stage_keypoint"
KP = cfg.LABELS_DIR / "keypoint"
OUT = cfg.META_DIR / "stage_keypoint_peak_shape.json"
DMAX = 6                     # 统计到 ±6 日
FAR = 4                      # |d| >= FAR 视为「底薪」


def load_soft() -> pd.DataFrame:
    """面板里的硬标签 + 软标签目标（`y{s}_{N,U,D}` 是模型应有的期望输出）。"""
    fs = sorted(glob.glob(str(KP / "keypoint_val_batch*.parquet")))
    if not fs:
        raise SystemExit("缺少 val 面板")
    cols = (["code", "date"]
            + [f"c{s}" for s in lb.KEYPOINT_SCALES]
            + [f"y{s}_{c}" for s in lb.KEYPOINT_SCALES for c in lb.KEYPOINT_CLASSES])
    return pd.concat([pd.read_parquet(f, columns=cols) for f in fs], ignore_index=True)


def signed_dist(n: int, t_idx: np.ndarray) -> np.ndarray:
    """每一天到最近真事件的带符号距离（t − j，正=事件在后面），超出 ±DMAX 记 NaN 边界。"""
    j = np.arange(n)
    if len(t_idx) == 0:
        return np.full(n, np.nan)
    k = np.searchsorted(t_idx, j)
    lo = np.clip(k - 1, 0, len(t_idx) - 1)
    hi = np.clip(k, 0, len(t_idx) - 1)
    d_lo = t_idx[lo] - j
    d_hi = t_idx[hi] - j
    d = np.where(np.abs(d_lo) <= np.abs(d_hi), d_lo, d_hi)
    d = np.where(np.abs(d) <= DMAX, d, np.nan)
    return d.astype(float)


def one_seed(d: Path) -> dict:
    print(f"\n[artifact] {d.name}")
    pred = load_pred(d)
    soft = load_soft()
    df = pred.merge(soft, on=["code", "date"], how="left")
    del pred, soft
    df = df.sort_values(["code", "date"]).reset_index(drop=True)
    print(f"  {len(df):,} 行 / {df.code.nunique()} 票")

    rep: dict = {"artifact": d.name, "dmax": DMAX, "far": FAR, "per_scale": {}}
    for s in lb.KEYPOINT_SCALES:
        rep["per_scale"][s] = {}
        for cls, name in ((1, "U"), (2, "D")):
            col = f"p{s}_{name}"
            ycol = f"y{s}_{name}"
            ds, ms, ys = [], [], []
            # 事件日分数的分位数 + 票内 AUC：区分「收缩」与「不可分」
            peak_vals: list[float] = []
            base_vals: list[float] = []
            auc_in: list[float] = []
            rng = np.random.default_rng(0)
            for _, g in df.groupby("code", sort=False):
                c = g[f"c{s}"].to_numpy()
                t_idx = np.flatnonzero(c == cls)
                if len(t_idx) == 0:
                    continue
                sc = g[col].to_numpy(dtype=np.float64)
                dd = signed_dist(len(g), t_idx)
                ok = np.isfinite(dd)
                ds.append(dd[ok])
                ms.append(sc[ok])
                ys.append(g[ycol].to_numpy(dtype=np.float64)[ok])

                ev = sc[np.isfinite(dd) & (dd == 0)]
                bg = sc[np.isfinite(dd) & (np.abs(dd) >= FAR)]
                if len(ev):
                    peak_vals.extend(ev.tolist())
                if len(bg):
                    base_vals.extend(bg.tolist())
                # 票内 AUC（Mann-Whitney），负类抽样以控复杂度
                if len(ev) and len(bg) >= 2:
                    b = bg if len(bg) <= 300 else rng.choice(bg, 300, replace=False)
                    allv = np.concatenate([ev, b])
                    rk = pd.Series(allv).rank().to_numpy()
                    r1 = rk[:len(ev)].sum()
                    a = (r1 - len(ev) * (len(ev) + 1) / 2) / (len(ev) * len(b))
                    auc_in.append(float(a))
            if not ds:
                continue
            dv = np.concatenate(ds)
            mv = np.concatenate(ms)
            yv = np.concatenate(ys)

            prof_model, prof_soft, cnt = {}, {}, {}
            for d0 in range(-DMAX, DMAX + 1):
                m = dv == d0
                cnt[int(d0)] = int(m.sum())
                if m.any():
                    prof_model[int(d0)] = round(float(mv[m].mean()), 5)
                    prof_soft[int(d0)] = round(float(yv[m].mean()), 5)

            base_m = float(mv[np.abs(dv) >= FAR].mean())
            base_y = float(yv[np.abs(dv) >= FAR].mean())
            peak_m = float(mv[dv == 0].mean())
            peak_y = float(yv[dv == 0].mean())

            cell = {
                "n_days": int(len(dv)),
                "profile_model": prof_model,
                "profile_soft": prof_soft,
                "count": cnt,
                "peak_model": round(peak_m, 5),
                "peak_soft": round(peak_y, 5),
                "base_model": round(base_m, 5),
                "base_soft": round(base_y, 5),
                # 峰锐度：d=0 相对 |d|>=FAR 的倍数
                "sharpness_model": round(peak_m / base_m, 2) if base_m > 0 else None,
                "sharpness_soft": round(peak_y / base_y, 2) if base_y > 0 else None,
                # 模型/软标签 在各 d 上的比值：常数 = 学准了；d=0 处 <1 = 被收缩
                "model_over_soft_at_0": round(peak_m / peak_y, 3) if peak_y > 0 else None,
                "model_over_soft_far": round(base_m / base_y, 3) if base_y > 0 else None,
            }
            # **峰值的绝对高度分布**：均值 0.216 若来自「部分天接近 1、部分天接近 0」，
            # 说明信息在、只是被平均；若全部挤在 0.216 附近，才是向均值收缩。
            if peak_vals:
                pv = np.asarray(peak_vals)
                cell["peak_quantiles"] = {
                    "n": int(len(pv)),
                    "p10": round(float(np.percentile(pv, 10)), 4),
                    "p25": round(float(np.percentile(pv, 25)), 4),
                    "p50": round(float(np.percentile(pv, 50)), 4),
                    "p75": round(float(np.percentile(pv, 75)), 4),
                    "p90": round(float(np.percentile(pv, 90)), 4),
                    "share_gt_0.5": round(float((pv > 0.5).mean()), 4),
                    "share_gt_0.8": round(float((pv > 0.8).mean()), 4),
                }
            cell["auc_in_stock"] = (round(float(np.mean(auc_in)), 4) if auc_in else None)
            cell["n_stocks_auc"] = int(len(auc_in))
            # 半高全宽（相对底薪）：model 与 soft 各算一次。
            # **注意**：soft 在 |d| > r 处为 0，故 `sharpness_soft` 的分母是 0，
            # 比值无意义（脚本曾输出 5e5 这类天文数字）。有意义的是 soft 的 FWHM 与
            # 「d=0 相对 d=±(r+1)」这个有限比值，不要引用 sharpness_soft。
            for tag, prof, base in (("model", prof_model, base_m), ("soft", prof_soft, base_y)):
                half = base + (prof.get(0, 0.0) - base) / 2.0
                w = [abs(d0) for d0, v in prof.items() if v >= half]
                cell[f"fwhm_{tag}"] = int(max(w)) if w else None
            rep["per_scale"][s][name] = cell

            pq = cell.get("peak_quantiles") or {}
            print(f"  [{s}-{name}] 峰锐度 model {cell['sharpness_model']}× "
                  f"(soft 在 |d|>r 处为 0，无同口径比值) | FWHM model ±{cell['fwhm_model']}d"
                  f" | model/soft d=0 {cell['model_over_soft_at_0']} | "
                  f"票内 AUC {cell['auc_in_stock']}（{cell['n_stocks_auc']} 票）")
            if pq:
                print(f"      事件日分数分位 p10 {pq['p10']:.3f} p50 {pq['p50']:.3f} "
                      f"p90 {pq['p90']:.3f} | >0.5 占 {pq['share_gt_0.5']:.1%} "
                      f">0.8 占 {pq['share_gt_0.8']:.1%}")
            print("      d   " + "".join(f"{d0:>7}" for d0 in range(-DMAX, DMAX + 1)))
            print("      model" + "".join(f"{prof_model.get(d0, float('nan')):>7.3f}"
                                         for d0 in range(-DMAX, DMAX + 1)))
            print("      soft " + "".join(f"{prof_soft.get(d0, float('nan')):>7.3f}"
                                         for d0 in range(-DMAX, DMAX + 1)))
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
