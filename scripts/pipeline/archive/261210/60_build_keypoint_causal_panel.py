"""构建因果关键点标签 v2-causal 面板（已归档：docs/archive/2026-12-08/05_关键点标签因果化.md）。

产出（`data/labels/keypoint_causal/`）：
    keypoint_{split}_batch{NN}.parquet
    列：code / date / c{S,M,L}（argmax 0=N 1=U 2=D）/ y{scale}_{N,U,D}（软目标）

口径要点：
1. **split 独立生成**：Train 序列截断到 `--train-end`，Val 截断到 `--val-end`。
   含事后标注的标签不能跨集合边界复用（01 §5），否则 Train 末端会偷看 Val 价格。
2. 三尺度各自标注，同一日可不同类（03 §2.3）。不存 16 类互斥编码。
3. 软目标 α=0.3、r=clip(round(T/10),1,5)，由 `core.labels.keypoints` 实现。
4. 特征为纯因果代理，按批独立计算（窗口不跨票），进 `keypoint_features_{split}.parquet`。

性能：标签 6000 票 × 3 尺度单遍 zigzag；特征按 800 票一批向量化。
预估值 < 3 min（实测见脚本尾部打印），无夜间任务。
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
from config import pipeline as cfg  # noqa: E402
from core.labels.keypoints_causal import keypoint_labels_causal  # noqa: E402
from core.features.keypoint import build_keypoint_features, feature_names  # noqa: E402

OUT_DIR = cfg.LABELS_DIR / "keypoint_causal"
CALIB = cfg.META_DIR / "keypoint_scale_calib_causal.json"
COLS = ["code", "date", "high", "low", "close", "preclose", "nav", "is_suspended"]

SOFT_COLS = [f"y{s}_{c}" for s in lb.KEYPOINT_SCALES for c in lb.KEYPOINT_CLASSES]
CODE_COLS = [f"c{s}" for s in lb.KEYPOINT_SCALES]


def _load_calib() -> dict[str, float]:
    if not CALIB.exists():
        raise SystemExit(f"缺少标定文件 {CALIB}；先跑 scripts/pipeline/59_calibrate_keypoint_causal.py")
    obj = json.loads(CALIB.read_text(encoding="utf-8"))
    ks = {s: float(obj["k"][s]) for s in lb.KEYPOINT_SCALES}
    if any(v <= 0 for v in ks.values()):
        raise SystemExit(f"k_k 未标定: {ks}")
    if not (ks["S"] < ks["M"] < ks["L"]):
        raise SystemExit(f"k_k 非单调递增: {ks}（尺度档位无效）")
    return ks


def _read(start: str, end: str) -> pd.DataFrame:
    parts = []
    for y in range(int(start[:4]), int(end[:4]) + 1):
        p = cfg.CLEAN_DIR / f"daily_{y}.parquet"
        if p.exists():
            parts.append(pd.read_parquet(p, columns=COLS,
                                         filters=[("date", ">=", start), ("date", "<=", end)]))
    if not parts:
        raise SystemExit("clean 数据缺失")
    df = pd.concat(parts, ignore_index=True)
    df = df.drop_duplicates(["code", "date"], keep="last")
    return df.sort_values(["code", "date"]).reset_index(drop=True)


def _atr(g: pd.DataFrame) -> np.ndarray:
    h = g["high"].to_numpy(float)
    lo = g["low"].to_numpy(float)
    c = g["close"].to_numpy(float)
    pre = g["preclose"].to_numpy(float)
    tr = np.maximum.reduce([h - lo, np.abs(h - pre), np.abs(lo - pre)])
    return (pd.Series(tr).rolling(lb.ATR_WIN, min_periods=int(lb.ATR_WIN * 0.8))
            .mean().to_numpy())


def _labels_for_stock(g: pd.DataFrame, ks: dict[str, float]) -> pd.DataFrame:
    n = len(g)
    y = np.zeros((n, len(SOFT_COLS)), dtype=np.float32)
    cls = np.zeros((n, len(CODE_COLS)), dtype=np.int8)
    res = keypoint_labels_causal(g["nav"].to_numpy(float), g["close"].to_numpy(float),
                          _atr(g), k_by_scale=ks)
    for si, s in enumerate(lb.KEYPOINT_SCALES):
        yy = res[s]["y"]
        base = si * len(lb.KEYPOINT_CLASSES)
        y[:, base:base + 3] = yy
        cls[:, si] = yy.argmax(axis=1).astype(np.int8)
    out = pd.DataFrame(y, columns=SOFT_COLS)
    for si, s in enumerate(lb.KEYPOINT_SCALES):
        out[f"c{s}"] = cls[:, si]
    out.insert(0, "date", g["date"].to_numpy())
    out.insert(0, "code", g["code"].to_numpy())
    return out


def _class_stats(lab: pd.DataFrame, split: str) -> dict:
    n = len(lab)
    stats = {}
    for s in lb.KEYPOINT_SCALES:
        col = f"c{s}"
        vc = lab[col].value_counts().to_dict()
        stats[s] = {
            "N": int(vc.get(0, 0)), "U": int(vc.get(1, 0)), "D": int(vc.get(2, 0)),
            "U_rate": round(float((lab[col] == 1).mean()), 4),
            "D_rate": round(float((lab[col] == 2).mean()), 4),
        }
        soft_n = float(lab[f"y{s}_N"].mean())
        stats[s]["N_soft_share"] = round(soft_n, 4)
    stats["rows"] = int(n)
    stats["split"] = split
    return stats


def _gate(stats: dict) -> dict:
    """§6.1-3/4 判定。

    正例率区间按实测结构定：S≈3.6%、M≈1.9%、L≈1.0%。核心不是绝对百分比，
    而是三件事——每类样本够、三尺度严格递减（粗尺度更稀疏）、N 软份额够高。
    """
    g = {}
    for s in lb.KEYPOINT_SCALES:
        st = stats[s]
        g[f"{s}_min_class"] = min(st["U"], st["D"])
        g[f"{s}_min_class_ok"] = min(st["U"], st["D"]) >= 5000
        g[f"{s}_rate_ok"] = all(0.005 <= st[k] <= 0.08 for k in ("U_rate", "D_rate"))
        g[f"{s}_N_ok"] = st["N_soft_share"] >= 0.70

    u = [stats[s]["U_rate"] for s in lb.KEYPOINT_SCALES]
    d = [stats[s]["D_rate"] for s in lb.KEYPOINT_SCALES]
    g["rate_monotone"] = all(a > b for a, b in zip(u[:-1], u[1:])) and \
        all(a > b for a, b in zip(d[:-1], d[1:]))
    g["all_ok"] = all(v for k, v in g.items() if k.endswith("_ok")) and g["rate_monotone"]
    return g


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val"], required=True)
    ap.add_argument("--start", default="2009-03-30")
    ap.add_argument("--train-end", default="2022-12-31")
    ap.add_argument("--val-end", default="2024-12-31")
    ap.add_argument("--val-start", default="2023-01-01")
    ap.add_argument("--batch", type=int, default=800)
    ap.add_argument("--no-features", action="store_true")
    a = ap.parse_args()

    # 生成区间：标签需要从头累积的完整序列（含此前历史），否则月末边界会错。
    # 输出区间：只落盘属于本 split 的行（01 §5 的 Train/Val 切分）。
    gen_end = a.train_end if a.split == "train" else a.val_end
    out_start = a.start if a.split == "train" else a.val_start
    ks = _load_calib()
    t0 = time.time()

    df = _read(a.start, gen_end)
    codes = np.sort(df["code"].unique())
    n_stocks = len(codes)
    print(f"[{a.split}] 生成区间 {a.start}~{gen_end} / 输出 >= {out_start} / "
          f"{len(df):,} 行 / {n_stocks} 票 / k={ks}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUT_DIR.glob(f"keypoint_{a.split}_batch*.parquet"):
        old.unlink()

    t_lab = t_feat = 0.0
    total_rows = 0
    stats_all: dict | None = None
    batches = [codes[i:i + a.batch] for i in range(0, n_stocks, a.batch)]

    for bi, chunk in enumerate(batches):
        sub = df[df["code"].isin(chunk)]
        t1 = time.time()
        parts = [_labels_for_stock(g, ks) for _, g in sub.groupby("code", sort=False)]
        lab = pd.concat(parts, ignore_index=True)
        t_lab += time.time() - t1

        if a.no_features:
            out = lab
        else:
            t2 = time.time()
            feats = build_keypoint_features(sub)
            t_feat += time.time() - t2
            out = lab.merge(feats, on=["code", "date"], how="left", sort=False)

        if out_start > a.start:
            out = out[out["date"] >= out_start]
        if len(out) == 0:
            print(f"  batch {bi:02d}: 输出区间内无数据，跳过")
            continue

        path = OUT_DIR / f"keypoint_{a.split}_batch{bi:02d}.parquet"
        out.to_parquet(path, index=False)
        total_rows += len(out)

        if stats_all is None:
            stats_all = {s: {"N": 0, "U": 0, "D": 0} for s in lb.KEYPOINT_SCALES}
        for s in lb.KEYPOINT_SCALES:
            cnt = np.bincount(out[f"c{s}"].to_numpy(dtype=np.int64), minlength=3)
            stats_all[s]["N"] += int(cnt[0])
            stats_all[s]["U"] += int(cnt[1])
            stats_all[s]["D"] += int(cnt[2])
        print(f"  batch {bi:02d}: {len(out):,} 行  {time.time()-t1:.1f}s  -> {path.name}")

    stats_all["rows"] = total_rows
    stats_all["split"] = a.split
    for s in lb.KEYPOINT_SCALES:
        stats_all[s]["U_rate"] = round(stats_all[s]["U"] / max(total_rows, 1), 4)
        stats_all[s]["D_rate"] = round(stats_all[s]["D"] / max(total_rows, 1), 4)
        stats_all[s]["N_soft_share"] = None

    # 软份额按全量重算（跨批累积无法直接平均）
    if not a.no_features:
        n_soft = {s: 0.0 for s in lb.KEYPOINT_SCALES}
        cnt = 0
        for p in sorted(OUT_DIR.glob(f"keypoint_{a.split}_batch*.parquet")):
            d = pd.read_parquet(p, columns=[f"y{s}_N" for s in lb.KEYPOINT_SCALES])
            for s in lb.KEYPOINT_SCALES:
                n_soft[s] += float(d[f"y{s}_N"].sum())
            cnt += len(d)
        for s in lb.KEYPOINT_SCALES:
            stats_all[s]["N_soft_share"] = round(n_soft[s] / max(cnt, 1), 4)

    gate = _gate(stats_all)
    stats_all["gate"] = gate
    stats_all["k"] = ks
    stats_all["gen_end"] = gen_end
    stats_all["out_start"] = out_start
    (OUT_DIR / f"keypoint_{a.split}_stats.json").write_text(
        json.dumps(stats_all, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[{a.split}] 标签 {t_lab:.1f}s / 特征 {t_feat:.1f}s / 总 {time.time()-t0:.1f}s")
    for s in lb.KEYPOINT_SCALES:
        st = stats_all[s]
        print(f"  {s}: U={st['U']:,}({st['U_rate']:.1%}) D={st['D']:,}({st['D_rate']:.1%}) "
              f"N_soft={st['N_soft_share']:.3f}")
    print(f"[{a.split}] gate: " + json.dumps({k: v for k, v in gate.items() if not k.endswith('_min_class')}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
