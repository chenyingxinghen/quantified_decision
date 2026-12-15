"""构建关键点标签 v2 面板（docs/design/03_关键点趋势标签设计.md）。

产出（`data/labels/keypoint/`）：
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
from core.labels.keypoints import keypoint_labels  # noqa: E402
from core.features.keypoint import build_keypoint_features  # noqa: E402

from core.labels.keypoint_panel import label_gate, load_calibration, read_keypoint_bars, stock_labels
from core.labels.keypoints_causal import keypoint_labels_causal


def main(*, causal=False) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val"], required=True)
    ap.add_argument("--start", default="2009-03-30")
    ap.add_argument("--train-end", default="2022-12-31")
    ap.add_argument("--val-end", default="2024-12-31")
    ap.add_argument("--val-start", default="2023-01-01")
    ap.add_argument("--batch", type=int, default=800)
    ap.add_argument("--no-features", action="store_true")
    a = ap.parse_args()

    if not a.start <= a.train_end < a.val_start <= a.val_end <= cfg.SPLIT["val_end"] or a.batch < 1:
        ap.error("只支持开发期内互不重叠的训练、验证范围，且 batch 须为正")
    variant = "_causal" if causal else ""
    out_dir = cfg.LABELS_DIR / f"keypoint{variant}"
    labeler = keypoint_labels_causal if causal else keypoint_labels

    # 生成区间：标签需要从头累积的完整序列（含此前历史），否则月末边界会错。
    # 输出区间：只落盘属于本 split 的行（01 §5 的 Train/Val 切分）。
    gen_end = a.train_end if a.split == "train" else a.val_end
    out_start = a.start if a.split == "train" else a.val_start
    ks = load_calibration(cfg.META_DIR / f"keypoint_scale_calib{variant}.json")
    t0 = time.time()

    df = read_keypoint_bars(a.start, gen_end)
    codes = np.sort(df["code"].unique())
    n_stocks = len(codes)
    print(f"[{a.split}] 生成区间 {a.start}~{gen_end} / 输出 >= {out_start} / "
          f"{len(df):,} 行 / {n_stocks} 票 / k={ks}")

    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob(f"keypoint_{a.split}_batch*.parquet"):
        old.unlink()

    t_lab = t_feat = 0.0
    total_rows = 0
    stats_all: dict | None = None
    batches = [codes[i:i + a.batch] for i in range(0, n_stocks, a.batch)]

    for bi, chunk in enumerate(batches):
        sub = df[df["code"].isin(chunk)]
        t1 = time.time()
        parts = [stock_labels(g, ks, labeler) for _, g in sub.groupby("code", sort=False)]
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

        path = out_dir / f"keypoint_{a.split}_batch{bi:02d}.parquet"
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
        for p in sorted(out_dir.glob(f"keypoint_{a.split}_batch*.parquet")):
            d = pd.read_parquet(p, columns=[f"y{s}_N" for s in lb.KEYPOINT_SCALES])
            for s in lb.KEYPOINT_SCALES:
                n_soft[s] += float(d[f"y{s}_N"].sum())
            cnt += len(d)
        for s in lb.KEYPOINT_SCALES:
            stats_all[s]["N_soft_share"] = round(n_soft[s] / max(cnt, 1), 4)

    gate = label_gate(stats_all)
    stats_all["gate"] = gate
    stats_all["k"] = ks
    stats_all["gen_end"] = gen_end
    stats_all["out_start"] = out_start
    (out_dir / f"keypoint_{a.split}_stats.json").write_text(
        json.dumps(stats_all, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[{a.split}] 标签 {t_lab:.1f}s / 特征 {t_feat:.1f}s / 总 {time.time()-t0:.1f}s")
    for s in lb.KEYPOINT_SCALES:
        st = stats_all[s]
        print(f"  {s}: U={st['U']:,}({st['U_rate']:.1%}) D={st['D']:,}({st['D_rate']:.1%}) "
              f"N_soft={st['N_soft_share']}")
    print(f"[{a.split}] gate: " + json.dumps({k: v for k, v in gate.items() if not k.endswith('_min_class')}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
