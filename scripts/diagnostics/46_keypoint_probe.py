"""关键点标签 v2 的可学习性快速探针（03 §6.2 前置筛查）。

**为什么要有这一层**：stage v2 全量训练 1018 万行 × 18 特征，单 step 基准
7.8 ms(batch 512)，32 epoch ≈ 82 min/seed，2 seed 近 3 h。若标签本身在
梯度提升树上都学不动，烧这 3 小时只是把「无信号」变成「无信号的 Transformer」。
所以先用 LGBM（分钟级）判一次「特征里到底有没有 U/D 的信息」。

判定口径（与 §6.2 同构，只是模型换成 LGBM）：
    AUC_U = U vs (N ∪ D)      每尺度一个
    AUC_D = D vs (N ∪ U)      每尺度一个
    门禁 AUC ≥ 0.65（旧 7 类 OvR 上限 0.66 作下限）

**三档特征消融（必看，否则 AUC 会被严重高估）**：
    full       全部 18 列
    cross_only 预测尺度 s 时**剔除 s 自己的 6 列**，只用另两尺度 12 列
    dir_only   再进一步：其他尺度的极值列也剔除，只留 3 个 dir（段方向）

原因：`retr_ratio=0.05` 与「当天是局部高点」几乎是同一句话，`rise_from_low≈0`
与「当天是局部低点」同理。full 档的 AUC 0.90+ 主要是**标签定义的镜像**，
不是预测力。cross_only / dir_only 剔掉这层同义反复后剩下的才是真信号。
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
from core.features.keypoint import feature_names  # noqa: E402

OUT = cfg.META_DIR / "keypoint_probe.json"
FEATS = feature_names()

# 每尺度 6 列的「镜像列」：与本尺度枢轴定义几乎同义
_MIRROR = ("age_from_low", "rise_from_low", "age_from_high", "drawdown_from_high", "retr_ratio")


def ablation_cols(scale: str, mode: str) -> list[str]:
    own_6 = [f"{p}_{scale}" for p in ("age_from_low", "rise_from_low", "age_from_high",
                                      "drawdown_from_high", "dir", "retr_ratio")]
    if mode == "full":
        return FEATS
    if mode == "cross_only":
        return [c for c in FEATS if c not in own_6]
    if mode == "dir_only":
        return [c for c in FEATS if c.startswith("dir_")]
    raise ValueError(mode)


MODES = ("full", "cross_only", "dir_only")


def load(split: str, rows: int, seed: int = 7):
    fs = sorted((cfg.LABELS_DIR / "keypoint").glob(f"keypoint_{split}_batch*.parquet"))
    if not fs:
        raise SystemExit(f"缺少面板 keypoint_{split}_batch*.parquet")
    cols = ["code", "date"] + FEATS + [f"c{s}" for s in lb.KEYPOINT_SCALES]
    df = pd.concat([pd.read_parquet(f, columns=cols) for f in fs], ignore_index=True)
    if rows and len(df) > rows:
        df = df.sample(rows, random_state=seed).sort_values(["code", "date"]).reset_index(drop=True)
    return df


def fit_auc(Xtr, ytr, Xva, yva, name: str, feats: list[str], seed: int = 7) -> dict:
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score

    pos = float(np.mean(ytr))
    if pos < 1e-4 or pos > 1 - 1e-4:
        return {"name": name, "auc": None, "note": "正类过少"}
    ds = lgb.Dataset(Xtr, label=ytr, feature_name=feats, free_raw_data=True)
    params = {
        "objective": "binary", "metric": "auc", "learning_rate": 0.05,
        "num_leaves": 63, "min_data_in_leaf": 200, "feature_fraction": 0.9,
        "bagging_fraction": 0.8, "bagging_freq": 1, "verbose": -1,
        "num_threads": 0, "seed": seed,
    }
    t = time.time()
    booster = lgb.train(params, ds, num_boost_round=300)
    auc = float(roc_auc_score(yva, booster.predict(Xva)))
    imp = sorted(zip(feats, booster.feature_importance("gain")), key=lambda x: -x[1])[:5]
    return {"name": name, "auc": round(auc, 4), "pos_rate": round(pos, 4),
            "n_feat": len(feats), "train_s": round(time.time() - t, 1),
            "top_gain": [[f, round(float(g), 1)] for f, g in imp]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=2_000_000, help="train 抽多少行（0=全量）")
    ap.add_argument("--val-rows", type=int, default=0, dest="val_rows", help="val 抽多少行（0=全量）")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()

    t0 = time.time()
    tr = load("train", a.rows)
    va = load("val", a.val_rows)
    print(f"[load] train {len(tr):,} / val {len(va):,}  特征 {len(FEATS)} 列  "
          f"({time.time() - t0:.0f}s)")

    Xtr_all = tr[FEATS].to_numpy(np.float32)
    Xva_all = va[FEATS].to_numpy(np.float32)
    idx_tr = {c: i for i, c in enumerate(FEATS)}
    res: dict[str, list] = {}
    for s in lb.KEYPOINT_SCALES:
        ctr = tr[f"c{s}"].to_numpy()
        cva = va[f"c{s}"].to_numpy()
        res[s] = []
        print(f"\n[{s}]")
        for mode in MODES:
            cols = ablation_cols(s, mode)
            itr = [idx_tr[c] for c in cols]
            Xtr = Xtr_all[:, itr]
            Xva = Xva_all[:, itr]
            for tgt, tname in ((1, "U"), (2, "D")):
                x = fit_auc(Xtr, (ctr == tgt).astype(np.int8), Xva, (cva == tgt).astype(np.int8),
                            f"{s}_{tname}_vs_rest/{mode}", cols)
                x["mode"] = mode
                res[s].append(x)
                print(f"  {mode:10s} {tname}_vs_rest AUC={x['auc']}  "
                      f"({x['train_s']}s, {x['n_feat']}列)")

    flat = [x["auc"] for r in res.values() for x in r if x.get("auc") is not None]
    by_mode = {m: [x["auc"] for r in res.values() for x in r
                   if x.get("mode") == m and x.get("auc") is not None] for m in MODES}
    verdict = {
        "min_auc_full": round(min(by_mode["full"]), 4) if by_mode["full"] else None,
        "min_auc_cross_only": round(min(by_mode["cross_only"]), 4) if by_mode["cross_only"] else None,
        "min_auc_dir_only": round(min(by_mode["dir_only"]), 4) if by_mode["dir_only"] else None,
        "min_auc": round(min(flat), 4) if flat else None,
        "gate_auc_min": 0.65,
        "pass": bool(by_mode["cross_only"]) and min(by_mode["cross_only"]) >= 0.65,
        "pass_basis": "cross_only（剔除本尺度镜像列）",
        "note": "full 档 AUC 含「特征即标签镜像」的成分，不作判据；"
                "cross_only / dir_only 剔掉同义反复后才是真信号",
    }
    print("\n[消融小结]")
    for m in MODES:
        v = by_mode[m]
        print(f"  {m:10s} min AUC = {min(v):.4f}  mean = {np.mean(v):.4f}" if v else f"  {m}: —")
    print(f"\n判据用 cross_only：min AUC {verdict['min_auc_cross_only']} ≥ 0.65 → "
          f"{'PASS' if verdict['pass'] else 'FAIL'}")
    Path(a.out).write_text(json.dumps({"rows": {"train": int(len(tr)), "val": int(len(va))},
                                       "features": FEATS, "results": res,
                                       "verdict": verdict}, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print(f"[write] {a.out}  ({time.time() - t0:.0f}s 总)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
