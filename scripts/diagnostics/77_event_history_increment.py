"""标签历史特征的增量检验（工作日志 59 §4 第 2 步；预注册见下）。

**预注册**
- H4：在现有 18 列关键点特征之外，加入 t 时刻**已确认**的事件历史
  （L/M 最近事件方向、事件年龄），能改善对 S-U 后续是否短弧的判别。
- 只做客观增量检验：固定 LightGBM 超参、双 seed（7/27）、Train 2009–2022 / Val 2023–24，
  按票分块自助 500 次；主判据是 Val logloss 差（full − base < 0 且 CI 跨不过 0），
  AUC 只作描述。不调参、不逐列挑选、不扫阈值。
- 若两个 seed 均无显著改善，则否决「把历史标签 token 化加进主模型」的提议，
  不修改现役特征、模型或标签。
- 第二个目标（--target detect）：同一增量检验用于**主任务**「当日是否为 S-U 起点」，
  口径同 H4；这是特征进入主模型的直接证据，不能由短弧代理替代。

本脚本只产出实验报告，不改权威资产；不读 OOS 2025–2026。
复用 76 的因果确认日与面板加载函数，避免两套口径。

性能：detect 模式 1017 万行 × 22 列，单进程连跑两个 seed 会触发内存峰值；
按 `--seeds 7` / `--seeds 27` 分进程运行后合并 JSON，结果等价。

用法：
    python scripts/diagnostics/77_event_history_increment.py
    python scripts/diagnostics/77_event_history_increment.py --target detect --seeds 7
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.features.keypoint import feature_names  # noqa: E402
from config import pipeline as cfg  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "diag76", ROOT / "scripts" / "diagnostics" / "76_cross_scale_condition.py")
d76 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(d76)

KP = cfg.LABELS_DIR / "keypoint"
OUT = cfg.ROOT / "data" / "experiments" / "cross_scale_condition" / "event_history_increment.json"
OUT_DETECT = cfg.ROOT / "data" / "experiments" / "cross_scale_condition" / "event_history_detect.json"
BASE = feature_names()
HIST = ["L_conf_dir", "L_conf_age", "M_conf_dir", "M_conf_age"]
SEEDS = (7, 27)
BOOST = dict(objective="binary", metric="binary_logloss", learning_rate=0.05,
             num_leaves=31, min_data_in_leaf=100, feature_fraction=0.9,
             bagging_fraction=0.9, bagging_freq=1, verbosity=-1,
             num_threads=4, deterministic=True, force_col_wise=True)
N_ROUNDS = 300


def load_train_panel() -> pd.DataFrame:
    cols = ["code", "date", "cS"] + BASE
    fs = sorted(glob.glob(str(KP / "keypoint_train_batch*.parquet")))
    if not fs:
        raise SystemExit("缺少 train 关键点面板")
    return pd.concat([pd.read_parquet(f, columns=cols) for f in fs], ignore_index=True)


def event_frame(panel: pd.DataFrame, keep_cols: list[str]) -> pd.DataFrame:
    """取 S-U 枢轴日样本，目标 = 该 U 的短弧（U→D≤5 且 D+10 跌回 U）。"""
    parts = []
    for code, g in panel.groupby("code", sort=False):
        g = g.sort_values("date")
        c = g["cS"].to_numpy(dtype=np.int8)
        nav = g["nav"].to_numpy(dtype=np.float64)
        u = np.flatnonzero(c == 1)
        if len(u) == 0:
            continue
        d = np.flatnonzero(c == 2)
        j = np.searchsorted(d, u, side="right")
        has = j < len(d)
        jx = np.where(has, d[np.clip(j, 0, len(d) - 1)], -1) if len(d) else np.full(len(u), -1, np.int64)
        gap = jx - u
        jv = np.clip(jx + 10, 0, len(nav) - 1)
        ok = (has & (gap <= 5) & (jx + 10 < len(nav))
              & np.isfinite(nav[u]) & np.isfinite(nav[jv]))
        if not ok.any():
            continue
        sub = g.iloc[u[ok]][["code", "date"] + keep_cols].copy()
        sub["short_arc"] = (nav[jx[ok] + 10] <= nav[u[ok]]).astype(np.int8)
        parts.append(sub)
    return pd.concat(parts, ignore_index=True)


def boot_logloss_diff(code: np.ndarray, la: np.ndarray, lb: np.ndarray,
                      reps: int, seed: int) -> tuple[float, float, float, float]:
    codes = np.unique(code)
    ix = {c: np.flatnonzero(code == c) for c in codes}
    keys = list(ix)
    rng = np.random.default_rng(seed)
    diffs = np.empty(reps)
    point = float(la.mean() - lb.mean())
    for r in range(reps):
        pick = rng.choice(len(keys), size=len(keys), replace=True)
        idx = np.concatenate([ix[keys[i]] for i in pick])
        diffs[r] = la[idx].mean() - lb[idx].mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = min(1.0, 2.0 * min(float((diffs > 0).mean()), float((diffs < 0).mean())))
    return point, float(lo), float(hi), p


def boot_logloss_by_code(code: np.ndarray, la: np.ndarray, lb: np.ndarray,
                         reps: int, seed: int) -> tuple[float, float, float, float]:
    """先按票求平均 logloss，再按票自助（避免逐行 p 值虚高）。"""
    codes, inv = np.unique(code, return_inverse=True)
    n = len(codes)
    ma = np.bincount(inv, weights=la, minlength=n) / np.bincount(inv, minlength=n)
    mb = np.bincount(inv, weights=lb, minlength=n) / np.bincount(inv, minlength=n)
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, n, size=(reps, n))
    vals = ma[ix].mean(1) - mb[ix].mean(1)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    p = min(1.0, 2.0 * min(float((vals > 0).mean()), float((vals < 0).mean())))
    return float(ma.mean() - mb.mean()), float(lo), float(hi), p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", type=int, default=500)
    ap.add_argument("--target", choices=("short_arc", "detect"), default="short_arc")
    ap.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out) if a.out else (OUT_DETECT if a.target == "detect" else OUT)

    print("[load] val + train 面板与确认日 ...", flush=True)
    val = d76.load_val()
    fs = sorted(glob.glob(str(KP / "keypoint_val_batch*.parquet")))
    need = [c for c in BASE if c not in val.columns]
    vbase = pd.concat([pd.read_parquet(f, columns=["code", "date"] + need) for f in fs],
                      ignore_index=True)
    val = val.merge(vbase, on=["code", "date"], how="left", validate="one_to_one")
    del vbase
    train = load_train_panel()
    clean = d76.load_clean()
    evL = d76.load_events("L", val)
    evM = d76.load_events("M", val)
    confL = d76.compute_confirmations(evL, "L", clean)
    confM = d76.compute_confirmations(evM, "M", clean)
    nav = clean[["code", "date", "nav"]]
    train = train.merge(nav, on=["code", "date"], how="left", validate="one_to_one")
    del clean, nav, evL, evM
    for prefix, conf in (("L_conf", confL), ("M_conf", confM)):
        val = d76.attach_confirmed(val, conf, prefix)
        train = d76.attach_confirmed(train, conf, prefix)

    cols = BASE + HIST
    target_name = ("short_arc" if a.target == "short_arc" else "y_SU")
    if a.target == "short_arc":
        tr, va = event_frame(train, cols), event_frame(val, cols)
    else:
        tr = train[["code", "date"] + cols].copy()
        va = val[["code", "date"] + cols].copy()
        tr[target_name] = (train["cS"].to_numpy() == 1).astype(np.int8)
        va[target_name] = (val["cS"].to_numpy() == 1).astype(np.int8)
    print(f"  [{a.target}] 样本 train={len(tr):,} val={len(va):,} "
          f"正例率 {tr[target_name].mean():.4f}/{va[target_name].mean():.4f}", flush=True)

    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    rep: dict = {
        "config": {"train": "2009-01-01~2022-12-31", "val": "2023-01-01~2024-12-31",
                   "target": ("S-U short_arc (U->D<=5 and D+10 <= U pivot)"
                              if a.target == "short_arc" else "daily cS==1"),
                   "base_features": BASE, "history_features": HIST,
                   "boost_params": BOOST, "n_rounds": N_ROUNDS,
                   "bootstrap_reps": a.bootstrap,
                   "note": "固定超参、双 seed、按票自助；不调参"},
        "n_train": int(len(tr)), "n_val": int(len(va)), "seeds": {},
    }
    # 固定为紧凑 float32 数组：10M×22 的 DataFrame 在双 seed 下会触发内存峰值
    ytr = tr[target_name].to_numpy(dtype=np.int8)
    yva = va[target_name].to_numpy(dtype=np.int8)
    codes_va = va["code"].to_numpy()
    data = {
        "base": (tr[BASE].to_numpy(dtype=np.float32), va[BASE].to_numpy(dtype=np.float32)),
        "full": (tr[cols].to_numpy(dtype=np.float32), va[cols].to_numpy(dtype=np.float32)),
    }
    del tr, va, train, val
    boot_fn = boot_logloss_diff if a.target == "short_arc" else boot_logloss_by_code
    for seed in a.seeds:
        ll: dict[str, np.ndarray] = {}
        cell = {}
        for mode, feats in (("base", BASE), ("full", cols)):
            params = dict(BOOST, seed=seed, bagging_seed=seed, feature_fraction_seed=seed)
            xtr, xva = data[mode]
            ds = lgb.Dataset(xtr, label=ytr, free_raw_data=True)
            model = lgb.train(params, ds, num_boost_round=N_ROUNDS)
            p = np.clip(model.predict(xva), 1e-9, 1 - 1e-9)
            ll[mode] = -(yva * np.log(p) + (1 - yva) * np.log(1 - p))
            cell[mode] = {"logloss": round(float(ll[mode].mean()), 5),
                          "auc": round(float(roc_auc_score(yva, p)), 4)}
            del ds, model, p
        d = boot_fn(codes_va, ll["full"], ll["base"],
                    a.bootstrap, seed=9000 + seed)
        cell["diff_full_minus_base"] = {
            "delta_logloss": round(d[0], 5), "ci": [round(d[1], 5), round(d[2], 5)],
            "p_two_sided": round(d[3], 4)}
        rep["seeds"][str(seed)] = cell
        print(f"  seed {seed}: base={cell['base']} full={cell['full']} "
              f"Δ={cell['diff_full_minus_base']}", flush=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[write] {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
