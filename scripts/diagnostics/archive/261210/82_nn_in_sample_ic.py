"""NN 训练窗内 IC 诊断：样本内 IC 是否为正，用来区分「对齐/目标问题」与「泛化问题」。

复用已存权重与已存归一化，不重训、不调参。DEV 重打分须与已落盘分数逐键一致，
否则先怀疑落盘而不是解释 IC。协议见执行计划 §12。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch

from core.models.norm import NormStats
from scripts.experiments.return_path_joint import configure_cuda, predict
from scripts.experiments.return_path_joint_data import (
    DeviceWindow, aligned_paths, feature_columns, load_window,
)
from scripts.experiments.return_path_joint_protocol import (
    ARMS, DEV, FIT_FILE, MODEL_FILE, OUT, SCORE_FILE, SEEDS, TRAIN,
)

DEST = Path(OUT).parent / "nn_diagnostics"
DEADLINE_S = 360


def load_norms(path: Path) -> dict[str, NormStats]:
    raw = json.loads(path.read_text(encoding="utf-8"))["normalization"]
    fields = ("median", "iqr", "mean", "std")
    return {k: NormStats(**{f: np.asarray(stat[f], dtype=np.float64) for f in fields})
            for k, stat in raw.items()}


def load_models(path: Path) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=False)
    from scripts.experiments.return_path_joint_model import new_model

    return {int(seed): {arm: new_model(arm, int(seed)) for arm in ARMS} for seed in state}, state


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 50:
        return np.nan
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def boot(x: np.ndarray, block: int = 10, reps: int = 2_000, seed: int = 42) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < block + 2:
        return {"mean": None, "ci95": [None, None], "days": int(n)}
    k = int(np.ceil(n / block))
    rng = np.random.default_rng(seed)
    st = rng.integers(0, n - block + 1, size=(reps, k))
    idx = (st[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :n]
    bm = x[idx].mean(1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    return {"mean": round(float(x.mean()), 5),
            "ci95": [round(float(lo), 5), round(float(hi), 5)], "days": int(n)}


def daily_ic(keys: pd.DataFrame, score: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    d = pd.DataFrame({"date": keys["date"].to_numpy(), "score": score, "y": y})
    d = d[np.isfinite(d["score"]) & np.isfinite(d["y"])]
    rows = [{"date": dt, "ic": spearman(g["score"].to_numpy(), g["y"].to_numpy()), "n": len(g)}
            for dt, g in d.groupby("date")]
    return pd.DataFrame(rows)


def deciles(keys, score, y, date_from, date_to) -> list[float]:
    d = pd.DataFrame({"date": keys["date"].to_numpy(), "score": score, "y": y})
    d = d[d["date"].between(date_from, date_to)]
    d = d[np.isfinite(d["score"]) & np.isfinite(d["y"])]
    rows = []
    for _, g in d.groupby("date"):
        g = g.sort_values("score", ascending=False)
        v = g["y"].to_numpy()
        rows.append([v[i * len(v) // 10:(i + 1) * len(v) // 10].mean() for i in range(10)])
    return [round(float(x) * 100, 3) for x in np.mean(rows, axis=0)]


def main() -> int:
    t0 = time.perf_counter()
    deadline = t0 + DEADLINE_S
    device, hardware = configure_cuda()
    cols = feature_columns()
    norms = load_norms(Path(OUT) / FIT_FILE)
    models, state = load_models(Path(OUT) / MODEL_FILE)
    saved = pd.read_parquet(Path(OUT) / SCORE_FILE)
    report = {"protocol": "nn_in_sample_ic", "hardware": hardware,
              "windows": {}, "dev_score_match": {}}
    DEST.mkdir(parents=True, exist_ok=True)

    for w in (TRAIN, *DEV):
        raw, _, bars = load_window(w, cols)
        dat = DeviceWindow(raw, norms, device)
        y = aligned_paths(raw, bars, w)
        meta = {"rows": len(raw.keys), "days": len(raw.parts), "seconds": round(time.perf_counter() - t0, 1)}
        for seed in SEEDS:
            for arm in ARMS:
                model = models[seed][arm]
                model.load_state_dict(state[str(seed)][arm])
                model.to(device).eval()
                out = predict(model, dat, arm, deadline)
                score = out[:, 0]
                if w != TRAIN:
                    ref = saved[(saved["seed"] == seed) & saved["date"].between(w.start, w.end)]
                    col = "rank_score" if arm == "rank" else "joint_score"
                    j = pd.DataFrame({"date": raw.keys["date"].to_numpy(), "code": raw.keys["code"].to_numpy(),
                                      "new": score}).merge(
                        ref[["date", "code", col]].rename(columns={col: "old"}), on=["date", "code"], how="inner")
                    gap = float(np.max(np.abs(j["new"] - j["old"]))) if len(j) else float("inf")
                    report["dev_score_match"][f"{w.name}/{arm}/s{seed}"] = round(gap, 9)
                    if gap > 1e-6:
                        raise AssertionError(f"{w.name}/{arm}/s{seed} 重打分与落盘不一致：{gap}")
                for h, tag in ((0, "r_1"), (-1, "r_7")):
                    tab = daily_ic(raw.keys, score, y[:, h])
                    meta[f"{arm}_s{seed}_{tag}"] = boot(tab["ic"].to_numpy())
                meta[f"{arm}_s{seed}_decile"] = deciles(raw.keys, score, y[:, 0], w.start, w.end)
                print(f"[{w.name}] {arm}/s{seed} ic_r1={meta[f'{arm}_s{seed}_r_1']['mean']}",
                      file=sys.stderr, flush=True)
        report["windows"][w.name] = meta
        del raw, dat, y
        torch.cuda.empty_cache()
    text = json.dumps(report, ensure_ascii=False, indent=2)
    path = DEST / "in_sample_ic.json"
    if path.exists():
        raise SystemExit(f"拒绝覆盖：{path}")
    path.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
