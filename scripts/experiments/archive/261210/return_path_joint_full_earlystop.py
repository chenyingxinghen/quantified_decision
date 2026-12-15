"""全量训练窗 + 内部早停：只换 fit 段的长度，其余沿用 §13。

复用 `return_path_joint_full.py` 的分片读取、归一化与 FullBank，不覆盖 §8 产物。
切分与判据见执行计划 §14。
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

from scripts.experiments.return_path_joint import configure_cuda, load_window, optimizer, predict, train_step
from scripts.experiments.return_path_joint_data import DeviceWindow, aligned_paths, feature_columns
from scripts.experiments.return_path_joint_full import FullBank, full_norms, load_shard, train_axis, train_ranges
from scripts.experiments.return_path_joint_model import new_model
from scripts.experiments.return_path_joint_protocol import ARMS, DEV, OUT, SEEDS

DEST = Path(OUT).parent / "nn_diagnostics"
SPLIT = "2022-11-01"
MAX_EPOCHS, PATIENCE, MIN_GAIN = 12, 5, 0.002
DEADLINE_S = 1_200
SEED = 7


def log(msg: str) -> None:
    print(f"[{time.perf_counter() - T0:7.1f}s] {msg}", flush=True)


def ic_daily(dates, score, y) -> np.ndarray:
    d = pd.DataFrame({"date": dates, "s": score, "y": y})
    d = d[np.isfinite(d["s"]) & np.isfinite(d["y"])]
    out = []
    for _, g in d.groupby("date"):
        if len(g) < 50:
            continue
        a, b = g["s"].rank().to_numpy(), g["y"].rank().to_numpy()
        if a.std() and b.std():
            out.append(float(np.corrcoef(a, b)[0, 1]))
    return np.asarray(out)


def deciles(dates, score, y, lo, hi) -> list[float]:
    d = pd.DataFrame({"date": dates, "s": score, "y": y})
    d = d[d["date"].between(lo, hi)]
    d = d[np.isfinite(d["s"]) & np.isfinite(d["y"])]
    rows = []
    for _, g in d.groupby("date"):
        v = g.sort_values("s", ascending=False)["y"].to_numpy()
        rows.append([v[i * len(v) // 10:(i + 1) * len(v) // 10].mean() for i in range(10)])
    return [round(float(x) * 100, 3) for x in np.mean(rows, axis=0)]


def val_ic(model, bank, arm, idx) -> float:
    model.eval()
    dates, scores, ys = [], [], []
    q, y, mask = bank.targets
    with torch.inference_mode():
        for i in idx:
            sl = bank.raw.parts[i]
            s, _ = model(*bank.inputs(i, arm))
            keep = mask[sl, -1].cpu().numpy()
            if not keep.any():
                continue
            scores.append(s.cpu().numpy()[keep])
            ys.append(y[sl, -1].cpu().numpy()[keep])
            dates.append(np.full(int(keep.sum()), bank.raw.dates[i]))
    return float(np.nanmean(ic_daily(np.concatenate(dates), np.concatenate(scores), np.concatenate(ys))))


def snapshot(model) -> dict:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def main() -> int:
    t0 = time.perf_counter()
    deadline = t0 + DEADLINE_S
    device, hardware = configure_cuda()
    cols, axis = feature_columns(), train_axis()
    shards = []
    for lo, hi in train_ranges(axis):
        shards.append(load_shard(axis, lo, hi, cols))
        log(f"shard {axis[lo][:4]} rows={len(shards[-1].raw.keys):,} steps={len(shards[-1].target.steps)}")
        if time.perf_counter() > deadline:
            raise TimeoutError("分片读入越预算")
    norms = full_norms(shards)
    bank = FullBank(shards, norms, device, deadline)
    del shards
    torch.cuda.empty_cache()
    fit_idx = [i for i in bank.steps if bank.raw.dates[i] < SPLIT]
    val_idx = [i for i in bank.rank_steps if bank.raw.dates[i] >= SPLIT]
    log(f"全量 fit {len(fit_idx)} 日 / val {len(val_idx)} 日；候选 {len(bank.raw.dates)} 日 "
        f"{sum(p.stop - p.start for p in bank.raw.parts):,} 行")

    report = {"protocol": "nn_full_earlystop", "seed": SEED, "split": SPLIT,
              "fit_days": len(fit_idx), "val_days": len(val_idx), "max_epochs": MAX_EPOCHS,
              "patience": PATIENCE, "min_gain": MIN_GAIN, "hardware": hardware, "runs": {}, "dev": {}}
    for arm in ARMS:
        model = new_model(arm, SEED).to(device)
        opt = optimizer(model)
        rng = np.random.default_rng(SEED)
        best, best_ic, best_ep, stale, curve = None, -9.0, -1, 0, []
        for epoch in range(MAX_EPOCHS):
            if time.perf_counter() > deadline:
                log("硬停：保存已完成部分")
                break
            model.train()
            for j in rng.permutation(fit_idx):
                train_step(model, opt, bank, bank.targets, j, arm)
            vic = val_ic(model, bank, arm, val_idx)
            curve.append(round(vic, 5))
            if vic > best_ic + MIN_GAIN:
                best, best_ic, best_ep, stale = snapshot(model), vic, epoch + 1, 0
            else:
                stale += 1
            log(f"  {arm} ep{epoch + 1:02d} valIC={vic:+.4f} best={best_ic:+.4f}@{best_ep}")
            if stale >= PATIENCE:
                break
        report["runs"][arm] = {"best_epoch": best_ep, "best_val_ic": round(best_ic, 5),
                               "curve": curve, "stopped_epoch": len(curve)}
        if best is None:
            report["dev"][arm] = {}
            continue
        model.load_state_dict(best)
        dev = {}
        for w in DEV:
            raw, _, bars = load_window(w, cols)
            dat = DeviceWindow(raw, norms, device)
            truth = aligned_paths(raw, bars, w)
            score = predict(model, dat, arm, deadline)[:, 0]
            dev[w.name] = {"ic_r7": round(float(np.nanmean(ic_daily(raw.keys["date"], score, truth[:, -1]))), 5),
                           "ic_r1": round(float(np.nanmean(ic_daily(raw.keys["date"], score, truth[:, 0]))), 5),
                           "decile_r1": deciles(raw.keys["date"], score, truth[:, 0], w.start, w.end)}
            del raw, dat, truth
            torch.cuda.empty_cache()
        report["dev"][arm] = dev
        log(f"  {arm} best ep{best_ep} valIC={best_ic:+.4f} dev={[v['ic_r7'] for v in dev.values()]}")
    text = json.dumps(report, ensure_ascii=False, indent=2)
    path = DEST / f"full_earlystop_s{SEED}.json"
    if path.exists():
        raise SystemExit(f"拒绝覆盖：{path}")
    path.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    T0 = time.perf_counter()
    raise SystemExit(main())
