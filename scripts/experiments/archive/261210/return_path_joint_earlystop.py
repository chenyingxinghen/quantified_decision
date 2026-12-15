"""四路早停：用训练窗内部的时序验证段选 epoch，开发窗只做最终评估。

一次给出该架构在当前数据上的可达上限，不做 epoch 网格、不按开发窗选。
切分与判据见执行计划 §13。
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

from scripts.experiments.return_path_joint import configure_cuda, optimizer, predict, train_step
from scripts.experiments.return_path_joint_data import (
    DeviceWindow, Targets, aligned_paths, feature_columns, fit_norms, load_window, make_targets,
)
from scripts.experiments.return_path_joint_model import new_model
from scripts.experiments.return_path_joint_protocol import DEV, OUT, SEEDS, ARMS, TRAIN

DEST = Path(OUT).parent / "nn_diagnostics"
SPLIT = "2022-11-01"
MAX_EPOCHS, PATIENCE, MIN_GAIN, CTRL_EPOCH = 60, 8, 0.002, 5
DEADLINE_S = 900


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


def snapshot(model) -> dict:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def val_score(model, dat, arm, idx, truth) -> tuple[float, np.ndarray]:
    model.eval()
    rows, vals = [], []
    with torch.inference_mode():
        for i in idx:
            sl = dat.raw.parts[i]
            s, _ = model(*dat.inputs(i, arm))
            vals.append(s.cpu().numpy())
            rows.append((np.full(sl.stop - sl.start, dat.raw.dates[i]), truth[sl, -1]))
    dates = np.concatenate([r[0] for r in rows])
    y = np.concatenate([r[1] for r in rows])
    return float(np.nanmean(ic_daily(dates, np.concatenate(vals), y))), np.concatenate(vals)


def main() -> int:
    t0 = time.perf_counter()
    deadline = t0 + DEADLINE_S
    device, hardware = configure_cuda()
    cols = feature_columns()
    raw, _, bars = load_window(TRAIN, cols)
    truth = aligned_paths(raw, bars, TRAIN)
    targets = make_targets(raw, truth)
    dates = raw.dates
    label_day = {i: bool(targets.mask[raw.parts[i], -1].any()) for i in range(len(dates))}
    fit_idx = [i for i, d in enumerate(dates) if d < SPLIT and i in targets.steps]
    val_idx = [i for i, d in enumerate(dates) if d >= SPLIT and label_day[i]]
    if not fit_idx or not val_idx:
        raise ValueError("切分后训练段或验证段为空")
    log(f"fit {len(fit_idx)} 日 / val {len(val_idx)} 日；候选 {len(raw.keys):,}")

    mask = targets.mask.copy()
    for i in range(len(dates)):
        if dates[i] >= SPLIT:
            mask[raw.parts[i]] = False
    norms = fit_norms(raw, Targets(targets.q, targets.y, mask, fit_idx))
    dat = DeviceWindow(raw, norms, device)
    tg = tuple(torch.as_tensor(a, device=device) for a in (targets.q, targets.y, targets.mask))

    report = {"protocol": "nn_earlystop", "split": SPLIT, "fit_days": len(fit_idx),
              "val_days": len(val_idx), "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
              "min_gain": MIN_GAIN, "hardware": hardware, "runs": {}, "dev": {}}

    for seed in SEEDS:
        for arm in ARMS:
            model = new_model(arm, seed).to(device)
            opt = optimizer(model)
            rng = np.random.default_rng(seed)
            best, best_ic, best_ep, stale, curve, ctrl = None, -9.0, -1, 0, [], None
            for epoch in range(MAX_EPOCHS):
                if time.perf_counter() > deadline:
                    log("到达硬停，保存已完成部分")
                    break
                model.train()
                for j in rng.permutation(fit_idx):
                    train_step(model, opt, dat, tg, j, arm)
                vic, _ = val_score(model, dat, arm, val_idx, truth)
                curve.append(round(vic, 5))
                if epoch + 1 == CTRL_EPOCH:
                    ctrl = snapshot(model)
                if vic > best_ic + MIN_GAIN:
                    best, best_ic, best_ep, stale = snapshot(model), vic, epoch + 1, 0
                else:
                    stale += 1
                log(f"  {arm}/s{seed} ep{epoch+1:02d} valIC={vic:+.4f} best={best_ic:+.4f}@{best_ep}")
                if stale >= PATIENCE:
                    break
            report["runs"][f"{arm}/s{seed}"] = {"best_epoch": best_ep, "best_val_ic": round(best_ic, 5),
                                                "curve": curve, "stopped_epoch": len(curve)}
            dev_best, dev_ctrl = {}, {}
            for w in DEV:
                r2, _, b2 = load_window(w, cols)
                d2 = DeviceWindow(r2, norms, device)
                y2 = aligned_paths(r2, b2, w)
                for tag, state in (("best", best), ("ctrl", ctrl)):
                    if state is None:
                        continue
                    model.load_state_dict(state)
                    s2 = predict(model, d2, arm, deadline)[:, 0]
                    if tag == "best":
                        dev_best[w.name] = {
                            "ic_r7": round(float(np.nanmean(ic_daily(r2.keys["date"], s2, y2[:, -1]))), 5),
                            "ic_r1": round(float(np.nanmean(ic_daily(r2.keys["date"], s2, y2[:, 0]))), 5),
                            "decile_r1": deciles(r2.keys["date"], s2, y2[:, 0], w.start, w.end)}
                    else:
                        dev_ctrl[w.name] = round(float(np.nanmean(ic_daily(r2.keys["date"], s2, y2[:, -1]))), 5)
                del r2, d2, y2
                torch.cuda.empty_cache()
            if dev_ctrl:
                report["runs"][f"{arm}/s{seed}"]["dev_ic_r7_epoch5_control"] = dev_ctrl
            report["dev"][f"{arm}/s{seed}"] = dev_best
            log(f"  {arm}/s{seed} best ep{best_ep} valIC={best_ic:+.4f} "
                f"devR7={[v['ic_r7'] for v in dev_best.values()]}")
    text = json.dumps(report, ensure_ascii=False, indent=2)
    path = DEST / "earlystop.json"
    if path.exists():
        raise SystemExit(f"拒绝覆盖：{path}")
    path.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    T0 = time.perf_counter()
    raise SystemExit(main())
