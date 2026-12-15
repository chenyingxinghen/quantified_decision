"""目标温度 λ：只改 ListNet 目标的头部集中度，其余同 A 臂。

λ=10 是现状；λ=25/50 把前 1% 内部的目标权重差从约 10% 拉到 1.4/2.2 倍。
判定见执行计划 §17。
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

from scripts.experiments.return_path_joint import configure_cuda, optimizer
from scripts.experiments.return_path_joint_data import aligned_paths, feature_columns, load_window, make_targets
from scripts.experiments.return_path_joint_model import new_model
from scripts.experiments.return_path_joint_protocol import DEV, OUT, SEEDS, TRAIN, PATH_UNIT
from scripts.experiments.return_path_joint_residual import (
    DEST, MIN_GAIN, PATH_W, PATIENCE, SPLIT, WIDTH, boot, exposure, ic_daily, load_exposure,
    score_dev, train_step,
)
from scripts.experiments.return_path_joint_data import DeviceWindow, fit_norms, Targets
from core.eval.weighted_ic import alpha_for_width, daily_weighted_ic
from core.eval import tilt as tl

LAMBDAS = (25.0, 50.0)
MAX_EPOCHS, DEADLINE_S = 40, 720
T0 = time.perf_counter()


def log(msg: str) -> None:
    print(f"[{time.perf_counter() - T0:7.1f}s] {msg}", flush=True)


def pack(raw, truth, lam):
    term = np.isfinite(truth[:, -1])
    pct = pd.Series(np.where(term, truth[:, -1], np.nan)).groupby(raw.keys["date"]).rank(pct=True).to_numpy()
    q = np.where(term, np.exp(lam * (pct - 1.0)), 0).astype(np.float32)
    mask = np.isfinite(truth)
    steps = []
    for i, sl in enumerate(raw.parts):
        if int(term[sl].sum()):
            q[sl] /= q[sl].sum()
        if mask[sl].any():
            steps.append(i)
    return {"q": q, "y": np.where(mask, truth / PATH_UNIT, 0).astype(np.float32), "mask": mask,
            "steps": steps, "m": np.zeros((1, 7), np.float32), "m_mask": np.zeros((1, 7), bool)}


def main() -> int:
    t0 = time.perf_counter()
    deadline = t0 + DEADLINE_S
    device, hardware = configure_cuda()
    cols = feature_columns()
    raw, _, bars = load_window(TRAIN, cols)
    truth = aligned_paths(raw, bars, TRAIN)
    base = make_targets(raw, truth)
    dates = raw.dates
    fit_idx = [i for i in base.steps if dates[i] < SPLIT]
    val_idx = [i for i in range(len(dates)) if dates[i] >= SPLIT and base.mask[raw.parts[i], -1].any()]
    mask = base.mask.copy()
    for i in range(len(dates)):
        if dates[i] >= SPLIT:
            mask[raw.parts[i]] = False
    norms = fit_norms(raw, Targets(base.q, base.y, mask, fit_idx))
    dat = DeviceWindow(raw, norms, device)
    report = {"protocol": "target_temperature", "split": SPLIT, "lambdas": list(LAMBDAS),
              "seeds": list(SEEDS), "runs": {}, "dev": {}, "hardware": hardware}
    for lam in LAMBDAS:
        tg = pack(raw, truth, lam)
        tg = {k: (torch.as_tensor(v, device=device) if k in ("q", "y", "mask") else v) for k, v in tg.items()}
        for seed in SEEDS:
            torch.manual_seed(seed)
            model = new_model("joint", seed).to(device)
            opt = optimizer(model)
            rng = np.random.default_rng(seed)
            best, best_ic, best_ep, stale, curve = None, -9.0, -1, 0, []
            for epoch in range(MAX_EPOCHS):
                if time.perf_counter() > deadline:
                    log("硬停"); break
                model.train()
                for j in rng.permutation(fit_idx):
                    train_step(model, opt, dat, tg, j, "A")
                model.eval()
                sc, ys, ds = [], [], []
                with torch.inference_mode():
                    for i in val_idx:
                        sl = raw.parts[i]
                        keep = base.mask[sl, -1]
                        if not keep.any():
                            continue
                        s = model(*dat.inputs(i, "A"))[0]
                        k = int(keep.sum())
                        sc.append(s.cpu().numpy()[keep]); ys.append(truth[sl, -1][keep])
                        ds.append(np.full(k, dates[i]))
                vic = (float(np.nanmean(ic_daily(np.concatenate(ds), np.concatenate(sc), np.concatenate(ys))))
                       if sc else -9.0)
                curve.append(round(vic, 5))
                if vic > best_ic + MIN_GAIN:
                    best = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    best_ic, best_ep, stale = vic, epoch + 1, 0
                else:
                    stale += 1
                log(f"  lam{lam:.0f} s{seed} ep{epoch + 1:02d} valIC={vic:+.4f} best={best_ic:+.4f}@{best_ep}")
                if stale >= PATIENCE:
                    break
            report["runs"][f"lam{lam:.0f}/s{seed}"] = {"best_epoch": best_ep,
                                                       "best_val_ic": round(best_ic, 5), "curve": curve}
            if best is None:
                continue
            model.load_state_dict(best)
            dev = {}
            for w in DEV:
                r2, _, b2 = load_window(w, cols)
                d2 = DeviceWindow(r2, norms, device)
                y2 = aligned_paths(r2, b2, w)
                s2 = score_dev(model, d2, "A")
                sc = pd.DataFrame({"date": r2.keys["date"].to_numpy(), "code": r2.keys["code"].to_numpy(),
                                   "score": s2})
                rets = pd.DataFrame({"date": r2.keys["date"].to_numpy(), "code": r2.keys["code"].to_numpy(),
                                     "r1": y2[:, 0]})
                rets = rets[np.isfinite(rets["r1"])]
                n_ref = int(np.median(sc.groupby("date").size()))
                j = sc.merge(rets, on=["date", "code"], how="inner")
                wid = daily_weighted_ic(j["date"], j["score"], j["r1"], alpha_for_width(WIDTH, n_ref))
                series = tl.tilt_series(sc, rets, kind="breadth", top_n=5, ladder=tl.LADDER)
                dev[w.name] = {"ic_r7": round(float(np.nanmean(ic_daily(r2.keys["date"], s2, y2[:, -1]))), 5),
                               "ic_r1": round(float(np.nanmean(ic_daily(r2.keys["date"], s2, y2[:, 0]))), 5),
                               "wic_top5": boot(wid["ic"]), "active_top5": boot(series["active"]),
                               "exposure": exposure(r2.keys["date"].to_numpy(), s2,
                                                    r2.keys["code"].to_numpy(), load_exposure(w))}
                del r2, d2, y2
                torch.cuda.empty_cache()
            report["dev"][f"lam{lam:.0f}/s{seed}"] = dev
            log(f"  lam{lam:.0f} s{seed} " + " | ".join(
                f"{k}: ic={v['ic_r1']:+.3f} wic={v['wic_top5']['mean']:+.4f} act={v['active_top5']['mean']:+.4f}"
                for k, v in dev.items()))
        torch.cuda.empty_cache()
    text = json.dumps(report, ensure_ascii=False, indent=2)
    path = DEST / "temperature.json"
    if path.exists():
        raise SystemExit(f"拒绝覆盖：{path}")
    path.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    T0 = time.perf_counter()
    raise SystemExit(main())
