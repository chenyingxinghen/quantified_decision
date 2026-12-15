"""Compare uniform MSE with sampled pairwise ranking on the same frozen windows."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from scripts.experiments.return_path_score_returns import profile
from scripts.experiments.return_path_joint import configure_cuda, optimizer
from scripts.experiments.return_path_joint_data import (
    DeviceWindow, Targets, aligned_paths, feature_columns, fit_norms, load_window, make_targets,
)
from scripts.experiments.return_path_joint_archive import load_best, save_best
from scripts.experiments.return_path_joint_protocol import DEV, LR, ROOT, SEEDS, TRAIN, WEIGHT_DECAY, sha256
from scripts.experiments.return_path_joint_residual import (
    DEST, MIN_GAIN, PATIENCE, SPLIT, ic_daily,
)
from scripts.experiments.return_path_joint_uniform import pack
from scripts.experiments.return_path_joint_model import new_model

PAIR_COUNT = 8192
PATH_WEIGHT = 0.2
MAX_EPOCHS = 45
DEADLINE_S = 900
T0 = time.perf_counter()


def log(message: str) -> None:
    print(f"[{time.perf_counter() - T0:6.1f}s] {message}", flush=True)


def sampled_pairs(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    if n < 2:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    left = rng.integers(0, n, size=PAIR_COUNT, dtype=np.int64)
    right = rng.integers(0, n, size=PAIR_COUNT, dtype=np.int64)
    keep = left != right
    return left[keep], right[keep]


def pairwise_loss(score: torch.Tensor, target: torch.Tensor,
                  left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    if left.numel() == 0:
        return score.sum() * 0.0
    delta = target[left] - target[right]
    keep = delta != 0
    if not keep.any():
        return score.sum() * 0.0
    direction = delta[keep].sign()
    margin = (score[left[keep]] - score[right[keep]]) * direction
    return F.softplus(-margin).mean()


def binned_gain_loss(score, target, left, right, bins):
    # target = 10 * (daily percentile - 0.5); exact boundaries stay in the lower bin.
    percentile = target / 10 + 0.5
    relevance = (torch.ceil(percentile * bins) - 1).clamp(0, bins - 1)
    delta = relevance[left] - relevance[right]
    weights = delta.abs()
    margin = delta.sign() * (score[left] - score[right])
    return (weights * F.softplus(-margin)).sum() / weights.sum().clamp_min(1)


def train_step(model, opt, dat, tg, i, arm, rng):
    sl = dat.raw.parts[i]
    opt.zero_grad(set_to_none=True)
    score, path = model(*dat.inputs(i, "joint"))
    target = torch.as_tensor(tg["target"][sl], device=score.device)
    term = torch.as_tensor(tg["term"][sl], device=score.device)
    if arm == "mse":
        rank = F.mse_loss(score[term], target[term]) if term.any() else score.sum() * 0.0
    elif term.sum() >= 2:
        local = torch.nonzero(term, as_tuple=True)[0]
        left, right = sampled_pairs(len(local), rng)
        left = local[torch.as_tensor(left, device=score.device)]
        right = local[torch.as_tensor(right, device=score.device)]
        rank = (binned_gain_loss(score, target, left, right, int(arm.split("-")[1]))
                if arm.startswith("bins-") else pairwise_loss(score, target, left, right))
    else:
        rank = score.sum() * 0.0

    mask = torch.as_tensor(tg["mask"][sl], device=score.device)
    y = torch.as_tensor(tg["y"][sl], device=score.device)
    counts = mask.sum(dim=0)
    per_head = (F.smooth_l1_loss(path, y, reduction="none", beta=1.0) * mask).sum(dim=0)
    curve = (per_head / counts.clamp_min(1)).sum() / (counts > 0).sum().clamp_min(1)
    total = rank + PATH_WEIGHT * curve
    total.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
    opt.step()
    return float(total.detach()), float(rank.detach()), float(curve.detach())


def evaluate(model, dat, tg, idx, truth, dates, device):
    model.eval()
    scores, ys, ds = [], [], []
    with torch.inference_mode():
        for i in idx:
            sl = dat.raw.parts[i]
            keep = np.isfinite(truth[sl, -1])
            if not keep.any():
                continue
            score = model(*dat.inputs(i, "joint"))[0].cpu().numpy()
            scores.append(score[keep])
            ys.append(truth[sl, -1][keep])
            ds.append(np.full(int(keep.sum()), dates[i]))
    if not scores:
        return -9.0, np.empty(0), np.empty(0), np.empty(0)
    all_scores, all_y, all_dates = map(np.concatenate, (scores, ys, ds))
    return float(np.nanmean(ic_daily(all_dates, all_scores, all_y))), all_scores, all_y, all_dates


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="pairwise_rank.json")
    parser.add_argument("--binned", action="store_true", help="Compare MSE, continuous pairs and 5/10/20-bin linear gain")
    args = parser.parse_args()
    path = DEST / args.out
    if Path(args.out).name != args.out or path.suffix != ".json" or path.exists():
        raise FileExistsError(f"output must be a new JSON filename in {DEST}: {args.out}")
    arms = ("mse", "pairwise", "bins-5", "bins-10", "bins-20") if args.binned else ("mse", "pairwise")
    run_dir = DEST / "pairwise_runs" / path.stem
    score_dir = run_dir / "scores"
    if run_dir.exists():
        raise FileExistsError(f"拒绝覆盖已有实验；同窗评估直接读取分数：{run_dir}")
    deadline = time.perf_counter() + (1800 if args.binned else DEADLINE_S)
    device, hardware = configure_cuda()
    cols = feature_columns()
    raw, _, bars = load_window(TRAIN, cols)
    truth = aligned_paths(raw, bars, TRAIN)
    # Even the continuous-only comparison may not use labels maturing in validation.
    for i, date in enumerate(raw.dates):
        if date < SPLIT:
            t = raw.local_day(i)
            for h in range(truth.shape[1]):
                if t + h + 2 >= len(raw.axis) or raw.axis[t + h + 2] >= SPLIT:
                    truth[raw.parts[i], h] = np.nan
    base = make_targets(raw, truth)
    dates = raw.dates
    fit_idx = [i for i in base.steps if dates[i] < SPLIT]
    val_idx = [i for i in range(len(dates)) if dates[i] >= SPLIT and base.mask[raw.parts[i], -1].any()]
    mask = base.mask.copy()
    for i, date in enumerate(dates):
        if date >= SPLIT:
            mask[raw.parts[i]] = False
    norms = fit_norms(raw, Targets(base.q, base.y, mask, fit_idx))
    dat = DeviceWindow(raw, norms, device)
    tg = pack(raw, truth)
    report = {"protocol": "sampled_pairwise_vs_uniform_mse", "split": SPLIT,
              "pair_count_per_day": PAIR_COUNT, "pair_loss": "mean softplus(-sign(target_i-target_j)*(score_i-score_j))",
              "path_weight": PATH_WEIGHT, "seeds": list(SEEDS), "hardware": hardware,
              "runs": {}, "dev": {}}

    report["arms"] = list(arms)
    report["independent_pair_rng"] = True
    report["fit_label_maturity_before_split"] = True
    report["normalization"] = {name: norm.to_dict() for name, norm in norms.items()}
    fit = {"signal_start": str(dates[fit_idx[0]]), "signal_end": str(dates[fit_idx[-1]]),
           "validation_start": SPLIT, "validation_end": TRAIN.end, "fit_days": len(fit_idx), "val_days": len(val_idx),
           "fit_label_maturity_before_split": True, "path_weight": PATH_WEIGHT, "pairs_per_day": PAIR_COUNT,
           "optimizer": "AdamW", "lr": LR, "weight_decay": WEIGHT_DECAY, "patience": PATIENCE, "min_gain": MIN_GAIN,
           "source_sha256": {name: sha256(Path(__file__).with_name(name)) for name in (
               "return_path_joint_pairwise.py", "return_path_joint_model.py", "return_path_joint_data.py",
               "return_path_joint_uniform.py", "return_path_joint_protocol.py")}}
    run_dir.mkdir(parents=True, exist_ok=False)
    score_dir.mkdir()
    for arm in arms:
        for seed in SEEDS:
            model = new_model("joint", seed).to(device)
            opt = optimizer(model)
            rng = np.random.default_rng(seed)
            pair_rng = np.random.default_rng(np.random.SeedSequence([seed, 8192]))
            best, best_ic, best_ep, stale = None, -9.0, -1, 0
            curve = []
            for epoch in range(MAX_EPOCHS):
                if time.perf_counter() > deadline:
                    raise TimeoutError("training budget exceeded; no complete result saved")
                model.train()
                epoch_losses = []
                for j in rng.permutation(fit_idx):
                    if time.perf_counter() > deadline:
                        raise TimeoutError("training budget exceeded; no complete result saved")
                    if torch.cuda.max_memory_reserved() > 3 * 1024 ** 3:
                        raise MemoryError("CUDA reserved memory exceeded 3 GiB")
                    epoch_losses.append(train_step(model, opt, dat, tg, j, arm, pair_rng))
                vic, _, _, _ = evaluate(model, dat, tg, val_idx, truth, dates, device)
                curve.append({"val_r7_ic": round(vic, 6),
                              "train_losses": np.mean(epoch_losses, axis=0).round(6).tolist()})
                if vic > best_ic + MIN_GAIN:
                    best = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    best_ic, best_ep, stale = vic, epoch + 1, 0
                else:
                    stale += 1
                log(f"{arm} seed={seed} epoch={epoch + 1} val_R7_IC={vic:+.4f} best={best_ic:+.4f}@{best_ep}")
                if stale >= PATIENCE:
                    break
            if best is None:
                raise RuntimeError(f"{arm}/seed={seed} has no selected checkpoint")
            checkpoint = run_dir / f"{arm}_s{seed}.pt"
            digest = save_best(checkpoint, best, rank_columns=cols, norms=norms, arm=arm, seed=seed,
                               epoch=best_ep, val_ic=best_ic, fit=fit)
            model.load_state_dict(best)
            model.eval()
            with torch.inference_mode():
                x = dat.inputs(val_idx[0], "joint")
                expected = model(*x)
                model, saved_norms = load_best(checkpoint, rank_columns=cols, expected_sha256=digest, device=device)
                if not all(torch.equal(a, b) for a, b in zip(expected, model(*x), strict=True)):
                    raise ValueError(f"{arm}/s{seed} 权重回读未复现验证首日双头输出")
            report["runs"][f"{arm}/s{seed}"] = {"best_epoch": best_ep, "best_val_r7_ic": round(best_ic, 6),
                "curve": curve, "checkpoint": checkpoint.relative_to(ROOT).as_posix(), "sha256": digest}
            arm_dev = {}
            for window in DEV:
                r2, _, b2 = load_window(window, cols)
                d2 = DeviceWindow(r2, saved_norms, device)
                y2 = aligned_paths(r2, b2, window)
                s2 = np.empty(len(r2.keys), dtype=np.float32)
                model.eval()
                with torch.inference_mode():
                    for day, sl in enumerate(r2.parts):
                        s2[sl] = model(*d2.inputs(day, "joint"))[0].cpu().numpy()
                scores = pd.DataFrame({"date": r2.keys["date"], "code": r2.keys["code"], "score": s2})
                score_path = score_dir / f"{arm}_s{seed}_{window.name}.parquet"
                with score_path.open("xb") as f:
                    scores.assign(seed=np.int16(seed)).to_parquet(f, index=False)
                returns = pd.DataFrame({"date": r2.keys["date"], "code": r2.keys["code"], "r1": y2[:, 0]})
                summary, _ = profile(scores, returns)
                widths = summary["widths"]
                for key in widths.keys() & summary["rank_ic"]["widths"].keys():
                    widths[key]["weighted_ic"] = summary["rank_ic"]["widths"][key]
                arm_dev[window.name] = {
                    "ic_r7": round(float(np.nanmean(ic_daily(r2.keys["date"], s2, y2[:, -1]))), 6),
                    "score_file": score_path.relative_to(ROOT).as_posix(), "sha256": sha256(score_path),
                    "widths": widths,
                }
                log(f"evaluated {arm}/s{seed}/{window.name}")
                del r2, d2, b2, y2
                torch.cuda.empty_cache()
            report["dev"][f"{arm}/s{seed}"] = arm_dev

    if args.binned:
        report["internal_validation_bin_means"] = {
            arm: float(np.mean([report["runs"][f"{arm}/s{s}"]["best_val_r7_ic"] for s in SEEDS]))
            for arm in arms if arm.startswith("bins-")}
        report["exploratory_bin_choice"] = max(report["internal_validation_bin_means"],
                                               key=report["internal_validation_bin_means"].get)
        report["selection_caveat"] = "Single 36-day internal window; not a multi-fold generalization test."
    report["seconds"] = time.perf_counter() - T0
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
