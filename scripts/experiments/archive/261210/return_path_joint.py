"""按跑前冻结的开发期协议，从头训练四路与等容量单路；不加载任何底模。"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.experiments.return_path_joint_data import (
    INDUSTRY, MARKET, STAGE, DeviceWindow, aligned_paths, feature_columns, fit_norms, load_window, make_targets,
)
from scripts.experiments.return_path_joint_model import gradient_audit, losses, new_model
from scripts.experiments.return_path_joint_protocol import (
    ARMS, DEV, EPOCHS, FEATURE_SHA, FIT_FILE, GRAD_NORM, HISTORY, LR, MAX_PASSES, MAX_RESERVED_GIB, MAX_SECONDS,
    MODEL_FILE, OUT, PARAMETERS, PATH_UNIT, PATH_WEIGHT, PROTOCOL, SCORE_FILE, SEEDS, TARGET_SCALE, THREADS, TOP_K,
    TRAIN, WEIGHT_DECAY, checked_output, sha256,
)
from scripts.experiments.return_path_labels import HORIZON
from scripts.experiments.return_path_probe import R7_DIFF, _paired_topk_trace, _report_pairs

SCORE_SCHEMA = pa.schema([("date", pa.string()), ("code", pa.string()), ("seed", pa.int16()),
                          ("rank_score", pa.float32()), ("joint_score", pa.float32())])
GIB = 1024 ** 3


def configure_cuda():
    # The deterministic cuBLAS workspace must be configured before opening CUDA.
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    if not torch.cuda.is_available():
        raise RuntimeError("预登记要求 CUDA FP32，不能无实测地切到 CPU 开跑")
    free, total = torch.cuda.mem_get_info()
    if free < 4 * GIB:
        raise RuntimeError(f"开跑前 CUDA 空闲显存需至少 4 GiB，当前 {free/GIB:.2f} GiB")
    return torch.device("cuda:0"), {"torch": torch.__version__, "device": torch.cuda.get_device_name(),
                                     "device_total_GiB": total / GIB, "initial_free_GiB": free / GIB}


def gate(deadline: float, *, resources: bool = False):
    if time.perf_counter() >= deadline:
        raise TimeoutError("四路直训超过 480 秒墙钟预算，停止保存")
    if resources and torch.cuda.max_memory_reserved() > MAX_RESERVED_GIB * GIB:
        raise MemoryError("四路直训超过 3 GiB CUDA 缓存峰值预算")


def optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, fused=True)


def train_step(model, opt, dat, targets, i: int, arm: str):
    sl = dat.raw.parts[i]
    opt.zero_grad(set_to_none=True)
    pred = model(*dat.inputs(i, arm))
    total, rank, path = losses(*pred, *(t[sl] for t in targets))
    total.backward()
    nn.utils.clip_grad_norm_(model.parameters(), GRAD_NORM, foreach=True)
    opt.step()
    return torch.stack((total.detach(), rank.detach(), path.detach()))


def pilot(dat, targets, steps, rank_steps, device, deadline):
    # Pick the largest day with mature R7 so the pilot exercises both objectives.
    i = max(rank_steps, key=lambda i: dat.raw.parts[i].stop - dat.raw.parts[i].start)
    n = dat.raw.parts[i].stop - dat.raw.parts[i].start
    report = {"day": dat.raw.dates[i], "candidates": int(n), "arms": {}}
    for arm in ARMS:
        model = new_model(arm, SEEDS[0]).to(device)
        q = targets[0][dat.raw.parts[i]]
        grad = gradient_audit(model, dat.inputs(i, arm), q, arm)
        opt = optimizer(model)
        for _ in range(3):
            train_step(model, opt, dat, targets, i, arm)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            value = train_step(model, opt, dat, targets, i, arm)
        torch.cuda.synchronize()
        train_seconds = (time.perf_counter() - t0) / 20
        if not torch.isfinite(value).all().item():
            raise AssertionError("吞吐探针的训练损失非有限")
        model.eval()
        with torch.inference_mode():
            model(*dat.inputs(i, arm))
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(10):
                model(*dat.inputs(i, arm))
            torch.cuda.synchronize()
        score_seconds = (time.perf_counter() - t0) / 10
        report["arms"][arm] = {"train_seconds_per_day": train_seconds, "infer_seconds_per_day": score_seconds,
                               "listnet_grad_l2": grad}
        gate(deadline, resources=True)
    train_days = len(steps) * EPOCHS * len(SEEDS)
    score_days = sum(w.days for w in DEV) * len(SEEDS)
    work = sum(train_days * v["train_seconds_per_day"] + score_days * v["infer_seconds_per_day"]
               for v in report["arms"].values())
    report.update(projected_remaining_seconds=round(1.25 * work + 60, 3),
                  pilot_peak_reserved_GiB=torch.cuda.max_memory_reserved() / GIB)
    print(f"[pilot] {json.dumps(report, ensure_ascii=False)}", file=sys.stderr, flush=True)
    if time.perf_counter() + report["projected_remaining_seconds"] > deadline:
        raise TimeoutError("实际吞吐外推越过登记预算，未启动正式拟合")
    return report


def fit(dat, targets, steps, *, arm, seed, device, deadline):
    t0 = time.perf_counter()
    model = new_model(arm, seed).to(device)
    opt = optimizer(model)
    order = np.random.default_rng(seed)
    log = []
    for epoch in range(EPOCHS):
        running = torch.zeros(3, device=device)
        for j in order.permutation(steps):
            gate(deadline)
            running += train_step(model, opt, dat, targets, j, arm)
        result = (running / len(steps)).cpu().numpy()
        if not np.isfinite(result).all():
            raise ValueError(f"{arm}/{seed} 第 {epoch+1} 轮损失非有限")
        gate(deadline, resources=True)
        log.append(dict(zip(("total", "listnet", "path"), map(float, result), strict=True)))
    seconds = time.perf_counter() - t0
    print(f"[fit {arm}/{seed}] {len(steps)} days x {EPOCHS} epochs; {seconds:.3f}s; {log[-1]}",
          file=sys.stderr, flush=True)
    return model.eval(), {"seconds": round(seconds, 3), "epoch_losses": log}


@torch.inference_mode()
def predict(model, dat, arm, deadline):
    out = torch.empty((len(dat.raw.keys), 1 + HORIZON), device=dat.rank.device)
    for i, part in enumerate(dat.raw.parts):
        gate(deadline)
        s, p = model(*dat.inputs(i, arm))
        out[part, 0], out[part, 1:] = s, p
    value = out.cpu().numpy()
    if not np.isfinite(value).all():
        raise ValueError("开发评分或路径预测非有限")
    return value


def verify_prefix(full: DeviceWindow, prefix: DeviceWindow):
    if any(not torch.equal(a, b) for a, b in zip(full.inputs(0, "joint"), prefix.inputs(0, "joint"), strict=True)):
        raise AssertionError("截断未来改变第一日的四路模型输入张量")


def path_mae(pred, truth, parts):
    errors, counts = [], []
    for s in parts:
        y = truth[s]
        keep = np.isfinite(y)
        counts.append(keep.sum(axis=0))
        err = np.abs(pred[s, 1:].astype(np.float64) * PATH_UNIT - y)
        errors.append(np.where(keep, err, 0.0).sum(axis=0))
    n, loss = np.asarray(counts), np.asarray(errors)
    return {f"r_{h + 1}": {"days": int(np.count_nonzero(n[:, h])), "rows": int(n[:, h].sum()),
                             "daily_equal_mae": float((loss[n[:, h] > 0, h] / n[n[:, h] > 0, h]).mean())}
            for h in range(HORIZON) if n[:, h].any()}


def score_windows(models, norms, cols, device, deadline):
    meta, scored = {}, []
    for w in DEV:
        t0 = time.perf_counter()
        raw, prefix, bars = load_window(w, cols, prefix=True)
        dat, first = DeviceWindow(raw, norms, device), DeviceWindow(prefix, norms, device)
        verify_prefix(dat, first)
        out = {}
        for seed in SEEDS:
            for arm in ARMS:
                model = models[seed][arm]
                values = predict(model, dat, arm, deadline)
                extra = predict(model, first, arm, deadline)
                if not np.array_equal(values[raw.parts[0]], extra):
                    raise AssertionError(f"{w.name}/{arm}/{seed} 的单日和整段评分不一致")
                out[seed, arm] = values
        # Path/Top5 diagnostics query labels only after all arms have scored the full window.
        truth = aligned_paths(raw, bars, w)
        dates = raw.dates[:-(HORIZON + 1)]
        subset = slice(0, raw.parts[len(dates)-1].stop)
        frame = raw.keys.iloc[subset].assign(**{f"r_{HORIZON}": truth[subset, -1]})
        seeds = {}
        for seed in SEEDS:
            a, b = (out[seed, arm] for arm in ARMS)
            pair = _paired_topk_trace(frame, a[subset, 0], b[subset, 0], k=TOP_K, market_days=dates)
            seeds[str(seed)] = {"top5_joint_minus_rank": _report_pairs([pair]), "path_mae": {
                arm: path_mae(out[seed, arm], truth, raw.parts) for arm in ARMS}}
            scored.append(raw.keys.assign(seed=seed, rank_score=a[:, 0], joint_score=b[:, 0]))
        meta[w.name] = {"window": asdict(w), **raw.coverage(), "prefix_inputs_and_scores_exact": True,
                        "seeds": seeds, "seconds": round(time.perf_counter() - t0, 3)}
        print(f"[score {w.name}] {w.rows:,} rows x 2 seeds; input and score prefix exact; "
              f"{meta[w.name]['seconds']:.3f}s", file=sys.stderr, flush=True)
        gate(deadline, resources=True)
        del raw, prefix, bars, dat, first
        torch.cuda.empty_cache()
    return meta, pd.concat(scored, ignore_index=True)


def run(*, pilot_only=False):
    t0 = time.perf_counter()
    deadline = t0 + MAX_SECONDS
    device, hardware = configure_cuda()
    cols = feature_columns()
    raw, _, bars = load_window(TRAIN, cols)
    y = aligned_paths(raw, bars, TRAIN)
    t = make_targets(raw, y)
    passes = int(sum(raw.parts[i].stop - raw.parts[i].start for i in t.steps)) * EPOCHS * len(SEEDS) * len(ARMS)
    if not 0 < passes <= MAX_PASSES:
        raise ValueError("累积训练候选行次超预算")
    norms = fit_norms(raw, t)
    dat = DeviceWindow(raw, norms, device)
    targets = tuple(torch.as_tensor(a, device=device) for a in (t.q, t.y, t.mask))
    report = {"protocol": PROTOCOL, "feature_sha256": FEATURE_SHA, "seeds": list(SEEDS),
              "parameters": PARAMETERS, "epochs": EPOCHS, "loss": {"target_scale": TARGET_SCALE,
              "path_weight": PATH_WEIGHT, "path_unit": PATH_UNIT}, "optimizer": {"method": "AdamW", "lr": LR,
              "weight_decay": WEIGHT_DECAY, "grad_norm": GRAD_NORM}, "gbdt_model_input": False,
              "hardware": hardware, "history": HISTORY, "train": {"window": asdict(TRAIN), **raw.coverage(),
                  "prepare_seconds": round(time.perf_counter() - t0, 3), "steps_per_epoch": len(t.steps),
                  "rank_signal_days": int(sum(t.mask[s, -1].any() for s in raw.parts)),
                  "last_path_signal": raw.dates[t.steps[-1]], "label_rows": t.mask.sum(axis=0).tolist(),
                  "train_candidate_row_passes": passes}}
    del y, bars
    rank_steps = [i for i in t.steps if t.mask[raw.parts[i], -1].any()]
    report["pilot"] = pilot(dat, targets, t.steps, rank_steps, device, deadline)
    if pilot_only:
        return report, None, None, deadline
    torch.cuda.empty_cache()
    models = {}
    report["train"]["fits"] = {}
    for seed in SEEDS:
        models[seed], report["train"]["fits"][str(seed)] = {}, {}
        for arm in ARMS:
            model, stats = fit(dat, targets, t.steps, arm=arm, seed=seed, device=device, deadline=deadline)
            models[seed][arm], report["train"]["fits"][str(seed)][arm] = model, stats
    del dat, raw, targets, t
    torch.cuda.empty_cache()
    report["windows"], scores = score_windows(models, norms, cols, device, deadline)
    report["score_rows"] = len(scores)
    report["source_sha256"] = {name: sha256(Path(__file__).with_name(name)) for name in (
        "return_path_joint.py", "return_path_joint_protocol.py", "return_path_joint_data.py",
        "return_path_joint_model.py", "return_path_labels.py", "return_path_probe.py", "return_path_metrics.py")}
    report["columns"] = {"rank": cols, "stage": list(STAGE), "industry": list(INDUSTRY), "market": list(MARKET)}
    report["normalization"] = {name: n.to_dict() for name, n in norms.items()}
    report["compute_seconds"] = round(time.perf_counter() - t0, 3)
    report["peak_cuda_allocated_GiB"] = torch.cuda.max_memory_allocated() / GIB
    report["peak_cuda_reserved_GiB"] = torch.cuda.max_memory_reserved() / GIB
    weights = {str(seed): {arm: {n: v.detach().cpu() for n, v in m.state_dict().items()}
                          for arm, m in models[seed].items()} for seed in SEEDS}
    gate(deadline, resources=True)
    return report, scores, weights, deadline


def save_result(report, scores, weights, deadline):
    names = (SCORE_FILE, MODEL_FILE, FIT_FILE)
    paths = [checked_output(name) for name in names]
    if any(p.exists() for p in paths):
        raise FileExistsError("四路结果已存在，复跑不得覆盖")
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    expected = len(SEEDS) * sum(w.rows for w in DEV)
    group = scores.groupby("seed", sort=True)
    if (len(scores) != expected or scores.duplicated(["date", "code", "seed"]).any()
            or sorted(group.groups) != list(SEEDS)
            or any(len(group.get_group(s)) != expected // len(SEEDS) for s in SEEDS)):
        raise AssertionError("四路分数重复或未覆盖所有预登记候选")
    with tempfile.TemporaryDirectory(dir=OUT, prefix=".joint-staging-") as temp:
        s, m, f = (Path(temp) / name for name in names)
        pq.write_table(pa.Table.from_pandas(scores, schema=SCORE_SCHEMA, preserve_index=False), s,
                       compression="zstd", row_group_size=65_536)
        torch.save(weights, m)
        reload = torch.load(m, weights_only=True, map_location="cpu")
        for seed in reload:
            for arm, vals in reload[seed].items():
                if any(not torch.isfinite(v).all().item() or not torch.equal(v, weights[seed][arm][k])
                       for k, v in vals.items()):
                    raise AssertionError("权重回读不一致或非有限")
        if pq.ParquetFile(s).metadata.num_rows != expected:
            raise AssertionError("分数写入后行数不符")
        report.update(score_sha256=sha256(s), model_sha256=sha256(m), save_seconds=round(time.perf_counter() - t0, 3))
        f.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        gate(deadline, resources=True)
        if any(p.exists() for p in paths):
            raise FileExistsError("模型保存过程中目标被占用")
        for staged, dest in zip((s, m, f), paths, strict=True):
            staged.rename(dest)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true", help="仅做实际整日吞吐与梯度核验，不训练或保存")
    mode.add_argument("--save-result", action="store_true", help="训练并保存研究权重与分数，拒绝覆盖")
    args = ap.parse_args()
    if args.save_result and any(checked_output(n).exists() for n in (SCORE_FILE, MODEL_FILE, FIT_FILE)):
        ap.error("四路结果已存在；复跑请去掉 --save-result")
    report, scores, weights, deadline = run(pilot_only=args.pilot)
    if args.save_result:
        save_result(report, scores, weights, deadline)
    brief = {k: v for k, v in report.items() if k not in ("windows", "normalization", "columns", "source_sha256")}
    if "windows" in report:
        brief["top5"] = {w: {s: r["top5_joint_minus_rank"][R7_DIFF] for s, r in x["seeds"].items()}
                         for w, x in report["windows"].items()}
    print(json.dumps(brief, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
