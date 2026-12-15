"""执行计划 §9：固定更新次数，拆分训练年份、归一化来源与步数对账户差的影响。"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import pipeline as cfg
from scripts.experiments import return_path_joint as joint
from scripts.experiments import return_path_joint_full as full
from scripts.experiments.return_path_joint_protocol import (
    ARMS, DEV, EPOCHS, FEATURE_SHA, KEY, OUT, PARAMETERS, SEEDS, TRAIN, checked_output, sha256,
)
from core.models.norm import CLIP, NormStats

PROTOCOL = "return_path_joint_steps_factorial"
UPDATES = 910
# 细胞 → (数据窗口, 归一化来源)；A/E 为已存产物，只作对照，不在本轮重训。
CELLS = {"A2": ("train", "section6"), "B": ("full", "section6"),
         "C": ("train", "full"), "D": ("full", "full")}
NAMES = {"section6": ("joint_fit.json", "joint_scores.parquet"),
         "full": ("joint_full_fit.json", "joint_full_scores.parquet")}
FIT, MODELS, SCORES = "joint_steps_fit.json", "joint_steps_models.pt", "joint_steps_scores.parquet"
SCHEMA = pa.schema([("date", pa.string()), ("code", pa.string()), ("seed", pa.int16()),
                    ("cell", pa.string()), ("rank_score", pa.float32()), ("joint_score", pa.float32())])
MAX_SECONDS, MIN_FREE_RAM, MAX_RSS = 900, 8, 11
GIB = 1024 ** 3


def check_budget(deadline: float) -> None:
    if time.perf_counter() >= deadline:
        raise TimeoutError(f"机制拆分超过 {MAX_SECONDS} 秒硬限")
    if psutil.Process().memory_info().rss > MAX_RSS * GIB:
        raise MemoryError("进程工作集超过 11 GiB")


def norm_sets() -> dict[str, dict[str, NormStats]]:
    out = {}
    for name, (fit_file, _) in NAMES.items():
        report = json.loads(checked_output(fit_file).read_text(encoding="utf-8"))
        stats = report["normalization"]
        if set(stats) != {"rank", "stage", "industry", "market"}:
            raise ValueError(f"{name} 归一化支路不全")
        out[name] = {k: NormStats.from_dict(v) for k, v in stats.items()}
    return out


def order_for(seed: int, days, updates: int = UPDATES) -> np.ndarray:
    """同一 RNG 连续打乱交易日、跨轮续排；182 日时正好等于 §6 的 5 轮遍历。"""
    rng = np.random.default_rng(seed)
    out: list[int] = []
    while len(out) < updates:
        out.extend(rng.permutation(days).tolist())
    return np.asarray(out[:updates], dtype=np.int64)


def fit_updates(dat, targets, days, *, arm: str, seed: int, device, deadline: float, tag: str):
    t0 = time.perf_counter()
    model = joint.new_model(arm, seed).to(device)
    opt = joint.optimizer(model)
    order = order_for(seed, days)
    running = torch.zeros(3, device=device)
    for k, j in enumerate(order, start=1):
        if k % 64 == 0:
            joint.gate(deadline)
            check_budget(deadline)
        running += joint.train_step(model, opt, dat, targets, j, arm)
    mean = (running / len(order)).cpu().numpy()
    if not np.isfinite(mean).all():
        raise ValueError(f"{tag} 训练损失非有限")
    joint.gate(deadline, resources=True)
    stats = {"updates": int(len(order)), "distinct_days": int(len(np.unique(order))),
             "seconds": round(time.perf_counter() - t0, 3),
             "final_loss": dict(zip(("total", "listnet", "path"), map(float, mean), strict=True))}
    print(f"[fit {tag}] {stats['updates']} updates over {stats['distinct_days']} days; "
          f"{stats['seconds']:.2f}s; total={stats['final_loss']['total']:.6f}", flush=True)
    return model.eval(), stats


def _sample(index: np.ndarray, cap: int = 8_000) -> np.ndarray:
    if len(index) <= cap:
        return index
    return index[np.linspace(0, len(index) - 1, cap, dtype=np.int64)]


def clip_fraction(shard, norms) -> dict[str, float | None]:
    """|(x − median) / iqr| ≥ 10 的比例：跨期套用统计量时的截断程度。"""
    raw, target = shard.raw, shard.target
    pools = {}
    rows = _sample(np.flatnonzero(target.mask[:, -1]))
    pools["rank"] = raw.rank[rows]
    stage = raw.stage.reshape(-1, raw.stage.shape[-1])
    flag = raw.stage[..., -1].reshape(-1) > 0
    pools["stage"] = stage[_sample(np.flatnonzero(flag))]
    industry = raw.industry.reshape(-1, raw.industry.shape[-1])
    flag_i = raw.industry[..., -1].reshape(-1) > 0
    pools["industry"] = industry[_sample(np.flatnonzero(flag_i))]
    pools["market"] = raw.market[_sample(np.arange(len(raw.market)))]
    out = {}
    for name, x in pools.items():
        values = np.asarray(x, dtype=np.float32).astype(np.float64)
        if values.shape[1] == len(norms[name].median) + 1:
            values = values[:, :-1]  # stage/industry 末列是有效标志，不进统计量
        z = (values - norms[name].median) / norms[name].iqr
        z = np.where(np.isfinite(z), z, 0.0)
        out[name] = round(float((np.abs(z) >= CLIP).mean()), 6)
    del pools, rows
    return out


def run(check_only: bool = False):
    started = time.perf_counter()
    deadline = started + MAX_SECONDS
    if not check_only and any(checked_output(p).exists() for p in (FIT, MODELS, SCORES)):
        raise FileExistsError("机制拆分产物已存在")
    if psutil.virtual_memory().available < MIN_FREE_RAM * GIB:
        raise MemoryError("开跑可用 RAM 不满 8 GiB")
    if cfg.SPLIT["train_end"] != full.TRAIN_END:
        raise ValueError("项目 Train 上界与 §8/§9 不符")
    cols, axis = full.feature_columns(), full.train_axis()
    old_fit = json.loads(checked_output(NAMES["section6"][0]).read_text(encoding="utf-8"))
    if old_fit["protocol"] != "return_path_joint_development" or old_fit["epochs"] != EPOCHS:
        raise ValueError("§6 产物与登记不符")
    if old_fit["train"]["steps_per_epoch"] * EPOCHS != UPDATES:
        raise ValueError(f"§6 的更新次数不是 {UPDATES}，细胞不可比")
    norms = norm_sets()
    if check_only:
        print(f"[check] §6 更新次数 {UPDATES}；细胞 {list(CELLS)} 可比；统计源齐备", flush=True)
        return

    device, hardware = joint.configure_cuda()
    torch.set_num_threads(2)
    start = int(axis.searchsorted(TRAIN.start))
    train_shard = full.load_shard(axis, start, len(axis), cols)
    train_days = train_shard.target.steps
    if len(train_days) * EPOCHS != UPDATES:
        raise ValueError("§6 窗口可监督日数与登记不符")
    report = {"protocol": PROTOCOL, "hardware": hardware, "updates": UPDATES, "cells": {},
              "seeds": list(SEEDS), "parameters": PARAMETERS, "epochs_section6": EPOCHS,
              "gbdt_model_input": False, "feature_sha256": FEATURE_SHA,
              "section6": {"fit_sha256": sha256(checked_output(NAMES["section6"][0])),
                           "score_sha256": sha256(checked_output(NAMES["section6"][1])),
                           "steps_per_epoch": len(train_days)},
              "section8": {"fit_sha256": sha256(checked_output(NAMES["full"][0])),
                           "score_sha256": sha256(checked_output(NAMES["full"][1]))},
              "order_rule": "同一 rng(seed) 连续 permutation(交易日)，跨轮续排后取前 910 个"}
    frames, models_by_cell = {}, {}
    train_shards = [train_shard]
    for cell in ("A2", "C"):
        check_budget(deadline)
        source = CELLS[cell][1]
        print(f"[cell {cell}] 九个月窗口 + {source} 统计", flush=True)
        report["cells"][cell] = {"data": "2022-04-01..2022-12-31", "norm_source": source,
                                 "clip_fraction": clip_fraction(train_shard, norms[source])}
        bank = full.FullBank(train_shards, norms[source], device, deadline)
        models, fits = {}, {}
        for seed in SEEDS:
            models[seed] = {}
            for arm in ARMS:
                check_budget(deadline)
                models[seed][arm], fits[f"{seed}/{arm}"] = fit_updates(
                    bank, bank.targets, bank.steps, arm=arm, seed=seed, device=device,
                    deadline=deadline, tag=f"{cell}/{seed}/{arm}")
        models_by_cell[cell] = models
        report["cells"][cell].update(steps_per_epoch=len(bank.steps), fits=fits,
                                     peak_reserved_GiB=torch.cuda.max_memory_reserved() / GIB)
        del bank
        torch.cuda.empty_cache()
    del train_shard, train_shards

    check_budget(deadline)
    t0 = time.perf_counter()
    shards = []
    for lo, hi in full.train_ranges(axis):
        shards.append(full.load_shard(axis, lo, hi, cols))
        check_budget(deadline)
    report["full_load_seconds"] = round(time.perf_counter() - t0, 3)
    report["full_rows"] = int(sum(len(s.raw.keys) for s in shards))
    for cell in ("B", "D"):
        check_budget(deadline)
        source = CELLS[cell][1]
        print(f"[cell {cell}] 全量窗口 + {source} 统计", flush=True)
        report["cells"][cell] = {"data": "2009-06-25..2022-12-30", "norm_source": source,
                                 "clip_fraction": clip_fraction(shards[0], norms[source]),
                                 "clip_fraction_2022": clip_fraction(shards[-1], norms[source])}
        bank = full.FullBank(shards, norms[source], device, deadline)
        models, fits = {}, {}
        for seed in SEEDS:
            models[seed] = {}
            for arm in ARMS:
                check_budget(deadline)
                models[seed][arm], fits[f"{seed}/{arm}"] = fit_updates(
                    bank, bank.targets, bank.steps, arm=arm, seed=seed, device=device,
                    deadline=deadline, tag=f"{cell}/{seed}/{arm}")
        models_by_cell[cell] = models
        report["cells"][cell].update(steps_per_epoch=len(bank.steps), fits=fits,
                                     peak_reserved_GiB=torch.cuda.max_memory_reserved() / GIB)
        del bank
        torch.cuda.empty_cache()
    del shards

    for cell, models in models_by_cell.items():
        check_budget(deadline)
        meta, frame = joint.score_windows(models, norms[CELLS[cell][1]], cols, device, deadline)
        report["cells"][cell]["windows"] = meta
        frames[cell] = frame.assign(cell=cell)
    scores = pd.concat([frames[c] for c in CELLS], ignore_index=True)
    keys = [*KEY, "seed"]

    def key_frame(frame):
        return frame.loc[:, keys].astype({"date": "string", "code": "string", "seed": "int64"}) \
            .sort_values(keys, ignore_index=True)

    frozen = pd.read_parquet(checked_output(NAMES["section6"][1]), columns=[*keys, "rank_score", "joint_score"])
    a2 = scores[scores["cell"].eq("A2")].sort_values(keys, ignore_index=True)
    reference = frozen.sort_values(keys, ignore_index=True)
    same = key_frame(a2).equals(key_frame(frozen)) and all(
        np.array_equal(a2[c].to_numpy(), reference[c].to_numpy()) for c in ("rank_score", "joint_score"))
    if not same:
        gap = {c: float(np.nanmax(np.abs(a2[c].to_numpy() - reference[c].to_numpy()))) for c in ("rank_score", "joint_score")}
        raise AssertionError(f"A2 未逐元素复现 §6；最大差 {gap}")
    for cell in CELLS:
        part = scores[scores["cell"].eq(cell)].sort_values(keys, ignore_index=True)
        if not key_frame(part).equals(key_frame(frozen)):
            raise ValueError(f"{cell} 的开发窗候选键与 §6 不一致")
    report["cell_a2_exact_section6"] = True
    report["score_rows"] = len(scores)
    report["compute_seconds"] = round(time.perf_counter() - started, 3)
    report["peak_reserved_GiB"] = torch.cuda.max_memory_reserved() / GIB

    paths = [checked_output(n) for n in (SCORES, MODELS, FIT)]
    if any(p.exists() for p in paths):
        raise FileExistsError("机制拆分产物已存在，拒绝覆盖")
    weights = {cell: {str(s): {arm: {k: t.detach().cpu() for k, t in m.state_dict().items()}
                               for arm, m in models[s].items()} for s in SEEDS}
               for cell, models in models_by_cell.items()}
    with tempfile.TemporaryDirectory(dir=OUT, prefix=".joint-steps-") as tmp:
        a, b, c = (Path(tmp) / p.name for p in paths)
        pq.write_table(pa.Table.from_pandas(scores, schema=SCHEMA, preserve_index=False), a,
                       compression="zstd", row_group_size=65_536)
        torch.save(weights, b)
        read = torch.load(b, map_location="cpu", weights_only=True)
        if any(not torch.equal(x, read[cell][s][arm][k]) or not torch.isfinite(x).all().item()
               for cell, entries in weights.items() for s, arms in entries.items()
               for arm, state in arms.items() for k, x in state.items()):
            raise AssertionError("机制拆分权重回读异常")
        if pq.ParquetFile(a).metadata.num_rows != len(scores):
            raise AssertionError("分数写入行数不一致")
        report.update(score_sha256=sha256(a), model_sha256=sha256(b))
        c.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        check_budget(deadline)
        joint.gate(deadline, resources=True)
        for staged, dest in zip((a, b, c), paths, strict=True):
            staged.rename(dest)
    print(f"[saved] {FIT}, {MODELS}, {SCORES}; total {time.perf_counter()-started:.3f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true", help="仅核对 §6 更新次数与统计源，不训练")
    modes.add_argument("--train", action="store_true", help="跑 A2/B/C/D 四个细胞并保存")
    try:
        run(parser.parse_args().check)
    except TimeoutError as e:
        raise SystemExit(f"未完成：{MAX_SECONDS}s 硬限；{e}") from e
