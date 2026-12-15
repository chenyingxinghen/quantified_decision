"""§29 的逐日 pairwise/路径训练原语；不读取面板或运行训练入口。"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from scripts.experiments.return_path_joint_protocol import ARMS, GRAD_NORM, PATH_UNIT, PATH_WEIGHT
from scripts.experiments.return_path_labels import HORIZON

LOSSES = ("binned_gain", "binned_equal", "continuous_gain", "continuous_equal")
PAIR_COUNT = 8192
BINS = 20


@dataclass(frozen=True)
class _DayTargets:
    date_key: int
    rows: torch.Tensor  # 日内成熟 R7 行号（完整候选中的位置）
    rank2: torch.Tensor  # 两倍的平均名次，保留精确的半整数 ties
    bins: torch.Tensor
    y: torch.Tensor
    mask: torch.Tensor


def make_day_targets(raw, truth, device) -> tuple[_DayTargets, ...]:
    """按 raw.parts 打包；调用方先把尚未成熟的期限置 NaN，不移除任何候选。"""
    truth = np.asarray(truth, dtype=np.float64)
    if truth.ndim != 2 or truth.shape[1] != HORIZON:
        raise ValueError(f"truth 必须有 {HORIZON} 列期限收益")
    valid = np.isfinite(truth)
    scaled = np.zeros(truth.shape, dtype=np.float32)
    np.divide(truth, PATH_UNIT, out=scaled, where=valid)
    y = torch.as_tensor(scaled, device=device)
    mask = torch.as_tensor(valid, device=device)
    days = []
    for date, sl in zip(raw.dates, raw.parts, strict=True):
        date_key = int(pd.Timestamp(str(date)).strftime("%Y%m%d"))
        rows = np.flatnonzero(valid[sl, -1])
        # 与 uniform pack 的平均名次 / 当日成熟数相同，分档边界落在较低档。
        rank2 = (2 * pd.Series(truth[sl, -1][rows]).rank(method="average").to_numpy()).astype(np.int64)
        bins = (rank2 * BINS - 1) // (2 * len(rows)) if rows.size else rank2
        a, r, b = torch.as_tensor(np.stack((rows, rank2, bins)), device=device)
        days.append(_DayTargets(date_key, a, r, b, y[sl], mask[sl]))
    return tuple(days)


def _sample_pairs(n, date_key, pair_seed, epoch) -> np.ndarray:
    if n < 2:
        return np.empty((2, 0), dtype=np.int64)
    rng = np.random.default_rng(np.random.SeedSequence([pair_seed, date_key, epoch]))
    pairs = rng.integers(0, n, size=(2, PAIR_COUNT), dtype=np.int64)
    return pairs[:, pairs[0] != pairs[1]]


def _rank_loss(score, day, loss, pair_seed, epoch):
    score = score.to(torch.promote_types(score.dtype, torch.float32))
    n = len(day.rows)
    pairs = _sample_pairs(n, day.date_key, pair_seed, epoch)
    p, q = torch.as_tensor(pairs, device=score.device)
    l, r = day.rows[p], day.rows[q]
    binned = loss.startswith("binned_")
    target = day.bins if binned else day.rank2
    delta = target[p] - target[q]
    keep = delta != 0
    if loss.endswith("_gain") and n:
        weight = delta.abs().to(score.dtype)
        if not binned:
            weight = weight / (2 * n)  # |Δ分位|，不是原始收益差或未缩放的名次差
    else:
        weight = keep.to(score.dtype)
    margin = (score[l] - score[r]).masked_fill(~keep, 0) * delta.sign()
    w_sum = weight.sum()
    # 只兜底全零；连续权重之和在 (0, 1) 时也必须按实际权重归一。
    rank = (weight * F.softplus(-margin)).sum() / w_sum.masked_fill(w_sum == 0, 1)
    ess = w_sum.square() / weight.square().sum().masked_fill(w_sum == 0, 1)
    return rank, keep.sum(), ess


def _day_losses(model, dat, tg, i, *, arch, loss, pair_seed, epoch):
    if arch not in ARMS or loss not in LOSSES or epoch < 1:
        raise ValueError(f"无效的 architecture/loss/epoch: {arch}/{loss}/{epoch}")
    day = tg[i]
    score, path = model(*dat.inputs(i, arch))  # 成熟筛选仅作用于损失，不能改变四路同业聚合。
    rank, pairs, ess = _rank_loss(score, day, loss, pair_seed, epoch)
    path = path.to(torch.promote_types(path.dtype, torch.float32)).masked_fill(~day.mask, 0)
    counts = day.mask.sum(dim=0)
    per_head = F.smooth_l1_loss(path, day.y.to(path.dtype), reduction="none", beta=1.0).sum(dim=0)
    curve = (per_head / counts.clamp_min(1)).sum() / (counts > 0).sum().clamp_min(1)
    return rank, curve, pairs, ess


def step(model, opt, dat, tg, i, *, arch, loss, pair_seed, epoch) -> torch.Tensor:
    """更新一个完整日；依次返回 total、rank、未加权 curve、裁剪前全局范数、非零权重对数、ESS。"""
    opt.zero_grad(set_to_none=True)
    rank, curve, pairs, ess = _day_losses(model, dat, tg, i, arch=arch, loss=loss,
                                         pair_seed=pair_seed, epoch=epoch)
    total = rank + PATH_WEIGHT * curve
    total.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_NORM, foreach=True)
    opt.step()
    return torch.stack((total.detach(), rank.detach(), curve.detach(), norm, pairs, ess))


def gradient_probe(model, dat, tg, i, *, arch, loss, pair_seed, epoch) -> dict[str, float | int | None]:
    """双头之前的共享表示上比较梯度；ratio = path_norm/rank_norm，未定义时为 None。"""
    shared = []
    device = tg[i].y.device
    devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices), torch.enable_grad():
        with model.heads.register_forward_pre_hook(lambda _, inputs: shared.append(inputs[0])):
            rank, curve, pairs, ess = _day_losses(model, dat, tg, i, arch=arch, loss=loss,
                                                 pair_seed=pair_seed, epoch=epoch)
        (z,) = shared
        (g_rank,) = torch.autograd.grad(rank, z, retain_graph=True)
        (g_path,) = torch.autograd.grad(PATH_WEIGHT * curve, z)
    r, p = (g.detach().flatten().to(torch.float64) for g in (g_rank, g_path))
    rn, pn, dot, n, effective = torch.stack((r.norm(), p.norm(), r.dot(p), pairs, ess)).tolist()
    ratio = pn / rn if rn > 0 else None
    cosine = dot / rn / pn if rn > 0 and pn > 0 else None
    if not all(math.isfinite(x) for x in (rn, pn, dot, effective, ratio, cosine) if x is not None):
        raise FloatingPointError("共享表示梯度诊断出现非有限值")
    return {"rank_norm": rn, "path_norm": pn, "ratio": ratio,
            "cosine": min(1.0, max(-1.0, cosine)) if cosine is not None else None,
            "pairs": int(n), "ess": effective}
