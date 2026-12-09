from __future__ import annotations

import torch
from torch.nn import functional as F

from config.labels import ENERGY_CLIP


def relevance(target: torch.Tensor, bins: int = 5) -> torch.Tensor:
    values, counts = torch.unique(target.reshape(-1), sorted=True, return_counts=True)
    order = torch.searchsorted(values, target.reshape(-1).contiguous())
    first = counts.cumsum(0) - counts
    return ((2 * first + counts - 1) * bins // (2 * target.numel()))[order]


def lambda_ndcg(scores: torch.Tensor, rel: torch.Tensor, k: int = 5) -> torch.Tensor:
    scores = scores.reshape(-1)
    n = len(scores)
    if n < k or torch.all(rel == rel[0]):
        return scores.sum() * 0
    with torch.no_grad():
        gain = torch.exp2(rel.to(scores.dtype)) - 1
        disc = torch.log2(torch.arange(k, device=scores.device, dtype=scores.dtype) + 2).reciprocal()
        ideal = gain.topk(k).values @ disc
        top = torch.argsort(scores, descending=True, stable=True)[:k]
        at = torch.zeros_like(scores)
        at[top] = disc.to(scores.dtype)
        gap = gain[top, None] - gain[None, :]
        pair = (at[None, :] == 0) | (disc[:, None] > at[None, :])
        weight = gap.abs() * (disc[:, None] - at[None, :]).abs() * pair / ideal
    # Rank only determines the weight; score differences carry gradients, including for inversions.
    margin = (scores[top, None] - scores[None, :]) * gap.sign()
    return (weight * F.softplus(-margin)).sum() / weight.sum()


def huber_ndcg(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return 0.5 * F.huber_loss(pred, target / ENERGY_CLIP, delta=1.0) + 0.5 * lambda_ndcg(pred, relevance(target))
