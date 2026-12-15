"""§33 的有界数据搬运；块只决定传输顺序，不改变逐日更新。"""
from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from torch.nn import functional as F

from scripts.experiments.return_path_controls_loss import PAIR_COUNT, _sample_pairs
from scripts.experiments.return_path_full_train_data import check
from scripts.experiments.return_path_joint_protocol import GRAD_NORM, MAX_DAILY, PATH_WEIGHT

BLOCK_DAYS = 8
_RANK_ALIGNMENT_ROWS = 64  # FP32 日视图保持 CUDA 独立分配时的 256 字节对齐。
_TARGET_FIELDS = ('rows', 'rank2', 'bins', 'y', 'mask')


def resident_targets(bank, device, deadline):
    """原样搬运日目标（包括布尔掩码的布局），供同一个 fit bank 的各臂复用。"""
    days = []
    for day in bank.day_targets:
        check(deadline)
        days.append(replace(day, **{k: getattr(day, k).to(device, non_blocking=True)
                                   for k in _TARGET_FIELDS}))
    check(deadline)
    return tuple(days)


def staged_step(model, opt, inputs, targets, i, *, arch, pairs):
    """§33 binned_gain 的预搬运入口；保留旧 controls_loss.py 供绑定 SHA 的复现。"""
    opt.zero_grad(set_to_none=True)
    day = targets[i]
    score, path = model(*inputs.inputs(i, arch))
    score = score.to(torch.promote_types(score.dtype, torch.float32))
    p, q = pairs
    l, r = day.rows[p], day.rows[q]
    delta = day.bins[p] - day.bins[q]
    keep = delta != 0
    weight = delta.abs().to(score.dtype) if len(day.rows) else keep.to(score.dtype)
    margin = (score[l] - score[r]).masked_fill(~keep, 0) * delta.sign()
    w_sum = weight.sum()
    rank = (weight * F.softplus(-margin)).sum() / w_sum.masked_fill(w_sum == 0, 1)
    ess = w_sum.square() / weight.square().sum().masked_fill(w_sum == 0, 1)

    path = path.to(torch.promote_types(path.dtype, torch.float32)).masked_fill(~day.mask, 0)
    counts = day.mask.sum(dim=0)
    per_head = F.smooth_l1_loss(path, day.y.to(path.dtype), reduction='none', beta=1.0).sum(dim=0)
    curve = (per_head / counts.clamp_min(1)).sum() / (counts > 0).sum().clamp_min(1)
    total = rank + PATH_WEIGHT * curve
    total.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_NORM, foreach=True)
    opt.step()
    return torch.stack((total.detach(), rank.detach(), curve.detach(), norm, keep.sum(), ess))


@dataclass(frozen=True)
class _Layout:
    day: int
    rank: slice
    pairs: slice


def pack_block(bank, order, pair_seed, epoch, rank_buffer, pair_buffer):
    """按原训练日序打包有效长度；pair_buffer 存 [对数, 2]，取用时转置。"""
    rank_end = pairs_end = 0
    layout = []
    for day in order:
        k, j = bank.refs[day]
        window = bank.devices[k]
        rank = window.rank[window.raw.parts[j]]
        target = bank.day_targets[day]
        pairs = _sample_pairs(len(target.rows), target.date_key, pair_seed, epoch)
        # 对齐缓冲地址，避免改变 GEMM 的输入对齐；不把空隙送入模型。
        align = _RANK_ALIGNMENT_ROWS
        rank_start = (rank_end + align - 1) // align * align
        r = rank_start + len(rank)
        p = pairs_end + pairs.shape[1]
        if r > len(rank_buffer) or p > len(pair_buffer):
            raise ValueError('整日输入超出预分配的 staging 块')
        rank_buffer[rank_start:r].copy_(rank)
        pair_buffer[pairs_end:p].copy_(torch.from_numpy(pairs.T))
        layout.append(_Layout(int(day), slice(rank_start, r), slice(pairs_end, p)))
        rank_end, pairs_end = r, p
    return layout, rank_end, pairs_end


class _Slot:
    def __init__(self, max_rows, rank_columns, device):
        capacity = BLOCK_DAYS * (max_rows + _RANK_ALIGNMENT_ROWS - 1)
        self.host_rank = torch.empty((capacity, rank_columns), dtype=torch.float32, pin_memory=True)
        self.host_pairs = torch.empty((BLOCK_DAYS * PAIR_COUNT, 2), dtype=torch.long, pin_memory=True)
        self.rank = torch.empty_like(self.host_rank, device=device)
        self.pairs = torch.empty_like(self.host_pairs, device=device)
        self.copied = torch.cuda.Event()
        self.used = False


@dataclass(frozen=True)
class _StagedInputs:
    bank: object
    day: int
    rank: torch.Tensor

    def inputs(self, i, arch):
        if i != self.day:
            raise ValueError('staging 数据与当前训练日不一致')
        # 复用原来的行业/市场/个股历史 gather；仅替换 rank 的传输。
        k, j = self.bank.refs[i]
        _, *rest = self.bank.devices[k].inputs(j, arch)
        return self.rank, *rest


class StagedBank:
    """双缓冲、同一条 CUDA stream。每次 yield 后须在该流提交整日更新再推进。"""

    def __init__(self, bank, device, deadline):
        max_rows = max(sl.stop - sl.start for sl in bank.raw.parts)
        if not 0 < max_rows <= MAX_DAILY:
            raise ValueError(f'staging 每日候选数越界：{max_rows}')
        self.bank = bank
        self.device = torch.device(device)
        self.stream = torch.cuda.current_stream(self.device)
        self.targets = resident_targets(bank, self.device, deadline)
        rank_columns = bank.devices[0].rank.shape[1]
        self.slots = [_Slot(max_rows, rank_columns, self.device) for _ in range(2)]
        self.next_slot = 0
        check(deadline)

    def updates(self, order, *, pair_seed, epoch, deadline):
        if torch.cuda.current_stream(self.device) != self.stream:
            raise ValueError('staging 必须与训练使用同一条 CUDA stream')
        for start in range(0, len(order), BLOCK_DAYS):
            check(deadline)
            slot = self.slots[self.next_slot]
            self.next_slot = 1 - self.next_slot
            if slot.used:
                # 事件只保护 CPU 写入；流内 FIFO 保护 GPU 上仍被 backward 读取的旧数据。
                slot.copied.synchronize()
            layout, r, p = pack_block(self.bank, order[start:start + BLOCK_DAYS], pair_seed,
                                       epoch, slot.host_rank, slot.host_pairs)
            slot.rank[:r].copy_(slot.host_rank[:r], non_blocking=True)
            slot.pairs[:p].copy_(slot.host_pairs[:p], non_blocking=True)
            slot.copied.record(self.stream)
            slot.used = True
            for entry in layout:
                yield (entry.day, _StagedInputs(self.bank, entry.day, slot.rank[entry.rank]),
                       slot.pairs[entry.pairs].T)
