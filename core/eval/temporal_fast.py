"""独立性能候选；不替换已冻结实验入口或模型。"""
from __future__ import annotations

import numpy as np
import torch
from core.eval.market_frequency import MarketGradientBuffer
from scripts.eval.evaluate_temporal_joint import correlation


class CountedMarketBuffer(MarketGradientBuffer):
    """有效数训练前一次搬回CPU；每块统一检查辅助分子是否有限。"""
    def __init__(self, model):
        super().__init__(model)
        self.finite = None

    def accumulate_counted(self, prediction, target, count):
        if not count:
            return
        valid = torch.isfinite(target)
        error = (prediction.float() - target.masked_fill(~valid, 0)).masked_fill(~valid, 0)
        numerator = error.square().sum()
        finite = torch.isfinite(numerator.detach())
        self.finite = finite if self.finite is None else self.finite & finite
        grads = torch.autograd.grad(numerator, self.params, retain_graph=True, allow_unused=True)
        for i, grad in enumerate(grads):
            if grad is not None:
                if self.sums[i] is None:
                    self.sums[i] = grad.detach().clone()
                else:
                    self.sums[i].add_(grad.detach())
        self.count += count

    def check_block(self):
        if self.finite is not None and not bool(self.finite):
            raise ValueError('nonfinite market objective')
        self.finite = None


def market_counts(target):
    return torch.isfinite(target).sum(-1).cpu().tolist()


@torch.no_grad()
def measure_buffered(model, panel, bank, targets, device, selected, batch_days=32):
    """保持逐日前向与逐日IC；只合并指标/预测的设备传输。"""
    if batch_days < 1:
        raise ValueError('batch_days must be positive')
    model.eval()
    e, path, market = targets
    sums = torch.zeros(6, dtype=torch.float64, device=device)
    ics = []; pending = []; days = 0

    def drain():
        if not pending:
            return
        lengths = [len(item) for item in pending]
        packed = torch.cat(pending).cpu().numpy()
        offset = 0
        for length in lengths:
            score, energy, r10 = packed[offset:offset+length].T
            ics.append([correlation(score, energy, True), correlation(score, r10, True)])
            offset += length
        pending.clear()

    for d in selected:
        ds = slice(int(d), int(d)+1); rs = panel.rows(ds)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            out = model.block_outputs(torch.as_tensor(panel.rank[rs], device=device), *bank.inputs(ds, rs))
        truths = (e[rs], path[rs]-market[d:d+1], market[d:d+1])
        for j, (key, truth) in enumerate(zip(('score', 'residual', 'market'), truths)):
            valid = torch.isfinite(truth)
            error = (out[key].float()-truth.masked_fill(~valid, 0)).masked_fill(~valid, 0)
            # 保留原先FP32日内sum，再以FP64累计，匹配Python float累加。
            sums[2*j] += error.square().sum().double()
            sums[2*j+1] += valid.sum().double()
        pending.append(torch.stack((out['score'].float(), e[rs], path[rs, -1]), dim=1))
        days += 1
        if len(pending) >= batch_days:
            drain()
    drain()
    if not days:
        raise ValueError('selected days must not be empty')
    values = sums.cpu().numpy()
    return dict(energy_mse=values[0]/max(values[1], 1), stock_mse=values[2]/max(values[3], 1),
                market_mse=values[4]/max(values[5], 1), energy_ic=float(np.nanmean(np.array(ics)[:, 0])),
                r10_ic=float(np.nanmean(np.array(ics)[:, 1])), days=days)
