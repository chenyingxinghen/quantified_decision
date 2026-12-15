"""市场辅助梯度跨块累计；单一AdamW，非更新块专属参数grad=None。"""
from __future__ import annotations

import torch


class MarketGradientBuffer:
    def __init__(self, model):
        self.params = list(model.market.parameters()) + list(model.market_read.parameters()) + list(model.market_path.parameters())
        self.reset()

    def reset(self):
        self.sums = [None for _ in self.params]
        self.count = 0

    def accumulate(self, prediction, target):
        valid = torch.isfinite(target)
        count = int(valid.sum())
        if not count:
            return
        error = (prediction.float() - target.masked_fill(~valid, 0)).masked_fill(~valid, 0)
        numerator = error.square().sum()
        if not torch.isfinite(numerator):
            raise ValueError('nonfinite market objective')
        grads = torch.autograd.grad(numerator, self.params, retain_graph=True, allow_unused=True)
        for i, grad in enumerate(grads):
            if grad is not None:
                if self.sums[i] is None:
                    self.sums[i] = grad.detach().clone()
                else:
                    self.sums[i].add_(grad.detach())
        self.count += count

    def flush(self):
        if self.count:
            for param, total in zip(self.params, self.sums, strict=True):
                if total is not None:
                    grad = total.mul(.2 / self.count)
                    if param.grad is None:
                        param.grad = grad
                    else:
                        param.grad.add_(grad)
        self.reset()
