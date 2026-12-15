"""单一干预：市场辅助头正常训练，但其损失不更新共享市场表示。"""
from __future__ import annotations

import torch
from core.models.temporal_joint import TemporalJoint


def _detach_input(module, args):
    return (args[0].detach(),)


class MarketGradientIsolated(TemporalJoint):
    def __init__(self):
        super().__init__()
        # 仅市场头入口断梯度；context仍消费原始mh，排序/残差梯度不变。
        self.market_path.register_forward_pre_hook(_detach_input)


def make_market_gradient_model(arm, seed):
    torch.manual_seed(seed)
    if arm == 'temporal_multi':
        return TemporalJoint()
    if arm == 'market_detached':
        return MarketGradientIsolated()
    raise ValueError(f'unregistered market gradient arm: {arm}')
