"""四路 joint 的输入消融：逐路拿掉信息后重新训练，看排序质量掉多少。

不是"训好后遮输入"的依赖性诊断——每个消融臂都从零重训，模型会重新适应
剩余信息。结构、参数量、训练配方、监督标签、数据边界与完整 joint 完全相同，
唯一差别是某一路输入被置零。
"""
from __future__ import annotations

import torch

from core.models.annual_fit import TrainingPanel, _forward as base_forward

ABLATIONS = ('no_stage', 'no_industry', 'no_market')


def ablated_forward(model, arm, data, dates, bank, device, ablate: str | None):
    if ablate is None or arm != 'joint':
        return base_forward(model, arm, data, dates, bank, device)
    # joint 的 block_score 输入：(rank x, stage, industry, market, stock, member, day)
    rows = data.rows(dates)
    x = torch.as_tensor(data.rank[rows], device=device)
    stage, industry, market, stock, member, day = bank.inputs(dates, rows)
    if ablate == 'no_stage':
        stage = torch.zeros_like(stage)
    elif ablate == 'no_industry':
        industry = torch.zeros_like(industry)
    elif ablate == 'no_market':
        market = torch.zeros_like(market)
    else:
        raise ValueError(f'unknown ablation {ablate}')
    return model.block_score(x, stage, industry, market, stock, member, day)
