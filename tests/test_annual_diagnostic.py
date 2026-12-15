import numpy as np
import pandas as pd
import pytest
import torch

from config.research import HISTORY
from core.data.annual_panel import annual_dates
from core.models.multibranch import JointRank


def test_annual_panel_reads_no_next_year_quotes():
    calendar = pd.Index(pd.bdate_range('2009-01-01', '2024-12-31').strftime('%Y-%m-%d'))
    window = annual_dates(calendar, 2024)
    assert window.first == '2024-01-01'
    assert window.last_signal == '2024-12-27'
    assert window.last_quote == '2024-12-31'
    assert window.axis[HISTORY - 1] == window.first
    with pytest.raises(ValueError, match='开发期'):
        annual_dates(calendar, 2025)


def test_joint_overlapping_blocks_match_daily_outputs_and_gradients():
    torch.manual_seed(23)
    model = JointRank()
    n_days, n_stock, n_group = 3, 5, 2
    rank = torch.randn(n_stock * n_days, 49)
    stage = torch.randn(n_stock, HISTORY + n_days - 1, 8)
    industry = torch.randn(n_group, HISTORY + n_days - 1, 8)
    market = torch.randn(HISTORY + n_days - 1, 17)
    stage[..., -1] = (stage[..., -1] > 0).float()
    stage[-1] = 0
    industry[..., -1] = (industry[..., -1] > 0).float()
    stock = torch.arange(n_stock).repeat(n_days)
    day = torch.arange(n_days).repeat_interleave(n_stock)
    members = torch.tensor([0, 1, 0, 1, 2]).repeat(n_days)
    daily = []
    for i in range(n_days):
        select = slice(i, i + HISTORY)
        rows = day == i
        daily.append(model(rank[rows], stage[:, select], industry[:, select], members[rows], market[select])[0])
    expected = torch.cat(daily)
    block = model.block_score(rank, stage, industry, market, stock, members, day)
    torch.testing.assert_close(block, expected, atol=3e-7, rtol=1e-5)
    trainable = list(model.stage.parameters()) + list(model.industry.parameters())
    for actual, want in zip(torch.autograd.grad(block.sum(), trainable),
                            torch.autograd.grad(expected.sum(), trainable), strict=True):
        torch.testing.assert_close(actual, want, atol=3e-6, rtol=1e-5)


def test_static_joint_equals_four_branch_on_zero_context():
    model = JointRank()
    x = torch.randn(10, 49)
    expect = model(x, torch.zeros(10, HISTORY, 8), torch.zeros(0, HISTORY, 8),
                   torch.zeros(10, dtype=torch.long), torch.zeros(HISTORY, 17))[0]
    torch.testing.assert_close(model.snapshot_score(x), expect)
