import numpy as np
import pytest
import torch

from core.models.multibranch import JointRank
from core.models.temporal_joint import (BaselineThreeHead, OrderedReadout, TemporalJoint,
                                         finite_mse, three_head_loss)
from core.eval.temporal_joint_fit import _term


def inputs(days=2, groups=2):
    torch.manual_seed(77)
    rank = torch.randn(days*3, 49)
    stage = torch.randn(3, 59+days, 8); stage[..., -1] = 1
    industry = torch.randn(groups, 59+days, 8); industry[..., -1] = 1
    market = torch.randn(59+days, 17)
    return (rank, stage, industry, market, torch.arange(3).repeat(days),
            torch.tensor([0, 1, groups] if groups else [0, 0, 0]).repeat(days),
            torch.arange(days).repeat_interleave(3))


def test_baseline_score_exactly_matches_old_model():
    torch.manual_seed(7); old = JointRank()
    torch.manual_seed(7); new = BaselineThreeHead()
    x = inputs()
    torch.testing.assert_close(old.block_score(*x), new.block_outputs(*x)['score'], rtol=0, atol=0)


@pytest.mark.parametrize('cls', [BaselineThreeHead, TemporalJoint])
@pytest.mark.parametrize('groups', [0, 2])
def test_outputs_and_all_three_supervision_gradients(cls, groups):
    model = cls(); x = inputs(groups=groups)
    out = model.block_outputs(*x)
    assert out['score'].shape == (6,)
    assert out['path'].shape == (6, 10)
    assert out['market'].shape == (2, 10)
    loss, stats = three_head_loss(out, torch.randn(6), torch.randn(6, 10),
                                  torch.randn(2, 10), x[-1], True)
    loss.backward()
    for head in (model.stock_path, model.market_path):
        assert head.weight.grad is not None
        assert torch.isfinite(head.weight.grad).all() and head.weight.grad.abs().sum() > 0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert set(stats) == {'score', 'stock', 'market'}


def test_no_future_input_and_block_boundary_equivalence():
    model = TemporalJoint().eval(); x = inputs()
    original = model.block_outputs(*x)
    changed = [v.clone() for v in x]
    for i in (1, 2, 3):
        changed[i][..., -1, :] += 100
    new = model.block_outputs(*changed)
    torch.testing.assert_close(original['score'][:3], new['score'][:3], rtol=0, atol=0)
    one = list(x)
    one[0] = one[0][:3]; one[4] = one[4][:3]; one[5] = one[5][:3]; one[6] = one[6][:3]
    for i in (1, 2, 3):
        one[i] = one[i][..., :60, :] if i != 3 else one[i][:60]
    short = model.block_outputs(*one)
    torch.testing.assert_close(original['score'][:3], short['score'], rtol=0, atol=0)


def test_ordered_readout_preserves_position_and_handles_missing():
    layer = OrderedReadout()
    h = torch.randn(2, 60, 16); mask = torch.ones(2, 60, 1)
    assert not torch.allclose(layer(h, mask), layer(h.flip(1), mask))
    torch.testing.assert_close(layer(h, mask*0), torch.zeros(2, 32))


def test_all_missing_loss_zero_finite_gradient():
    p = torch.randn(4, requires_grad=True)
    loss = finite_mse(p, torch.full((4,), float('nan')))
    loss.backward()
    assert loss.item() == 0 and torch.equal(p.grad, torch.zeros_like(p))


def test_oldest_stock_day_is_connected():
    model = TemporalJoint(); x = list(inputs(days=1))
    x[1].requires_grad_(True)
    model.block_outputs(*x)['score'].sum().backward()
    assert x[1].grad[:, 0, :-1].abs().sum() > 0


def test_daily_accumulation_matches_whole_block_loss():
    torch.manual_seed(1)
    score = torch.randn(6, requires_grad=True)
    residual = torch.randn(6, 10, requires_grad=True)
    market = torch.randn(2, 10, requires_grad=True)
    e, p, m = torch.randn(6), torch.randn(6, 10), torch.randn(2, 10)
    e[0] = float("nan"); p[1, :3] = float("nan"); m[1, 9] = float("nan")
    day = torch.arange(2).repeat_interleave(3)
    out = {"score": score, "residual": residual, "market": market}
    full, _ = three_head_loss(out, e, p, m, day, True)
    reference = torch.autograd.grad(full, (score, residual, market), retain_graph=True)
    denom = [torch.isfinite(e).sum(), torch.isfinite(p-m[day]).sum(), torch.isfinite(m).sum()]
    losses = []
    for d in range(2):
        take = day.eq(d)
        losses.append(_term(score[take], e[take], denom[0]) +
                      .2*_term(residual[take], p[take]-m[d:d+1], denom[1]) +
                      .2*_term(market[d:d+1], m[d:d+1], denom[2]))
    actual = torch.autograd.grad(sum(losses), (score, residual, market))
    torch.testing.assert_close(sum(losses), full)
    for a, b in zip(actual, reference):
        torch.testing.assert_close(a, b)
