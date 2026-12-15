import pytest
import torch
from core.models.temporal_batch import BatchedTemporal
from core.models.temporal_joint import TemporalJoint, three_head_loss


def inputs(days, groups):
    torch.manual_seed(123)
    day = torch.arange(days).repeat_interleave(torch.arange(days)%3+3)
    n = len(day)
    stage = torch.randn(5, 59+days, 8)
    industry = torch.randn(groups, 59+days, 8)
    for x in (stage, industry): x[..., -1] = x[..., -1] > -.5
    return (torch.randn(n, 49), stage, industry, torch.randn(59+days, 17),
            torch.arange(n)%5, torch.arange(n)%(groups+1), day)


@pytest.mark.parametrize('days,groups', [(2,0), (4,2), (8,1), (3,3)])
def test_outputs_gradients_and_update(days, groups):
    args = inputs(days, groups)
    old = TemporalJoint(); new = BatchedTemporal(); new.load_state_dict(old.state_dict())
    n = len(args[0]); market = torch.randn(days, 10); market[-1, 4:] = torch.nan
    truth = torch.randn(n), torch.randn(n, 10), market, args[-1], True
    a, b = [m.block_outputs(*args) for m in (old, new)]
    for key in a: torch.testing.assert_close(a[key], b[key], atol=2e-6, rtol=1e-5)
    for out in (a, b): three_head_loss(out, *truth)[0].backward()
    for p, q in zip(old.parameters(), new.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad, atol=2e-6, rtol=1e-4)
    for m in (old, new): torch.optim.AdamW(m.parameters(), lr=.001).step()
    for p, q in zip(old.parameters(), new.parameters(), strict=True):
        torch.testing.assert_close(p, q, atol=1e-5, rtol=1e-5)


def test_day_local_and_ordered():
    args = inputs(4, 2); model = BatchedTemporal()
    before = model.block_outputs(*args)
    args[0][args[-1]==2] += 50
    after = model.block_outputs(*args)
    for key in ('score','path','residual'):
        mask = args[-1]!=2
        torch.testing.assert_close(before[key][mask], after[key][mask], rtol=0, atol=0)
    with pytest.raises(ValueError): model.block_outputs(*args[:-1], args[-1].flip(0))


def test_restricted_gradient_routes():
    model = BatchedTemporal(restricted=True)
    out = model.block_outputs(*inputs(3, 2))
    out['market'].sum().backward()
    assert all((p.grad is not None)==k.startswith('market_path.') for k,p in model.named_parameters())
    model.zero_grad(set_to_none=True)
    out['score'].sum().backward()
    assert model.market.input.weight.grad.abs().sum()>0
    assert model.market_path.weight.grad is None
