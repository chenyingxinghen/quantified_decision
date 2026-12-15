import copy

import torch
from torch import nn

from core.eval.market_frequency import MarketGradientBuffer


class SmallMarket(nn.Module):
    def __init__(self):
        super().__init__()
        self.market = nn.Linear(2, 3)
        self.market_read = nn.Linear(3, 3)
        self.market_path = nn.Linear(3, 2)

    def forward(self, x):
        return self.market_path(self.market_read(self.market(x)))


def test_accumulated_gradient_is_valid_label_weighted_mean():
    torch.manual_seed(7)
    model = SmallMarket(); reference = copy.deepcopy(model)
    buffer = MarketGradientBuffer(model)
    xs = [torch.randn(2, 2), torch.randn(3, 2)]
    ys = [torch.randn(2, 2), torch.randn(3, 2)]
    ys[0][0, 0] = float('nan')
    for x, y in zip(xs, ys):
        buffer.accumulate(model(x), y)
    assert all(p.grad is None for p in model.parameters())
    buffer.flush()
    target = torch.cat(ys); valid = torch.isfinite(target)
    error = (reference(torch.cat(xs)) - target.masked_fill(~valid, 0)).masked_fill(~valid, 0)
    (.2*error.square().sum()/valid.sum()).backward()
    for a, b in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(a.grad, b.grad)
    assert buffer.count == 0 and all(v is None for v in buffer.sums)


def test_single_block_matches_combined_loss_and_skipped_head_does_not_step():
    torch.manual_seed(27)
    model = SmallMarket(); reference = copy.deepcopy(model)
    x = torch.randn(3, 2); y = torch.randn(3, 2)
    buffer = MarketGradientBuffer(model)
    out = model(x); buffer.accumulate(out, y)
    model.market(x).square().mean().backward(); buffer.flush()
    (reference.market(x).square().mean() + .2*(reference(x)-y).square().mean()).backward()
    for a, b in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(a.grad, b.grad)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.1)
    opt.step(); opt.zero_grad(set_to_none=True)
    before = model.market_path.weight.detach().clone()
    out = model(x); buffer.accumulate(out, y)
    model.market(x).square().mean().backward()
    opt.step()
    assert torch.equal(before, model.market_path.weight)
    assert model.market_path.weight.grad is None


def test_missing_market_targets_do_not_create_updates():
    model = SmallMarket(); buffer = MarketGradientBuffer(model)
    buffer.accumulate(model(torch.randn(2, 2)), torch.full((2, 2), float('nan')))
    buffer.flush()
    assert all(p.grad is None for p in model.parameters())
