import copy

import pytest
import torch
from torch import nn

from core.eval.market_frequency import MarketGradientBuffer
from core.eval.temporal_fast import CountedMarketBuffer, market_counts, measure_buffered
from scripts.experiments.train_market_frequency import measure


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.market = nn.Linear(2, 3)
        self.market_read = nn.Linear(3, 3)
        self.market_path = nn.Linear(3, 2)

    def forward(self, x):
        return self.market_path(self.market_read(self.market(x)))


def test_counted_buffer_matches_gradients_and_update():
    torch.manual_seed(7)
    a = Model(); b = copy.deepcopy(a)
    old = MarketGradientBuffer(a); fast = CountedMarketBuffer(b)
    for _ in range(4):
        x = torch.randn(3, 2); y = torch.randn(3, 2); y[0, 0] = float('nan')
        old.accumulate(a(x), y)
        fast.accumulate_counted(b(x), y, sum(market_counts(y)))
        fast.check_block()
    old.flush(); fast.flush()
    for p, q in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)
    for model in (a, b):
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        torch.optim.AdamW(model.parameters(), lr=.001).step()
    for p, q in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(p, q, rtol=0, atol=0)


def test_counted_nonfinite_rejected_before_update():
    model = Model(); buffer = CountedMarketBuffer(model)
    buffer.accumulate_counted(model(torch.full((1, 2), float('inf'))), torch.ones(1, 2), 2)
    with pytest.raises(ValueError, match='nonfinite'):
        buffer.check_block()


class Panel:
    rank = torch.arange(15).reshape(5, 3).float().numpy()

    def rows(self, ds):
        return [slice(0, 2), slice(2, 5)][ds.start]


class Bank:
    def inputs(self, ds, rs):
        return (ds.start,)


class MeasureModel(nn.Module):
    def block_outputs(self, rank, day):
        return {'score': rank[:, 0], 'residual': rank[:, :2],
                'market': torch.ones(1, 2)*(day+1)}


@pytest.mark.parametrize('batch_days', [1, 2, 32])
def test_measure_matches_daily_reference(batch_days):
    targets = (torch.tensor([1., 3., 2., float('nan'), 4.]),
               torch.arange(10).reshape(5, 2).float(), torch.tensor([[1., 2.], [3., float('nan')]]))
    args = (MeasureModel(), Panel(), Bank(), targets, torch.device('cpu'), range(2))
    old = measure(*args); new = measure_buffered(*args, batch_days=batch_days)
    for key in old:
        torch.testing.assert_close(torch.as_tensor(old[key]), torch.as_tensor(new[key]),
                                   rtol=0, atol=0, equal_nan=True)
