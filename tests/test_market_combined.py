import torch
from core.models.market_combined import MarketCombined


def inputs():
    torch.manual_seed(11)
    stage = torch.randn(3,61,8); stage[..., -1] = 1
    return (torch.randn(6,49),stage,stage[:1],torch.randn(61,17),torch.arange(6)%3,
            torch.zeros(6,dtype=torch.long),torch.arange(6)//3)


def test_small_capacity_and_stock_only_supervision():
    args = inputs(); model = MarketCombined()
    market,stock = model.groups()
    assert sum(p.numel() for p in market) == 1738
    assert not set(market).intersection(stock)
    out = model.block_outputs(*args)
    (out['market'].sum() + out['score'].sum() + out['residual'].sum()).backward()
    assert model.market.input.weight.grad is not None
    assert model.market_path.weight.grad is not None


def test_market_loss_does_not_shape_market_state():
    args = inputs(); model = MarketCombined()
    model.block_outputs(*args)['market'].sum().backward()
    assert model.market.input.weight.grad is None
    assert model.market_read.out[0].weight.grad is None
    model.zero_grad(set_to_none=True)
    model.block_outputs(*args)['score'].sum().backward()
    assert model.market.input.weight.grad is not None
    # The market readout only feeds the frozen-input path head, so it stays at initialization here.
    assert model.market_read.out[0].weight.grad is None
