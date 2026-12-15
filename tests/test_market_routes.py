import pytest
import torch
from core.models.market_routes import MarketRoute, ROUTES


def inputs():
    torch.manual_seed(11)
    stage = torch.randn(3,61,8); stage[..., -1] = 1
    return (torch.randn(6,49),stage,stage[:1],torch.randn(61,17),torch.arange(6)%3,
            torch.zeros(6,dtype=torch.long),torch.arange(6)//3)


@pytest.mark.parametrize('arm',(*ROUTES,'small'))
def test_route(arm):
    args = inputs(); model = MarketRoute(arm)
    market,stock = model.groups()
    assert sum(p.numel() for p in market)==(1738 if arm=='small' else 8346)
    assert not set(market).intersection(stock)
    for key in ('score','residual','market'):
        model.zero_grad(set_to_none=True)
        model.block_outputs(*args)[key].square().sum().backward()
        expected = arm in (('joint','market_only','small') if key=='market' else ('joint','stock_only'))
        g = model.market.input.weight.grad
        assert (g is not None and bool(g.abs().sum())) == expected
        assert (model.context_market.weight.grad is not None)==(key!='market')
        assert (model.market_path.weight.grad is not None)==(key=='market')


def test_market_update_independent_of_stock_loss():
    args = inputs(); models = [MarketRoute('market_only') for _ in range(2)]
    models[1].load_state_dict(models[0].state_dict())
    for m,w in zip(models,[1,1e6]):
        opt = torch.optim.AdamW(m.parameters())
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            out = m.block_outputs(*args)
            (out['market'].sum()+w*(out['score'].sum()+out['residual'].sum())).backward()
            m.clip(); opt.step()
    for p,q in zip(*(m.groups()[0] for m in models),strict=True):
        torch.testing.assert_close(p,q,atol=0,rtol=0)
