import numpy as np
import pandas as pd
import pytest
import torch

from core.eval.input_value import selection, paired, path_rows, path_summary, partial_rank
from core.models.input_value import InputValue, MASKS, trailing_stats
from core.models.market_routes import MarketRoute


def sample():
    torch.manual_seed(18)
    stage = torch.randn(3,61,8)
    stage[..., -1] = 1
    stage[0,12,-1] = 0
    return (torch.randn(6,49),stage,stage[:1],torch.randn(61,17),torch.arange(6)%3,
            torch.zeros(6,dtype=torch.long),torch.arange(6)//3)


@pytest.mark.parametrize('arm', MASKS)
def test_window_coordinates(arm):
    args = sample()
    model = InputValue(arm)
    base = MarketRoute('fixed')
    base.load_state_dict(model.state_dict())
    before = [x.clone() for x in args]
    out = model.block_outputs(*args)
    start, end = MASKS[arm]
    for d in range(2):
        idx = slice(3*d,3*d+3)
        x, s, i, m, stocks, groups, days = args
        s, i, m = s[:,d:d+60].clone(), i[:,d:d+60].clone(), m[d:d+60].clone()
        s[:,start:end,:-1] = 0
        i[:,start:end,:-1] = 0
        m[start:end] = 0
        ref = base.block_outputs(x[idx], s,i,m,stocks[idx],groups[idx],days[idx]-d)
        for key in out:
            torch.testing.assert_close(out[key][d:d+1] if key=='market' else out[key][idx], ref[key])
    assert all(torch.equal(a,b) for a,b in zip(args,before))


def test_no_market_and_no_path():
    args = sample()
    model = InputValue('no_market')
    a = model.block_outputs(*args)
    args[3].neg_()
    b = model.block_outputs(*args)
    for key in ['score','residual']:
        torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
    assert not torch.equal(a['market'],b['market'])
    model = InputValue('no_path')
    out = model.block_outputs(*args)
    sum(out[k].square().sum() for k in ('score','market','residual')).backward()
    assert model.stock_path.weight.grad is None
    assert model.market_path.weight.grad is not None and model.score.weight.grad is not None


def test_stats_are_causal_and_fixed():
    args = sample()
    model = InputValue('stats')
    x = torch.randn(2,60,16)
    y = trailing_stats(x)
    for t in (0,4,19,45,59):
        expected = sum(x[:,max(t-w+1,0):t+1].mean(1) for w in (5,20,60))/3
        torch.testing.assert_close(y[:,t],expected)
    out = model.block_outputs(*args)
    out['score'].sum().backward()
    assert model.market.input.weight.grad is None
    assert model.context_market.weight.grad.abs().sum() > 0


def test_select_before_label_and_daily_pairing():
    codes = np.array(list('fedcba'))
    names, ret = selection(np.ones(6),codes,np.array([1.,1.,1.,1.,1.,np.nan]))
    assert names == 'a|b|c|d|e' and np.isnan(ret)
    a = pd.DataFrame(dict(date=['a','b'],market10=[-1.,1.],energy_ic=[1.,2.],r10_ic=[0.,1.],excess=[np.nan,.4]))
    b = a.assign(excess=[.2,.1],r10_ic=[.1,.5]).iloc[::-1]
    result = paired(a,b)
    assert result['excess_days']==1 and result['excess']==pytest.approx(.3)
    assert result['down_ic']==pytest.approx(-.1)
    with pytest.raises(ValueError):
        paired(a,b.iloc[:1])


def test_common_path_same_target_and_missing():
    p = np.arange(60,dtype=np.float32).reshape(6,10)
    m = np.ones(10,dtype=np.float32)
    truth = p+m
    truth[0,1]=np.nan
    table = path_summary(pd.DataFrame(path_rows(p,m,truth,m))).set_index('h')
    assert table.loc[0,'n']==59 and table.loc[0,'market_n']==10
    assert table.loc[0,'full']==table.loc[0,'residual']==0
    assert table.loc[0,'no_common']==1
    assert np.isnan(partial_rank(p[:,0],p[:,1],p[:,9],p[:,9]))
