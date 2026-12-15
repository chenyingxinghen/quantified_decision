import numpy as np
import torch
import pytest
from scripts.experiments import train_rank_focus as f


def test_edge():
    np.testing.assert_array_equal(f.membership(np.array([2.,3.,1.,2.]),2),[.5,1,0,.5])


@pytest.mark.parametrize('k',[1,5,20,50,100])
def test_same_draw_and_split_grad(k):
    y = np.arange(16,dtype=float)
    y[5:8] = 1
    days = [np.arange(j,j+4) for j in range(0,16,4)]
    mask = f.attention(y,days,k)
    baseline = f.ref.pairs_for(y,days,np.random.default_rng(7))
    pairs,_ = f.make_pairs(y,days,mask,np.random.default_rng(7))
    for v,w in zip(baseline,pairs[:3]):
        np.testing.assert_array_equal(v,w)
    for d in range(4):
        idx = pairs[0]//4==d
        assert pairs[3][idx].sum() == pytest.approx(idx.sum())
    score = torch.linspace(-1,1,16,requires_grad=True)
    whole = f.pair_term(score,slice(0,16),pairs)
    split = sum(f.pair_term(score[s],s,pairs) for s in (slice(0,8),slice(8,16)))
    torch.testing.assert_close(split,whole)
    torch.testing.assert_close(torch.autograd.grad(split,score)[0],torch.autograd.grad(whole,score)[0])
    uniform,_ = f.make_pairs(y,days,mask,np.random.default_rng(7),share=0)
    torch.testing.assert_close(f.pair_term(score,slice(0,16),uniform),f.ref.refit.pair_term(score,slice(0,16),baseline))
    if k>4:
        np.testing.assert_array_equal(pairs[3],1.)
    else:
        assert pairs[3].max()>1


def test_empty_day():
    x=np.array([1.])
    pairs,counts=f.make_pairs(x,[np.array([0])],x,np.random.default_rng(7))
    assert not counts.any() and not len(pairs[0])


def test_bands_do_not_refill_missing_or_break_ties():
    from scripts.eval.audit_rank_focus import bands
    y=np.arange(25.,0.,-1)
    order=np.arange(25)
    result=bands(order,y,10)
    assert result['win']==1 and result['gap']==10 and result['hit']==1
    y[0]=np.nan
    result=bands(order,y,10)
    assert np.isnan(result['gap']) and result['gap90']==9.5 and np.isnan(result['hit'])
    y[1]=np.nan
    assert np.isnan(bands(order,y,10)['gap90'])
    result=bands(order,np.ones(25),10)
    assert result['hit']==pytest.approx(.4) and result['win']==.5


def test_scope_by_metric():
    import pandas as pd
    from scripts.eval.audit_rank_focus import compare, INDEX
    idx=pd.MultiIndex.from_product([[2014,2018],[7,27],['01-01-01','02-01-01']], names=INDEX)
    data=pd.DataFrame({(5,'live'):[1.,3.]*4,(5,'off'):[0.,1.]*4,(0,'off'):[np.nan,0.]*4},index=idx)
    result=compare(data,(5,'live'),(5,'off'))
    assert result['days']==4 and result['positive']==4 and result['delta']==2
