import numpy as np
import pandas as pd
import torch
from scripts.eval import audit_r10_score_grad as audit
from scripts.eval.summarize_r10_grad import matches, head_counts


def test_decomposition_matches_training_backward_with_missing_energy():
    x = torch.linspace(1.,-1.,120,requires_grad=True)
    energy = torch.linspace(-.5,.5,120)
    energy[::3] = float('nan')
    den = energy.isfinite().sum()
    y = np.linspace(-.5,.4,120)
    days = [np.arange(120)]
    rows = slice(0,120)
    targets = audit.head.head_targets(y,days,np.arange(120),[rows])
    pairs,_ = audit.f.make_pairs(y,days,audit.f.attention(y,days,20),np.random.default_rng(7))
    real = audit.f._term(x,energy,den) + .1*audit.combo.mix_loss(x,rows,pairs,targets,1)
    real.backward()
    g = audit.descent(x,energy,den,rows,pairs,targets,1)
    torch.testing.assert_close(g[:,2:5].sum(1),-1e6*x.grad,rtol=2e-5,atol=2e-3)
    assert (g[::3,2]==0).all()
    assert (g[:5,4]<0).all() and g[5,4]==0


def test_pair_endpoints_symmetric_without_depth_or_energy():
    pairs = (np.array([0]),np.array([1]),np.array([1.]),np.array([3.]))
    g = audit.descent(torch.zeros(2),torch.full((2,),torch.nan),torch.tensor(0),
                      slice(0,2),pairs,[None],1)
    assert (g[:,2]==0).all() and (g[:,4]==0).all()
    torch.testing.assert_close(g[:,3],3*g[:,5])
    assert g[0,3]>0 and g[0,3]==-g[1,3]


def test_k20_preserves_mass_and_favors_top_boundary_over_bottom():
    y = np.arange(500,dtype=float)
    ids = [np.arange(len(y))]
    focus = audit.f.attention(y,ids,20)
    (a,b,_,w),_ = audit.f.make_pairs(y,ids,focus,np.random.default_rng(27))
    np.testing.assert_allclose(w.mean(),1.)
    assert (w[focus[a]!=focus[b]]>1).all()
    bottom = ((a<20) != (b<20)) & (focus[a]==focus[b])
    assert bottom.any() and (w[bottom]==.75).all()


def test_matched_pairs_exclude_far_apart_volatility_and_count_ties_half():
    d = pd.DataFrame(dict(date='day',year=2020,code=list('abcd'),vol=[1.,1.1,2.,1.],
                          r_10=[.1,-.5,-.5,-.1],r10_reason=['scheduled','delisted','delisted','scheduled']))
    for key in ['cs49','extra','k7','k27','close','log_mktcap_cs']:
        d[key] = [1.,1.,2.,0.]
    result,_ = matches(d)
    z = result.set_index(['group','matched'])
    assert z.loc[('delist',False),'cs49']==.25 and z.loc[('delist',True),'cs49']==.5
    assert z.loc[('delist',True),'down_codes']==1 and z.loc[('loss',True),'k20h5']==1


def test_head_uses_full_day_tie_order_including_missing_labels():
    d = pd.DataFrame(dict(date='day',year=2020,code=list('baced'),cs49=1.,
                          r_10=[.1,.2,.3,np.nan,-.5],r10_reason=['ok','ok','ok','missing','delisted']))
    h = d[['date','year','code']].assign(r10=d.r_10,delisted=d.r10_reason.eq('delisted'))
    z = head_counts(d,h).set_index('group')
    assert z.loc['missing','low']==1 and z.loc['delist','low']==0
