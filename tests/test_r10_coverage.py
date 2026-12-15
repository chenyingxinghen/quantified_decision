import numpy as np
import pandas as pd
import pytest
from scripts.experiments.train_r10_coverage import full_ids, f
from scripts.eval.audit_r10_coverage import paired, effects, bootstrap, ARMS


def test_full_r10_days_match_mask():
    y = np.array([1.,np.nan,3.,0.,-np.inf,4.,5.])
    slices = [slice(0,3),slice(3,5),slice(5,7)]
    common = [np.array([0]),np.array([],dtype=int),np.array([6])]
    days = full_ids(y,slices,common)
    assert [d.tolist() for d in days]==[[0,2],[3],[5,6]]
    with pytest.raises(ValueError,match='invalid common subset'):
        full_ids(y,slices,[np.array([1]),*common[1:]])


def test_full_pool_uniform_equals_baseline_and_top50_draws():
    y = np.arange(200,dtype=float)
    days = [np.arange(100),np.arange(100,200)]
    trials = []
    for mask in (np.zeros_like(y),f.attention(y,days,50)):
        pairs, counts = f.make_pairs(y,days,mask,np.random.default_rng(12))
        trials.append(pairs)
        assert counts[0] == 2
    original = f.ref.pairs_for(y,days,np.random.default_rng(12))
    for p in trials:
        np.testing.assert_array_equal(p[:3],original)
        assert p[-1].sum()==pytest.approx(len(p[0]))
    assert (trials[0][-1]==1).all() and trials[1][-1].max()>1


def test_shared_days_effects_and_synchronous_bootstrap():
    rows = []
    for year in (2014,2018):
        for seed in (7,27):
            for day in range(24):
                for mode in ('live','off'):
                    for arm, change in zip(ARMS,[0,1,3,6]):
                        value = year+seed+day+change+(mode=='live')
                        if day==0 and arm=='C' or day==1 and arm=='A' and mode=='off':
                            value=np.nan
                        rows.append(dict(year=year,seed=seed,date=str(day),mode=mode,arm=arm,net_excess=value))
    live, switches = paired(pd.DataFrame(rows),'net_excess')
    assert len(live.dropna())==92 and len(switches)==88 and (switches==1).all().all()
    result = effects(live).mean()
    assert result.to_dict()=={'B-A':1,'D-C':3,'C-A':3,'D-B':5,'D-A':6,'interaction':2}
    bands = bootstrap(live,10,101).set_index('effect')
    for col in ['lower','upper']:
        np.testing.assert_allclose(bands[col],result)
