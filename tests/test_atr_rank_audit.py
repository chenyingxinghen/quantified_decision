from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from scripts.eval.audit_atr_rank import KEY, score, paired
from scripts.experiments import train_atr_rank_objective as train


def test_common_maturity_and_rng(tmp_path, monkeypatch):
    monkeypatch.setattr(train,'TARGET_ROOT',tmp_path)
    (tmp_path/'2014').mkdir()
    keys = pd.DataFrame(dict(date=['a']*4+['b']*3, code=list('abcdefg')))
    y = keys.assign(energy=[0,1,np.nan,3,4,5,6], r_10=[6,5,4,np.nan,2,1,0],
                    net=[0,0,2,3,4,np.nan,6])
    file = tmp_path/'2014/train_2013.parquet'
    y.to_parquet(file,index=False)
    raw = SimpleNamespace(keys=keys,parts=[slice(0,4),slice(4,7)])
    panel = SimpleNamespace(days=2, rank=keys, panel=SimpleNamespace(raw=raw))
    labels, ids = train.read_targets(panel,2013,2014)
    assert [g.tolist() for g in ids] == [[0,1],[4,6]]
    a,b,c = [train.pairs_for(v,ids,np.random.default_rng(7)) for v in labels]
    np.testing.assert_array_equal(a[:2],b[:2])
    np.testing.assert_array_equal(a[2],-b[2])
    np.testing.assert_array_equal(c[0],a[0][a[0]>=4])
    y.iloc[::-1].to_parquet(file,index=False)
    with pytest.raises(ValueError,match='keys differ'):
        train.read_targets(panel,2013,2014)


@pytest.mark.parametrize('missing',['net','r_10'])
def test_fifth_missing_no_replacement(missing):
    labels = pd.DataFrame(dict(code=list('abcdef'),date='a',net=.01,gross=.02,r_10=.02,
                               reason='time_stop',blocked_days=0,hold=7,filled=True))
    labels.loc[4,missing]=np.nan
    frame = pd.DataFrame([dict(date='a',top5='a|b|c|d|e',market10=-.1,r10_ic=.1,
                               excess=np.nan if missing=='r_10' else 0.)])
    result = score(frame,labels.set_index(KEY),labels.groupby('date')[['net','gross','r_10']].mean()).iloc[0]
    assert pd.isna(result.joint_net)
    assert pd.isna(result.net_excess) == (missing=='net')
    assert pd.isna(result.time_stop) == (missing=='net')


def test_context_comparison_excludes_unpaired_days_per_metric():
    frame = pd.DataFrame(dict(date=['a','b']*2,arm=['live']*2+['off']*2,
                              net=[.1,.2,.3,np.nan],energy_ic=[.2,.3,.4,.5]))
    result = pd.DataFrame(paired(frame,['live','off'])).set_index('metric')
    assert result.loc['net'].tolist()==[1,.1,.3]
    assert result.loc['energy_ic','days']==2
