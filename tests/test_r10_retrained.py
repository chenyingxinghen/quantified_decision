import numpy as np
import pandas as pd
import pytest
from scripts.eval import audit_r10_retrained as audit
from scripts.experiments.train_r10_settled import atr_for_fold


def test_risk_counts_include_picks_with_other_unknown_results():
    frame = pd.DataFrame({'date':['t','t'], 'top5':['a|b|c|d|e','a|b|c|d|f'], 'excess':[np.nan,0.]})
    lab = pd.DataFrame({'date':['t']*6, 'code':list('abcdef'), 'r_10':[-.5,.2,0.,.1,np.nan,0.],
                        'r10_reason':['delisted','resumed','scheduled','scheduled','no_entry','scheduled']})
    out = audit.positions(frame,lab)
    assert out.delisted.tolist()==[1,1]
    assert out.unknown.tolist()==[1,0]
    assert out.resumed.tolist()==[1,1]
    frame.loc[0,'top5']='a|a|b|c|d'
    with pytest.raises(ValueError,match='invalid top five'):
        audit.positions(frame,lab)


def test_common_days_are_metric_specific():
    daily = pd.DataFrame(dict(year=2022,seed=7,date=['t','t','u','u','v','v'],arm=['D','A']*3,
                             ic=[.1,0.,.3,.2,np.nan,.8],excess=[-.11,.02,np.nan,.1,.02,-.01],
                             delisted=[1,0,2,1,0,0],unknown=[0,0,1,0,0,0]))
    detail,delta = audit.paired(daily,[('D','A')])
    row = detail.iloc[0]
    assert row.ic_days==row.excess_days==2
    assert row.left_delisted==3 and row.left_paired_delisted==1
    assert row.left_ic-row.right_ic==pytest.approx(.1)
    assert row.left_excess-row.right_excess==pytest.approx(-.05)
    assert delta['D-A'].delist_effect.mean()==pytest.approx(-.05)
    assert delta['D-A'].other_effect.mean()==pytest.approx(0.)
    with pytest.raises(ValueError,match='missing model dates'):
        audit.paired(daily.iloc[:-1],[('D','A')])


def test_late_fold_keeps_alignment_and_censors_price_limit_gap():
    days = pd.bdate_range('2020-02-03', periods=28).strftime('%Y-%m-%d')
    bars = pd.DataFrame(dict(date=days, code='000001', open=100., close=100., high=102.,
                             low=98., preclose=100., limit_pct=.1, volume=100, tradestatus=1, outDate=''))
    bars = pd.concat([bars, bars.assign(code='000002')], ignore_index=True)
    keys = bars.loc[bars.date.eq(days[14]),['date','code']].iloc[::-1]
    bars.loc[18, 'limit_pct'] = np.nan
    result = atr_for_fold(keys,bars,days,days[-1],2020)
    assert result[['date','code']].equals(keys)
    assert result.reason.tolist()==['time_stop','unknown_limit']
