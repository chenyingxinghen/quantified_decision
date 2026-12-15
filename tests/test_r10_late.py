import numpy as np
import pandas as pd
import pytest
from scripts.experiments.train_r10_late import censor_paths
from core.labels.atr_exit import atr_labels, KEY


@pytest.mark.parametrize('gap,expected', [(14, 'time_stop'), (15, 'unknown_limit'),
                                         (18, 'unknown_limit'), (22, 'unknown_limit'), (23, 'time_stop')])
def test_limit_gap_only_affects_exposed_path(gap, expected):
    days = pd.bdate_range('2014-02-03', periods=28).strftime('%Y-%m-%d')
    bars = pd.DataFrame(dict(date=days, code='000001', open=100., close=100., high=102.,
                             low=98., preclose=100., limit_pct=.1, volume=100, tradestatus=1, outDate=''))
    bars = pd.concat([bars, bars.assign(code='000002')], ignore_index=True)
    keys = bars.loc[bars.date.eq(days[14]), KEY]
    reference = atr_labels(keys, bars, days, cutoff=days[-1])
    bars.loc[gap, 'limit_pct'] = np.nan
    result = censor_paths(keys, bars, days, cutoff=days[-1])
    assert result.reason.tolist() == [expected, 'time_stop']
    assert result.net.iloc[1] == reference.net.iloc[1]
    if expected == 'unknown_limit':
        assert pd.isna(result.net.iloc[0]) and pd.isna(result.exit_date.iloc[0])
    else:
        assert result.net.iloc[0] == reference.net.iloc[0]
