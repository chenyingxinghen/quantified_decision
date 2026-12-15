from collections import Counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts.experiments import return_path_coverage_data as cd
from scripts.experiments import return_path_coverage_report as report
from scripts.experiments.return_path_labels import build_return_paths, return_columns


@pytest.mark.parametrize('seed', [7, 27])
def test_equal_steps_same_slot_order_and_balanced_distinct_days(seed):
    epochs = list(cd.schedule(seed))
    assert epochs == list(cd.schedule(seed)) and len(epochs) == 8
    rng = np.random.default_rng(seed)
    for e in epochs:
        assert [j for b, j in e] == rng.permutation(list(range(138))).tolist()
        assert Counter(b for b, j in e if j < 132) == dict.fromkeys(range(4), 33)
        assert [(b, j) for b, j in sorted(e) if j >= 132] == [(3, j) for j in range(132, 138)]
    counts = Counter(pair for e in epochs for pair in e)
    assert len(counts) == 534 and sum(counts.values()) == 1104
    assert all(counts[b, j] == 2 for b in range(4) for j in range(132))
    assert all(counts[3, j] == 8 for j in range(132, 138))


@pytest.mark.parametrize('year', [2021, 2022])
def test_spans_are_contiguous_and_all_quotes_mature_within_fit(year):
    axis = pd.bdate_range('2018-01-01', '2022-12-31').strftime('%Y-%m-%d')
    blocks = list(cd.spans(axis, year)); assert len(blocks) == 4
    fit = cd.fold_ranges(axis, year)['fit']
    assert blocks[-1] == (fit, fit.end)
    for i,(span,cap) in enumerate(blocks):
        assert axis.get_loc(span.start)-axis.get_loc(span.warm) == 59
        assert cap <= fit.end
        if i < 3:
            assert span.days == 132 and axis.get_loc(span.end)+8 == axis.get_loc(cap)
            assert axis.get_loc(span.end)+1 == axis.get_loc(blocks[i+1][0].start)
    with pytest.raises(ValueError):
        list(cd.spans(axis, 2025))


def tail_fixture():
    days = pd.bdate_range('2021-12-15', periods=20).strftime('%Y-%m-%d')
    keys = pd.MultiIndex.from_product((days, ['000001','000002']), names=['date','code']).to_frame(index=False)
    price = np.repeat(np.arange(20.) + 10, 2)
    bars = keys.assign(open=price, close=price, nav=price, is_tradable=1, is_suspended=0)
    bars.loc[(bars.date == days[16]) & (bars.code == '000002'), 'is_suspended'] = 1
    start, end = days[0], days[11]
    raw = SimpleNamespace(keys=keys.iloc[:24].copy(), dates=days[:12], parts=[slice(2*i,2*i+2) for i in range(12)])
    old = build_return_paths(bars,raw.dates,start=start,end=end,label_end=end)[return_columns()].to_numpy(copy=True)
    return days, bars, raw, old


def test_tail_repair_matches_unsplit_calendar_including_missing_cross_year_quote():
    days, bars, raw, old = tail_fixture()
    assert np.isnan(old[-2:, -1]).all()
    cd.extend_tail(raw,old,bars[bars.date >= days[4]],days[4:])
    ref = build_return_paths(bars,days,start=days[0],end=days[11],label_end=days[-1])[return_columns()].to_numpy()
    np.testing.assert_array_equal(old, ref)
    assert old[-2, -1] == pytest.approx(29/22-1)
    assert np.isnan(old[-1, 3]) and np.isfinite(old[-1, -1])


def test_cross_block_repair_rejects_extended_or_shifted_axis_and_prior_label_drift():
    days, bars, raw, truth = tail_fixture()
    with pytest.raises(ValueError, match='报价轴'):
        cd.extend_tail(raw,truth,bars,days[4:])
    truth[8,0] += 0.01
    with pytest.raises(ValueError, match='已成熟'):
        cd.extend_tail(raw,truth,bars[bars.date >= days[4]],days[4:])


def test_decision_is_fixed_joint_only_and_requires_both_seeds():
    def fold(net, wic, per_seed):
        return {'equal_seed': {'joint': {'fixed': {'net_active5': {'mean':net},'wic5':{'mean':wic}}}},
                'cells': {f'base{s}': {'fixed': {'wide_minus_short': {'net_active5':{'mean':v}}}}
                          for s,v in zip((7,27),per_seed,strict=True)}}
    a=fold(0.03,0.001,(0.02,0.04)); b=fold(0.02,0.,(0.01,0.03))
    assert report.decision({'2021':a,'2022':b})['retest_only']
    assert not report.decision({'2021':a,'2022':fold(0.02,-0.0001,(0.01,0.03))})['retest_only']
    assert not report.decision({'2021':a,'2022':fold(0.02,0.,(-0.03,0.07))})['retest_only']
