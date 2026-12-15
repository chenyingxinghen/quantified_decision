import numpy as np
import pandas as pd
import pytest

from core.labels.atr_exit import atr_labels


DAYS = pd.bdate_range('2014-02-03', periods=28).strftime('%Y-%m-%d')


def quotes(atr=4.):
    return pd.DataFrame(dict(date=DAYS, code='000001', open=100., close=100., high=100.+atr/2,
                             low=100.-atr/2, preclose=100., limit_pct=.1, volume=100,
                             tradestatus=1, outDate=''))


def label(b, end=27):
    return atr_labels(b.loc[[14]], b, DAYS, cutoff=DAYS[end]).iloc[0]


def test_tail_only_t1_gapped_entry_and_fees():
    b = quotes()
    b.loc[15, ['open', 'high', 'close']] = [107., 110., 100.]
    b.loc[16, ['high', 'low', 'close']] = [110., 96., 104.]
    b.loc[17, ['preclose', 'close', 'low']] = [104., 101., 99.]
    v = label(b)
    assert v.reason == 'stop_loss' and v.hold == 2
    assert v.gross == pytest.approx(101/107-1)
    assert v.net == pytest.approx(101*.995/(107*1.005)-1)
    assert v.atr_over_entry == pytest.approx(4/107)


@pytest.mark.parametrize('atr,px,reason,hold', [(5, 115, 'take_profit', 7),
                                               (6, 115, 'time_stop', 7),
                                               (6, 116, 'time_stop', 8),
                                               (4, 96, 'stop_loss', 7)])
def test_priority_and_extension(atr, px, reason, hold):
    b = quotes(atr)
    b.loc[21, ['high', 'close']] = [108., 107.]
    b.loc[22, ['preclose', 'high', 'close', 'low']] = [107., max(107, px), px, min(107, px)]
    b.loc[23, ['preclose', 'high', 'close', 'low']] = [px, max(115, px), 112., 110.]
    v = label(b)
    assert (v.reason, v.hold, v.extended) == (reason, hold, hold > 7)


def test_blocked_stop_rechecks_and_missing_calendar_day():
    b = quotes()
    b.loc[16, ['open', 'high', 'low', 'close']] = 90.
    b.loc[17, ['open', 'preclose', 'high', 'low', 'close']] = [94., 90., 98., 93., 97.]
    b.loc[18, 'preclose'] = 97.
    v = label(b.drop(19))
    assert (v.reason, v.blocked_days, v.hold) == ('time_stop', 1, 7)
    assert v.exit_date == DAYS[22]


def test_no_fill_and_cutoff():
    b = quotes()
    assert label(b, 14).reason == 'pending_entry'
    assert label(b.drop(15)).reason == 'missing_open'
    assert label(b, 21).reason == 'censored'
    assert np.isnan(label(b, 21).net)
    b.loc[15, 'open'] = 110.
    assert label(b).reason == 'limit_up' and not label(b).filled
    b.loc[15, 'volume'] = 0
    assert label(b).reason == 'suspended'


def test_split_keeps_same_price_units_and_delist_is_date_gated():
    b = quotes()
    b.loc[16:, ['open', 'close', 'preclose', 'high', 'low']] /= 2
    assert label(b).gross == pytest.approx(0)
    b['outDate'] = DAYS[19]
    b = b.loc[:17]
    assert label(b, 18).reason == 'censored'
    assert label(b, 19).reason == 'delist' and label(b, 19).gross == pytest.approx(-.5)


def test_strict_comparison_excludes_ties_across_blocks():
    from scripts.eval.audit_atr_pairs import conflicts
    v = pd.DataFrame(dict(energy=[1, 2, 2, 0], r_10=[5, 4, 3, 2], gross=[1, 2, 3, 3]))
    for block in (1, 2, 3, 256):
        result = conflicts(v, block)
        assert (result['energy_pairs'], result['energy_reversed']) == (4, 2)
        assert (result['r10_pairs'], result['r10_reversed']) == (5, 5)
