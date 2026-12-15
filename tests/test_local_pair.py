import json

import numpy as np
import pandas as pd
import pytest

from core.models.four_target_fusion import STAGE
from core.models.local_pair import bounded_score, fit_pair_model, local_pairs, pair_signal, positions
from scripts.experiments.fit_four_target_fusion import training_target
from scripts.experiments.fit_local_pair import choose, paired_excess


def test_native_ties_and_constant_signal_preserve_account_order():
    keys = pd.DataFrame({'date': ['b', 'a', 'a', 'b', 'a'], 'code': pd.Categorical(
        ['A', 'B', 'C', 'B', 'A'], categories=list('CBA'))}, index=[3, 8, 4, 9, 1])
    p = positions(keys, [1., 5., 4., 3., 5.])
    np.testing.assert_array_equal(p, [2, 2, 3, 1, 1])
    np.testing.assert_array_equal(p, positions(keys, bounded_score(keys.date, p, np.ones(5))))
    with pytest.raises(ValueError, match='unique'):
        positions(pd.concat([keys, keys]), np.zeros(10))


def test_relative_rank_bound_survives_adversarial_correction_and_ties():
    rng = np.random.default_rng(3)
    for n in (5, 11, 5100):
        keys = pd.DataFrame({'date': 'a', 'code': np.arange(n)})
        p = np.arange(1, n+1)
        for signal in (rng.normal(size=n), p, np.where(p <= 5, -1., 1.)):
            score = bounded_score(keys.date, p, signal)
            assert (np.abs(score + np.log2(p)) < .5).all()
            new = positions(keys, score)
            assert (p[new <= 5] < 10).all()
    with pytest.raises(ValueError):
        bounded_score(['a'], [1], [np.nan])


def test_pairs_preserve_full_positions_skip_missing_and_weight_days_equally():
    days = np.repeat(['a', 'b'], [8, 3]); p = np.r_[np.arange(1, 9), [1, 2, 3]]
    y = np.array([1., np.nan, 3., 4., 5., 6., 6., 8., 10., 1., np.nan])
    a, b, w = local_pairs(days, p, y)
    pairs = [(days[i], p[i], p[j]) for i, j in zip(a, b, strict=True)]
    assert set(pairs) == {('a', 3, 4), ('a', 4, 5), ('a', 5, 6), ('a', 7, 8),
                          ('a', 4, 6), ('a', 5, 7), ('b', 1, 2)}
    assert len(set(pairs)) == len(pairs) and (days[a] == days[b]).all()
    assert w[days[a] == 'a'].sum() == pytest.approx(.5)
    assert w[days[a] == 'b'].sum() == pytest.approx(.5)
    assert np.ptp(w[days[a] == 'a'] * p[a[days[a] == 'a']]) < 1e-12
    with pytest.raises(ValueError, match='no mature'):
        local_pairs(days, p, np.ones(len(y)))


def test_fit_recovers_context_and_scoring_uses_only_contemporaneous_inputs():
    rng = np.random.default_rng(17)
    def sample(start):
        dates = np.repeat(np.arange(start, start+16), 30)
        z = rng.normal(size=(len(dates), 6)); m = np.where(dates % 2, 1., -1.)
        i = rng.uniform(-1, 1, len(dates)); i[::10] = np.nan
        f = pd.DataFrame(z, columns=STAGE).assign(date=dates, code=np.tile(np.arange(30), 16),
                market=m, industry=i, rank=rng.normal(size=len(dates)))
        return f, z[:, 0]*m + .5*np.nan_to_num(i)
    fit, y = sample(0); frame, truth = sample(16)
    model = json.loads(json.dumps(fit_pair_model(fit, y), allow_nan=False))
    score = pair_signal(frame, model)
    a, b, _ = local_pairs(frame.date, positions(frame, frame['rank']), truth)
    assert np.mean((score[a] > score[b]) == (truth[a] > truth[b])) > .9
    earlier = frame.date < 24
    np.testing.assert_allclose(pair_signal(frame.loc[earlier], model), score[earlier])
    assert len(model['coef']) == len(model['terms']) == 28


def test_r10_fit_target_does_not_read_post_cutoff_quotes():
    days = pd.bdate_range('2023-06-01', periods=30).strftime('%Y-%m-%d')
    quotes = pd.DataFrame({'date': days.repeat(2), 'code': np.tile(['a', 'b'], len(days)), 'open': 1.,
        'close': 1., 'nav': np.arange(len(days)*2)+1., 'is_suspended': 0, 'is_tradable': 1})
    cutoff = '2023-06-30'; keys = quotes.loc[quotes.date.le(cutoff), ['date', 'code']]
    y = training_target(keys, quotes, cutoff)
    assert np.isfinite(y[:-22]).all() and np.isnan(y[-22:]).all()
    quotes.loc[quotes.date.gt(cutoff), 'nav'] = 10000.
    np.testing.assert_array_equal(y, training_target(keys, quotes, cutoff))


def test_choice_excludes_control_and_uses_two_accounts_not_best_seed():
    def arm(a, b):
        return {'7': {'net_return': a}, '27': {'net_return': b}}
    tune = {'rank_only': arm(0., 0.), 'local_pair': arm(-2., 2.), 'old_bounded': arm(9., 9.)}
    assert choose(tune)['selected'] == 'rank_only'
    tune['local_pair'] = arm(-1., 2.)
    assert choose(tune)['selected'] == 'local_pair'
    del tune['local_pair']['7']
    with pytest.raises(ValueError, match='both'):
        choose(tune)


def test_paired_market_split_excludes_immature_days():
    base = pd.DataFrame({'date': list('abcd'), 'pool_r10': [.2, -.1, .1, np.nan], 'top5_excess': [.01, -.02, .03, np.nan]})
    arm = base.assign(top5_excess=[.04, -.05, np.nan, np.nan])
    result = paired_excess(arm, base)
    assert result['pool_up']['days'] == result['pool_nonup']['days'] == 1
    assert result['pool_up']['mean_delta'] == pytest.approx(.03)
    assert result['pool_nonup']['mean_delta'] == pytest.approx(-.03)
