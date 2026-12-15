import numpy as np
import pandas as pd
import pytest
import torch

from core.models.four_target_fusion import STAGE, FourTargetFusion, fit_scale, fusion_inputs
from scripts.experiments.fit_four_target_fusion import choose_strength, training_target


def test_native_scores_align_with_date_and_missing_branches_stay_neutral():
    frame = pd.DataFrame({'rank': [3., 1., 2., 2.], 'date': ['a', 'a', 'b', 'b'],
                          'industry': [1., -1., np.nan, .5], 'market': [1., 1., 2., 2.],
                          **{k: [1., 3., np.nan, 2.] for k in STAGE}})
    scale = fit_scale(frame.iloc[:2])
    x = fusion_inputs(frame, scale)
    assert x[:, 0].tolist() == [.5, -.5, 0., 0.]
    assert not x[2, 1:8].any() and not x[2, 9:].any()
    torch.manual_seed(7)
    net = FourTargetFusion()
    inp = torch.tensor(x)
    changed = inp.clone()
    changed[:, 8] += 2.
    torch.testing.assert_close(net(inp, 0), net(changed, 0))
    assert not torch.allclose(net.interaction(inp), net.interaction(changed))
    torch.testing.assert_close(net(inp, .5), (net(inp, 0) + net(inp)) / 2)


def test_fusion_fit_uses_only_mature_open_returns_within_cutoff():
    days = pd.bdate_range('2023-06-01', periods=20).strftime('%Y-%m-%d')
    bars = pd.DataFrame([(date, code, 100., 100., 100.+i*k, 0, 1)
                         for i, date in enumerate(days) for code, k in [('000001', 1), ('000002', 2)]],
                        columns=['date','code','open','close','nav','is_suspended','is_tradable'])
    keys = bars.loc[bars.date.le(days[13]), ['date', 'code']]
    target = training_target(keys, bars, days[13]).reshape(-1, 2)
    assert np.isfinite(target[:3]).all() and np.isnan(target[3:]).all()
    np.testing.assert_allclose(target[:3].sum(axis=1), 0, atol=1e-6)
    changed = bars.copy()
    changed.loc[changed.date.gt(days[13]), 'nav'] *= 999
    np.testing.assert_array_equal(target.ravel(), training_target(keys, changed, days[13]))
    with pytest.raises(ValueError, match='beyond'):
        training_target(bars[['date', 'code']], bars, days[13])


def test_strength_is_chosen_on_both_seed_accounts_and_ties_shrink():
    metrics = {arm: {str(s): {'net_return': v} for s, v in zip((7, 27), values)}
               for arm, values in [('additive', [0, 0]), ('half', [.4, .1]), ('full', [.8, -.3])]}
    assert choose_strength(metrics) == .5


def test_anchor_preserves_native_order_and_ranks_each_date_independently():
    from scripts.experiments.tune_four_target_anchor import score_ranks

    frame = pd.DataFrame({'date': ['a','a','a','b','b'], 'rank_only': [1.,4.,2.,2.,2.],
                          'additive': [4.,2.,2.,-1.,-2.], 'interaction_component': [0.,0.,1.,0.,0.]})
    ranks = score_ranks(frame, .125)
    np.testing.assert_allclose(ranks.native, [1/3,1.,2/3,.75,.75])
    np.testing.assert_allclose(ranks.fusion, [1.,1/3,2/3,1.,.5])
    frame.loc[3:, ['rank_only', 'interaction_component']] = 100.
    np.testing.assert_array_equal(ranks.iloc[:3], score_ranks(frame, .125).iloc[:3])
