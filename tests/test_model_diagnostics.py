import numpy as np
import pandas as pd
import pytest

from config.research import DIAGNOSTIC_ARMS, DIAGNOSTIC_SEEDS, DIAGNOSTIC_YEARS
from core.eval.fold_archive import arm_names
from core.eval.model_diagnostics import analyze_daily, benjamini_hochberg, evaluate_scores


def test_score_ruler_picks_before_observing_returns_and_uses_identical_axes():
    u = pd.DataFrame({'date': ['2024-06-20'] * 6, 'code': [f'{i:06d}' for i in range(1, 7)],
                      'r1': [np.nan, .01, .01, .02, .02, 1.]})
    scores = {name: np.array([6, 5, 4, 3, 2, 1], dtype=float) for name in arm_names()}
    daily, overlap = evaluate_scores(u, scores, 2024)
    assert len(daily) == 12 and daily['top5_coverage'].eq(.8).all()
    assert daily['top5_net'].tolist() == pytest.approx([.004] * 12)
    assert overlap['top5'].eq(1).all()
    with pytest.raises(ValueError, match='候选行'):
        evaluate_scores(u, scores | {'mlp_s7': np.full(len(u), np.nan)}, 2024)


def test_bh_includes_all_primary_contrasts():
    out = benjamini_hochberg({'a': .01, 'b': .02, 'c': .8, 'none': None})
    assert out.pop('none') is None
    assert out == pytest.approx({'a': .03, 'b': .03, 'c': .8})


def _daily(years, effect):
    return pd.DataFrame([{'year': year, 'date': f'{year}-01-{day:02d}', 'model': f'{arm}_s{seed}',
                          'top5_net': value, 'top20_net': value * .7, 'top50_net': value * .5,
                          'top100_net': value * .2, 'rank_ic': value * 5, 'weighted_ic5': value * 6}
                         for year in years for day in range(2, 13) for arm in DIAGNOSTIC_ARMS
                         for seed in DIAGNOSTIC_SEEDS if (value := effect(year, day, arm, seed)) is not None])


def test_seeds_average_before_yearly_tests_and_incomplete_cannot_win():
    def effect(y, d, arm, s):
        return (.003 if arm == 'gbdt' else 0.) + .000001 * y + .0003 * d * s

    full = analyze_daily(_daily(DIAGNOSTIC_YEARS, effect), complete=True)
    assert full['decision']['verdict'] == 'GBDT_WINS_NEURAL'
    diff = full['top5_net']['gbdt_minus_mlp']
    assert diff['annual']['mean'] == pytest.approx(.003)
    assert diff['annual']['years'] == 13 and diff['without_reused']['years'] == 11
    assert diff['daily']['days'] == 143
    assert len(full['diagnostics']) == 30
    part = analyze_daily(_daily((2024,), effect), complete=False)
    assert part['decision']['verdict'] == 'INCOMPLETE'


def test_not_stable_when_sign_depends_on_reused_years():
    def effect(y, d, arm, s):
        if arm != 'gbdt':
            return 0.
        return .002 if y <= 2019 or y in (2021, 2022) else -.00001

    out = analyze_daily(_daily(DIAGNOSTIC_YEARS, effect), complete=True)
    assert out['top5_net']['gbdt_minus_joint']['annual']['positive_years'] == 10
    assert out['top5_net']['gbdt_minus_joint']['without_reused']['positive_years'] == 8
    assert out['decision']['verdict'] == 'NO_STABLE_WINNER'
