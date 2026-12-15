from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.eval.evaluate_joint_loss import daily_metrics, block_ci, bh


def test_missing_future_label_does_not_promote_lower_ranked_stock():
    u = pd.DataFrame({'date': ['2024-01-02']*60, 'code': [f'{i:06d}' for i in range(60)]})
    s = -np.arange(60, dtype=float)
    y = np.arange(60, dtype=float)/100
    y[0] = np.nan
    d = daily_metrics(u, s, y, {'2024-01-02': 'up'}).iloc[0]
    assert d.coverage5 == pytest.approx(.8)
    assert d.top5 == pytest.approx(np.mean(y[1:5])-np.nanmean(y))
    assert d.legacy_top5 == pytest.approx(np.mean(y[1:6])-np.nanmean(y))


def test_block_ci_and_bh_are_deterministic_and_bounded():
    groups = [np.full(40, .1), np.full(80, .3)]
    a = block_ci(groups, 20, repeats=50)
    assert a['low'] == pytest.approx(.2) and a['high'] == pytest.approx(.2)
    assert a == block_ci(groups, 20, repeats=50)
    assert np.allclose(bh([.04, .001, .03, .9]), [.0533333333, .004, .0533333333, .9])
