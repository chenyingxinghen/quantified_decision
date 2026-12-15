import numpy as np
import pandas as pd

from core.eval.temporal_joint_fit import path_targets


def test_path_target_calendar_maturity_and_pool_alignment():
    cal = pd.Index(pd.bdate_range('2020-12-01', periods=16).strftime('%Y-%m-%d'))
    rows = []
    for j, date in enumerate(cal):
        for i in range(51):
            rows.append({'date': date, 'code': f'{i:06}', 'open': 10+j,
                         'close': 10+j, 'nav': (10+j)/10, 'is_suspended': 0,
                         'is_tradable': 1})
    bars = pd.DataFrame(rows)
    keys = bars.loc[bars.date.isin([cal[0], cal[5]]), ['date', 'code']].reset_index(drop=True)
    path, market, audit = path_targets(keys, bars, cal, cal[10])
    assert path.shape == (102, 10) and market.shape == (2, 10)
    assert np.isfinite(path[:51, :9]).all() and np.isnan(path[:51, 9]).all()
    assert np.isfinite(path[51:, :4]).all() and np.isnan(path[51:, 4:]).all()
    np.testing.assert_allclose(path[0, 0], ((12/11)-1)/.05, rtol=1e-6)
    np.testing.assert_allclose(path[0, :9], market[0, :9])
    assert audit['finite_by_horizon'][-1] == 0
    # T+1缺价整条缺失，不能改用下一有效报价。
    bars.loc[bars.code.eq('000000') & bars.date.eq(cal[1]), 'is_suspended'] = 1
    p, _, _ = path_targets(keys, bars, cal, cal[10])
    assert np.isnan(p[0]).all()
