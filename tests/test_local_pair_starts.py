import numpy as np
import pandas as pd
import pytest

from scripts.eval.check_local_pair_starts import offset_accounts, summarize, top_picks


def test_offset_restarts_from_cash_and_uses_market_calendar():
    days = pd.bdate_range('2023-07-03', periods=5).strftime('%Y-%m-%d').tolist()
    rows = pd.DataFrame({'date': np.repeat(days, 2), 'code': np.tile(['A', 'B'], 5), 'open': 1.,
                         'close': 1., 'preclose': 1., 'limit_pct': .1, 'nav': 1., 'is_suspended': 0})
    rows.loc[rows.date.ge(days[2]) & rows.code.eq('A'), 'nav'] = 1.5
    picks = rows[rows.code.eq('A')][['date', 'code']]
    contract = {'slots': 1, 'hold_market_days': 2, 'buy_cost': 0., 'sell_cost': 0.}
    base, shifted = list(offset_accounts(rows, days, picks, contract))
    assert (base[0], shifted[0]) == (0, 1)
    assert base[1].equity.iat[-1] == pytest.approx(1.5)
    assert shifted[1].date.tolist() == days[1:]
    assert shifted[1].equity.eq(1.).all() and shifted[1].positions.iat[0] == 0


def test_same_start_seed_pairing_precedes_win_count():
    rows = [{'window': 'w', 'seed': seed, 'offset': off, 'arm': arm, 'net_return': ret}
            for seed in (7, 27) for off in [0, 1] for arm, ret in [
                ('rank_only', .1), ('local_pair', .3 if (seed, off) == (7, 0) else .09), ('old_bounded', .1)]]
    paired, s = summarize(pd.DataFrame(rows))
    np.testing.assert_allclose(paired.local_pair, [.095, -.01])
    assert s['w']['local_pair']['wins'] == 1 and s['w']['old_bounded']['wins'] == 0


def test_top_order_is_not_native_order_after_selecting():
    rows = pd.DataFrame({'date': 'd', 'code': pd.Categorical(list('FEDCBA'),categories=list('FEDCBA')),
                         'arm': [3, 2, 1, 1, 1, 1]})
    assert top_picks(rows, 'arm').code.tolist() == list('FEABC')
