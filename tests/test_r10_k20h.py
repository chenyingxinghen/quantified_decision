import numpy as np
import pandas as pd
import pytest
import torch
from scripts.eval import audit_r10_k20h as audit
from scripts.eval.audit_r10_exit_gap import sensitivity
from scripts.experiments import train_r10_k20h as combo


def test_loss_mix_and_gradient():
    x = torch.arange(100, dtype=torch.float32, requires_grad=True)
    pairs = (np.array([0]), np.array([1]), np.array([1.]), np.array([1.]))
    targets = [(np.arange(100), np.arange(50), np.arange(100) > 94)]
    mix = combo.mix_loss(x, slice(0, 100), pairs, targets, 1)
    expected = .95 * torch.nn.functional.softplus(x[1]-x[0])
    expected += .05 * torch.nn.functional.softplus(x[95:, None]-x[:50]).mean()
    torch.testing.assert_close(mix, expected)
    mix.backward()
    assert x.grad[0] < 0 and x.grad[99] > 0 and x.grad[80] == 0


def test_pairwise_common_days_and_bootstrap():
    rows = []
    for year in (2014, 2018):
        for seed in (7, 27):
            for day in range(40):
                for arm in [*audit.CONTROLS, combo.ARM]:
                    x = float(arm == combo.ARM)
                    row = dict.fromkeys(audit.METRICS, x)
                    if arm == 'D' and day == 0:
                        row['excess'] = np.nan
                    rows.append(dict(year=year, seed=seed, arm=arm, date=day, market10=-.01, top5='ok', **row))
    w = audit.paired(pd.DataFrame(rows))
    assert w['K20'].excess.count() == 160 and w['D'].excess.count() == 156
    result = audit.bootstrap(w, 50)
    assert result.loc[('K20','excess'), 'lower'] == pytest.approx(100)
    assert result.loc[('D','r10_ic'), 'upper'] == pytest.approx(1)
    table = w['K20'].groupby(level=[0,1]).mean()
    assert not audit.passes(table)
    table['loss10'] = -1
    assert audit.passes(table)
    table.iloc[:2, table.columns.get_loc('excess')] = 0
    assert not audit.passes(table)


def test_full_mark_changes_only_delisted_positions():
    s = pd.DataFrame(dict(year=2022, seed=7, arm='D', atr_ok=True, code=['a','b'],
                          reason=['delist','stop_loss'], net=[-.55,-.2], r_10=[np.nan,.1]))
    detail, counts = sensitivity(s)
    assert detail.net_full_mark.iloc[0] == pytest.approx((-.1-.2)/2)
    assert counts['count'].iloc[0] == 1
    assert s.net.iloc[0] == -.55
