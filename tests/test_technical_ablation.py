import numpy as np
import pandas as pd
import pytest
import torch

from core.data.technical_expression import CHANNELS, GAP, LOOKBACK, STATES, TECHNICAL
from core.models.technical_ablation import PathEncoder, new_ablation_model, parameter_counts
from scripts.eval.diagnose_technical_transfer import market_states
from scripts.eval.evaluate_technical_ablation import paired_results
from scripts.experiments.train_technical_ablation import AnnualData, Split


@pytest.mark.parametrize('arm,path_active,technical_active', [
    ('D0', True, False), ('D1', True, True), ('D2', False, True),
])
def test_ablation_only_activates_declared_branches(arm, path_active, technical_active):
    model = new_ablation_model(arm, 7)
    bars = torch.randn(5, LOOKBACK, len(CHANNELS))
    technical = torch.randn(5, len(TECHNICAL))
    state = torch.randn(5, len(STATES))
    score = model(technical, state, bars, torch.arange(5), torch.zeros(5, dtype=torch.long))
    assert score.shape == (5,)
    score.sum().backward()
    assert all((p.grad is not None) == path_active for p in model.path.parameters())
    assert all((p.grad is not None) == technical_active for p in model.technical.parameters())
    assert all(p.grad is not None for p in model.state.parameters())
    assert all(p.grad is not None for p in model.fusion.parameters())


def test_three_arms_have_identical_initialization_and_report_capacity():
    models = [new_ablation_model(arm, 27) for arm in ('D0', 'D1', 'D2')]
    states = [model.state_dict() for model in models]
    for name in states[0]:
        assert torch.equal(states[0][name], states[1][name])
        assert torch.equal(states[0][name], states[2][name])
    counts = [parameter_counts(model) for model in models]
    assert len({x['total'] for x in counts}) == 1
    assert counts[0]['active_modules'] < counts[1]['active_modules']
    assert counts[2]['active_modules'] < counts[1]['active_modules']


def test_patch_reuse_matches_independent_causal_windows_and_gradients():
    encoder = PathEncoder()
    bank = torch.randn(2, LOOKBACK+7, len(CHANNELS))
    stock = torch.tensor([0, 1, 0, 0, 1])
    offset = torch.tensor([0, 0, 2, 7, 6])
    individual = torch.stack([bank[s, i:i+LOOKBACK] for s, i in zip(stock, offset, strict=True)])
    individual[:, 0, GAP] = 0
    expected = encoder(individual, torch.arange(len(stock)), torch.zeros_like(stock))
    actual = encoder(bank, stock, offset)
    torch.testing.assert_close(actual, expected, atol=3e-7, rtol=1e-5)
    params = list(encoder.parameters())
    for a, b in zip(torch.autograd.grad(actual.sum(), params),
                    torch.autograd.grad(expected.sum(), params), strict=True):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-4)


def test_sparse_quote_block_does_not_read_past_its_last_candidate():
    bank = torch.arange((2 * LOOKBACK + 8) * len(CHANNELS), dtype=torch.float32).reshape(-1, len(CHANNELS))
    n = 3
    data = AnnualData(pd.DataFrame({'code': ['a', 'b', 'a']}), np.zeros((n, len(TECHNICAL)+len(STATES))),
                      np.zeros(n), np.ones(n, bool), np.array([0, 0, 2]), np.array([309, 626, 310], np.int32),
                      np.array([0, 1, 0]), bank)
    blocks = list(data.blocks(np.arange(n), 0))
    assert len(blocks) == 1
    x = Split(bank, data.values, data.r10, blocks)
    _, _, bars, stock, offset = x.inputs(blocks[0], 'D0')
    assert stock.tolist() == [0, 1, 0]
    assert offset.tolist() == [0, 0, 1]
    assert torch.equal(bars[0, -1], bank[310])
    assert torch.equal(bars[1, -1], bank[626])


def test_formal_pairing_averages_seeds_before_counting_years_and_correcting():
    rows = []
    for year in range(2012, 2025):
        for i, day in enumerate(pd.bdate_range(f'{year}-01-01', periods=50).strftime('%Y-%m-%d')):
            for seed in (7, 27):
                base = .01 + .0001*i
                shift = .004 if seed == 7 else .002
                edge = shift + .0001*(year-2012)
                for arm, r in (('D0', base), ('D1', base+edge), ('D2', base+edge + (-1)**year*.001)):
                    rows.append((year, day, f'{arm}_s{seed}', 10, r))
    daily = pd.DataFrame(rows, columns=['year', 'date', 'model', 'horizon', 'top5_excess'])
    daily.loc[(daily.model == 'D1_s7') & (daily.date == daily.date.iat[0]), 'top5_excess'] = np.nan
    account = daily.assign(net_return=.1*daily.top5_excess)
    primary, secondary = paired_results(daily, account, lengths=[30, 20, 40], reps=50).values()
    assert primary['passes_positive_gate']
    assert primary['annual']['mean'] == pytest.approx(.0036)
    assert primary['excluding_reused_years']['positive_years'] == 11
    assert primary['paired_days_by_year'][2012] == 49
    assert not secondary['passes_positive_gate'] and not secondary['passes_negative_gate']


def test_market_states_use_only_available_history_at_signal_close():
    days = pd.bdate_range('2020-01-01', periods=300).strftime('%Y-%m-%d')
    m = pd.DataFrame({'date': days, 'mkt_ret_ew': np.cos(np.arange(len(days))) * .01})
    industry = pd.DataFrame({'date': np.repeat(days, 2), 'industry_return': np.sin(np.arange(600)) * .01})
    state = market_states(m, industry)
    assert state.iloc[:126].industry_dispersion.isna().all()
    assert state.iloc[126:].industry_dispersion.notna().all()
    cut = days[200]
    prefix = market_states(m[m.date <= cut], industry[industry.date <= cut])
    pd.testing.assert_frame_equal(state.loc[:cut], prefix)
