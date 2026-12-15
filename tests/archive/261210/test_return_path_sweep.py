"""§39 无行情合成检验：共同样本、先选后查、共同日期和多重比较。"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts.experiments import return_path_sweep as runner
from scripts.experiments import return_path_sweep_data as data
from scripts.experiments import return_path_sweep_stats as stats
from scripts.experiments import return_path_sweep_report as report


def sample(days, size):
    dates = pd.Index(pd.bdate_range('2021-01-04', periods=days).strftime('%Y-%m-%d'), name='date')
    keys = pd.DataFrame({'date': np.repeat(dates, size),
                         'code': [f'{i:06d}' for _ in dates for i in range(size)]})
    return SimpleNamespace(keys=keys, dates=dates, parts=[slice(d*size, (d+1)*size) for d in range(days)])


def test_all_seven_required_only_for_ranking():
    raw = sample(2, 6)
    truth = np.repeat(np.arange(12.)[:, None], 7, axis=1)
    truth[:6, 2] = [3, 7, 4, 1, 1, 2]
    truth[2, 3] = np.nan  # Even R4, not a training arm, determines the common rows.
    truth[6:, 6] = np.nan
    common, arms, counts = data.common_targets(raw, truth, 'cpu')
    assert counts == [5, 0] and common.sum() == 5
    for days in arms.values():
        assert days[0].rows.tolist() == [0, 1, 3, 4, 5]
        assert days[1].rows.numel() == 0
        assert days[1].mask[:, :6].all() and not days[1].mask[:, 6].any()
        assert days[0].mask[2].sum().item() == 6
    assert arms[3][0].rank2.tolist() == [8, 10, 3, 3, 6]
    assert arms[7][0].rank2.tolist() == [2, 4, 6, 8, 10]
    assert arms[3][0].bins.tolist() == [15, 19, 5, 5, 11]


def test_normalization_changes_only_rank_pool(monkeypatch):
    raw = sample(2, 6)
    truth = np.ones((12, 7))
    truth[1, 1] = np.nan
    truth[6:, -1] = np.nan
    common = np.isfinite(truth).all(axis=1)
    monkeypatch.setattr(data, 'fit_norms', lambda raw, targets: targets.mask)
    mask, steps = data.normalization(raw, truth, common)
    np.testing.assert_array_equal(mask[:, -1], common)
    np.testing.assert_array_equal(mask[:, :-1], np.isfinite(truth[:, :-1]))
    assert steps == [0, 1] and np.isfinite(truth[1, -1])


def test_fixed_horizon_and_ladder_are_distinct_no_replacement():
    raw = sample(8, 30)
    scores = np.tile(np.arange(30, 0, -1), 8).astype(float)
    truth = np.tile(np.arange(30) * .001, 8)[:, None] * np.arange(1, 8)
    truth[0, 4] = np.nan
    out = data.series(raw, truth, scores, scores)
    assert out.index.equals(raw.dates) and np.isnan(out.iloc[0]['excess5'])
    assert out.iloc[1]['excess5'] == pytest.approx(5 * (.002 - .0145))
    assert out.iloc[0]['net_active'] == pytest.approx(.002 - .0145 - .0008)
    assert out.iloc[1]['net_active'] == pytest.approx(.002 - .0145)
    np.testing.assert_allclose(out['net_active'], out['active'] - out['cost'])
    np.testing.assert_allclose(out['cost'], .0008*out['turnover_buy'] + .0013*out['turnover_sell'])
    np.testing.assert_allclose(out['top5_overlap'], 1.)
    np.testing.assert_allclose(out['score_rho'], 1.)
    scores[-1] = np.nan
    with pytest.raises(ValueError, match='完整候选'):
        data.series(raw, truth, scores, scores)


def fake_daily():
    rng = np.random.default_rng(8)
    cols = (*stats.OUTCOMES, *stats.DIAGNOSTICS)
    return {y: {(s, h): pd.DataFrame(.3 + (7-h)*.03 + rng.normal(0, .01, (45, len(cols))),
                                      index=pd.bdate_range(f'{y}-01-04', periods=45), columns=cols)
                for s in data.SEEDS for h in data.HORIZONS} for y in data.YEARS}


def test_family_shares_dates_across_all_arms_but_not_across_metrics():
    daily = fake_daily()
    daily[2021][7, 3].iloc[1, daily[2021][7, 3].columns.get_loc('excess5')] = np.nan
    summary = stats.summarize(daily)
    row = summary['metrics']['excess5']
    assert row['folds']['2021']['days'] == 44 and row['folds']['2022']['days'] == 45
    assert summary['metrics']['wic5']['folds']['2021']['days'] == 45
    assert row['cells']['2021/s27'][0] == pytest.approx(daily[2021][27, 1]['excess5'].iloc[np.r_[0, 2:45]].mean())
    assert stats.decision(summary)['retest_horizon'] == 5  # prespecified tie-break, not max delta
    for metric in stats.PRIMARY:
        t = summary['metrics'][metric]
        assert np.asarray(t['simultaneous_ci95']).shape == (3, 2)
        np.testing.assert_allclose(np.mean(t['simultaneous_ci95'], axis=1), t['delta'])
    for h in range(3):
        row['simultaneous_ci95'][h][0] = -.001
    assert stats.decision(summary)['status'] == 'do_not_advance'


def test_declines_bad_axes_insufficient_days_and_degenerate_family():
    daily = fake_daily()
    daily[2021][7, 3] = daily[2021][7, 3].iloc[:-1]
    with pytest.raises(ValueError, match='日轴'):
        stats.summarize(daily)
    daily = fake_daily()
    daily[2022][27, 1].iloc[19:, :] = np.nan
    with pytest.raises(ValueError, match='不足20'):
        stats.summarize(daily)
    with pytest.raises(ValueError, match='退化'):
        stats.simultaneous(np.ones(6), np.ones((20, 6)))


def test_no_eval_access_without_sealed_weights(tmp_path):
    with pytest.raises(FileNotFoundError, match='locked.json'):
        runner.score(tmp_path, None, None, None, None, None)


def test_report_seed_comparison_is_day_local_and_code_stable():
    raw = sample(2, 10)
    a = np.tile(np.arange(10.), 2)
    b = np.r_[a[:10], -a[10:]]
    summary = report.seed_stability(raw, a, b)
    assert summary['days'] == summary['rank_days'] == 2
    assert summary['mean_top5_overlap'] == .5
    assert summary['mean_score_rho'] == pytest.approx(0.)


def test_report_rejects_future_price_at_segment_end():
    raw = sample(12, 30)
    table = raw.keys.copy()
    for k in range(1, 8):
        table[f'r{k}'] = np.where(table['date'] <= raw.dates[-k-2], .01, np.nan)
    span = {'days': 12, 'start': raw.dates[0], 'end': raw.dates[-1]}
    window, _ = report.aligned_window(table, span)
    assert window.keys.equals(raw.keys)
    table.loc[table.index[-1], 'r3'] = .02
    with pytest.raises(ValueError, match='成熟日'):
        report.aligned_window(table, span)


def test_exclusive_score_publication(tmp_path):
    p = tmp_path / 'scores.parquet'
    df = pd.DataFrame({'score': [1.]})
    runner.write_parquet(p, df)
    with pytest.raises(FileExistsError):
        runner.write_parquet(p, df * 2)
    pd.testing.assert_frame_equal(pd.read_parquet(p), df)
