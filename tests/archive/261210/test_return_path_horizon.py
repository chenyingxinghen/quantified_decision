"""§35 无行情配对与统计回归。"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from scripts.experiments import return_path_horizon as horizon
from scripts.experiments import return_path_horizon_report as report
from scripts.experiments.return_path_horizon_targets import paired_targets
from scripts.experiments.return_path_controls_loss import make_day_targets, _sample_pairs


def test_common_rows_preserve_path_and_float64_ranks():
    truth = np.zeros((7, 7), dtype=np.float64)
    truth[:, 0] = [1., np.nextafter(1., 2.), 2., 2., np.nan, 0., .1]
    truth[:, -1] = [.4, .3, .2, .1, .5, np.nan, np.nan]
    raw = SimpleNamespace(parts=[slice(0, 6), slice(6, 7)], dates=['2022-01-04', '2022-01-05'])
    original = make_day_targets(raw, truth, 'cpu')
    targets, audit = paired_targets(raw, truth, 'cpu')
    assert audit == {'r7_finite_rows': 5, 'matched_rows': 4, 'r7_rows_without_r1': 1, 'rank_days': 1}
    for arm in ('r1', 'r7'):
        day = targets[arm][0]
        assert day.rows.tolist() == [0, 1, 2, 3]
        for a, b in zip(targets[arm], original, strict=True):
            assert torch.equal(a.y, b.y) and torch.equal(a.mask, b.mask)
        assert targets[arm][1].rows.numel() == 0
    assert targets['r1'][0].rank2.tolist() == [2, 4, 7, 7]
    assert targets['r7'][0].rank2.tolist() == [8, 6, 4, 2]
    a, b = targets['r1'][0], targets['r7'][0]
    np.testing.assert_array_equal(_sample_pairs(len(a.rows), a.date_key, 7, 1),
                                  _sample_pairs(len(b.rows), b.date_key, 7, 1))
    assert np.isnan(truth[4, 0]) and truth[4, -1] == .5


def daily_bundle():
    metrics = ['wic5', 'net_active5', 'ic_r7', 'wic50', 'net_active50', 'net5',
               'gross5', 'active5', 'cost5', 'turnover_buy5', 'turnover_sell5', 'missing_weight5',
               'gross50', 'active50', 'cost50', 'turnover_buy50', 'turnover_sell50', 'missing_weight50']
    daily = {}
    for year in horizon.YEARS:
        daily[year] = {}
        for split in ('select', 'test'):
            for seed in horizon.SEEDS:
                for arm in horizon.ARMS:
                    daily[year][f'{arm}_s{seed}', split] = pd.DataFrame(
                        .02 if arm == 'r1' else .01, index=pd.date_range(f'{year}-10-01', periods=40), columns=metrics)
    return daily


def test_summary_uses_identical_common_dates_for_cells_fold_and_interval():
    daily = daily_bundle()
    for year in horizon.YEARS:
        for split in ('select', 'test'):
            daily[year]['r1_s7', split].iloc[0, :] = -100.
            daily[year]['r1_s27', split].iloc[0, :] = np.nan
    result = horizon.summarize(daily)
    assert result['decision']['gate_pass']
    for split in ('select', 'test'):
        for cell in result[split]['cells']:
            assert cell['wic5']['days'] == 39
            assert cell['wic5']['delta'] == pytest.approx(.01)
        item = result[split]['paired_seed_mean_within_fold']['wic5']
        assert item['mean_delta'] == pytest.approx(.01)
        assert item['ci95'] == pytest.approx([.01, .01])
        assert all(f['days'] == 39 and f['mean_delta'] == pytest.approx(.01) for f in item['folds'])


def test_summary_rejects_misaligned_axis_and_insufficient_coverage():
    daily = daily_bundle()
    daily[2021]['r1_s7', 'select'].index = pd.date_range('2021-10-02', periods=40)
    with pytest.raises(ValueError, match='日轴'):
        horizon.summarize(daily)
    daily = daily_bundle()
    daily[2021]['r1_s7', 'select'].iloc[:21, :] = np.nan
    with pytest.raises(ValueError, match='不足20'):
        horizon.summarize(daily)


def test_exclusive_json_output(tmp_path):
    path = tmp_path / 'result.json'
    horizon.dump(path, {'a': 1})
    with pytest.raises(FileExistsError):
        horizon.dump(path, {'a': 2})
    assert path.read_text().strip() == '{\n  "a": 1\n}'


def test_positive_pooled_gain_does_not_override_a_negative_candidate_level():
    daily = daily_bundle()
    daily[2022]['r1_s27', 'test']['net_active5'] = -.001
    daily[2022]['r7_s27', 'test']['net_active5'] = .001
    summary = horizon.summarize(daily)
    checks = report.gate_checks(summary['test'])
    assert [name for name, passed in checks.items() if not passed] == ['r1_net_active5_positive_in_all_cells']
    assert summary['decision']['status'] == 'do_not_advance'


@pytest.mark.parametrize('change', ['none', 'duplicate', 'code', 'seed', 'date', 'path'])
def test_read_only_report_checks_archived_score_contract(tmp_path, change):
    dates = pd.Index(['2021-10-27', '2021-10-28'])
    frame = pd.DataFrame({'date': [dates[0], dates[0], dates[1]], 'code': ['000001', '000002', '000001'],
                          'seed': 7, **{p: .01 for p in report.PREDICTIONS}})
    invalid = {'duplicate': (1, 'code', '000001'), 'code': (1, 'code', '2'), 'seed': (0, 'seed', 27),
               'date': (2, 'date', '2021-10-29'), 'path': (2, 'pred_r7', np.nan)}
    if change in invalid:
        i, column, value = invalid[change]
        frame.loc[i, column] = value
    path = tmp_path / 'scores.parquet'
    frame.to_parquet(path, index=False)
    if change == 'none':
        assert report.score_keys(path, 7, dates).tolist() == list(zip(frame['date'], frame['code']))
    else:
        with pytest.raises(ValueError, match='分数键'):
            report.score_keys(path, 7, dates)


def test_read_only_report_rejects_digest_or_file_substitution(tmp_path):
    path = tmp_path / 'r1_s7.pt'
    path.write_bytes(b'frozen')
    valid = {'file': path.name, 'sha256': horizon.sha256(path)}
    assert report.checked_file(tmp_path, path.name, valid) == path
    for item in ({**valid, 'sha256': '0' * 64}, {**valid, 'file': '../elsewhere.pt'}):
        with pytest.raises(ValueError, match='SHA-256'):
            report.checked_file(tmp_path, path.name, item)
