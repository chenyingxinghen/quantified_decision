"""§33 控制协议的无本地面板测试。"""
import numpy as np
import pandas as pd
import pytest

from scripts.experiments.return_path_full_train import PASSES, RECIPES, dump, learning_rate, marks, select
from scripts.experiments.return_path_full_train_data import bounded_axis
from scripts.experiments.return_path_full_train_report import same_keys


def test_schedule_is_fixed_four_pass_horizon():
    assert marks(138) == {35: .25, 69: .5, 138: 1, 276: 2, 552: 4}
    assert learning_rate('cosine', 0, 138) == pytest.approx(.001)
    assert learning_rate('cosine', 551, 138) == pytest.approx(.0001)
    assert learning_rate('cosine', 137, 138) > .0001
    assert learning_rate('constant', 551, 138) == .001
    with pytest.raises(ValueError):
        learning_rate('cosine', 552, 138)


def test_selection_uses_complete_internal_grid_and_prefers_early_constant():
    rows = [{'recipe': r, 'passes': p, 'weighted_ic': .02, 'net_active': -999}
            for r in RECIPES for p in PASSES for _ in range(4)]
    chosen = select(rows)
    assert chosen['recipe'] == 'constant'
    assert chosen['passes'] == .25
    rows[-1]['weighted_ic'] = .024
    assert select(rows)['recipe'] == 'cosine'
    assert select(rows)['passes'] == 4
    with pytest.raises(ValueError):
        select(rows[:-1])


def test_bounded_axis_drops_future_before_building():
    axis = pd.Index(pd.bdate_range('2021-01-01', '2023-01-03').strftime('%Y-%m-%d'))
    fit = bounded_axis(axis, '2021-08-16')
    assert fit[-1] == '2021-08-16'
    assert np.array_equal(fit, bounded_axis(axis[:-20], '2021-08-16'))
    with pytest.raises(ValueError):
        bounded_axis(axis, '2023-01-01')


def test_no_silent_candidate_intersection():
    keys = pd.DataFrame({'date': ['2023-07-03'], 'code': ['000001']})
    same_keys(keys.assign(score=1.), keys)
    with pytest.raises(ValueError):
        same_keys(keys.assign(code='000002', score=1.), keys)


def test_exclusive_output(tmp_path):
    path = tmp_path/'result.json'
    dump(path, {'a': np.int64(1), 'date': np.str_('2022-12-30')})
    with pytest.raises(FileExistsError):
        dump(path, {'a': 2})


def test_archive_metadata_is_safe_for_weights_only(tmp_path, monkeypatch):
    import time
    from types import SimpleNamespace
    import torch
    from core.models.norm import NormStats
    from scripts.experiments.return_path_joint_model import new_model
    from scripts.experiments.return_path_joint_archive import load_best
    from scripts.experiments.return_path_joint_data import STAGE, INDUSTRY, MARKET
    from scripts.experiments.return_path_full_train import archive
    import scripts.experiments.return_path_full_train as runner
    monkeypatch.setattr(runner, 'sources', lambda: {})
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    cols = ['a', 'b']
    # 模型固定49维，这里只做归档接口的metadata/回读，输入同真实形状。
    cols = [f'x{i}' for i in range(49)]
    norms = {k: NormStats.fit(np.ones((3, n))) for k, n in
             [('rank',49), ('stage',len(STAGE)-1), ('industry',len(INDUSTRY)-1), ('market',len(MARKET))]}
    model = new_model('rank', 7)
    bank = SimpleNamespace(steps=[0], inputs=lambda i, arch: (torch.zeros(3,49),))
    path = tmp_path/'model.pt'
    item = archive(path, model, bank, norms, cols, 'rank', 7, 1, 'constant',
                   {'end': np.str_('2022-12-30'), 'days': np.int64(10)}, time.perf_counter()+30)
    restored, _ = load_best(path, rank_columns=cols, expected_sha256=item['sha256'], architecture='rank')
    assert all(torch.equal(a,b) for a,b in zip(model.parameters(), restored.parameters()))


def test_cpu_day_target_adapter_matches_existing_step():
    from types import SimpleNamespace
    import torch
    from scripts.experiments.return_path_full_train_data import DayTargets
    from scripts.experiments.return_path_controls_loss import make_day_targets, step
    from scripts.experiments.return_path_joint_model import new_model
    raw = SimpleNamespace(dates=['2022-07-01'], parts=[slice(0, 12)])
    truth = np.arange(84, dtype=np.float64).reshape(12, 7)/1000
    truth[0, 2] = np.nan
    targets = make_day_targets(raw, truth, 'cpu')
    x = torch.arange(12*49, dtype=torch.float32).reshape(12, 49)/100
    bank = SimpleNamespace(day_targets=targets, inputs=lambda i, arch: (x,))
    a, b = new_model('rank', 7), new_model('rank', 7)
    opta, optb = torch.optim.AdamW(a.parameters()), torch.optim.AdamW(b.parameters())
    expected = step(a, opta, bank, targets, 0, arch='rank', loss='binned_gain', pair_seed=7, epoch=1)
    actual = step(b, optb, bank, DayTargets(bank, 'cpu'), 0, arch='rank', loss='binned_gain', pair_seed=7, epoch=1)
    assert torch.equal(expected, actual)
    assert all(torch.equal(u,v) for u,v in zip(a.parameters(), b.parameters()))
