"""§35 runner regressions with no data, CUDA, or training."""
import json
from dataclasses import dataclass
from itertools import product
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from scripts.experiments import return_path_horizon as horizon
from scripts.experiments import return_path_joint_model as joint_model


@dataclass
class _Span:
    days: int = 2


def _read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


@pytest.fixture
def cpu_runner(monkeypatch):
    # NumPy slice bounds reproduce the non-JSON-serializable day length.
    offsets = np.array([0, 2, 5], dtype=np.int64)
    raw = SimpleNamespace(parts=[slice(a, b) for a, b in zip(offsets[:-1], offsets[1:])],
                          dates=('2021-01-04', '2021-01-05'))
    dat = SimpleNamespace(raw=raw)
    steps = (0, 1)
    day = SimpleNamespace(rows=(0,))
    targets = {arm: (day, day) for arm in horizon.ARMS}
    spans = {'select': _Span()}
    clock = SimpleNamespace(now=0., step_seconds=.001)
    stats = torch.ones(6, device='cpu')
    model = SimpleNamespace(state_dict=dict)
    model.to = lambda device: model

    def noop(*args, **kwargs):
        pass

    def timed_step(*args, **kwargs):
        clock.now += clock.step_seconds
        return stats

    cuda = SimpleNamespace(synchronize=noop, empty_cache=noop, max_memory_reserved=lambda: 0)
    process = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=0))
    monkeypatch.setattr(joint_model, 'new_model', lambda *args: model)
    stubs = {
        'torch': SimpleNamespace(cuda=cuda, isfinite=torch.isfinite),
        'time': SimpleNamespace(perf_counter=lambda: clock.now),
        'psutil': SimpleNamespace(Process=lambda: process),
        'configure_cuda': lambda: ('cpu', {}),
        'feature_columns': lambda: ['x'],
        'source_hashes': dict,
        'input_hashes': lambda spans: {},
        'train_axis': noop,
        'fold_ranges': lambda axis, year: spans,
        'build_fit': lambda *args: (dat, targets, steps, {}, spans, {}),
        '_load_segment': lambda *args: (raw, None),
        'DeviceWindow': lambda *args: dat,
        'optimizer': noop,
        'step': timed_step,
        'predict': lambda *args: np.zeros((5, 8)),
        'evaluation': noop,
        'save_best': lambda *args, **kwargs: 'mock-digest',
        'load_best': lambda *args, **kwargs: (model, {}),
    }
    for name, stub in stubs.items():
        monkeypatch.setattr(horizon, name, stub)
    return SimpleNamespace(dat=dat, targets=targets, steps=steps, clock=clock)


def test_pilot_serializes_largest_day_with_numpy_slice_bounds(tmp_path, cpu_runner):
    dat = cpu_runner.dat
    result = horizon.pilot(dat, cpu_runner.targets, cpu_runner.steps, 'cpu', horizon.MAX_SECONDS,
                           (dat, None), tmp_path, {}, ['x'], 0.)
    path = tmp_path / 'pilot.json'
    horizon.dump(path, result)
    saved = _read_json(path)
    assert saved == result
    assert saved['largest_date'] == '2021-01-05'
    assert type(saved['largest_n']) is int
    assert saved['largest_n'] == 3


def test_budget_rejection_never_starts_training_or_scoring(tmp_path, monkeypatch, cpu_runner):
    cpu_runner.clock.step_seconds = .1  # Pilot finishes; extrapolated training exceeds the budget.
    train, score = Mock(), Mock()
    monkeypatch.setattr(horizon, 'train_one', train)
    monkeypatch.setattr(horizon, 'score_fold', score)

    with pytest.raises(TimeoutError, match='超过预算，未启动正式训练'):
        horizon.run(tmp_path)

    train.assert_not_called()
    score.assert_not_called()
    assert _read_json(tmp_path / 'stopped.json')['error'] == 'TimeoutError'
    assert not (tmp_path / 'locked.json').exists()


def test_formal_scoring_waits_for_all_eight_model_locks(tmp_path, monkeypatch, cpu_runner):
    expected = set(product(horizon.YEARS, horizon.SEEDS, horizon.ARMS))
    locks, scored = [], []

    def lock_model(_folder, _dat, _target, _steps, _norms, _cols, year, seed, arm, info, _deadline):
        locks.append((year, seed, arm))
        return {'fit': {**info, 'initial_state_sha256': 'init', 'schedule_sha256': 'schedule'}}

    def score_fold(root, year, manifest, cols, device, deadline):
        assert len(locks) == 8
        assert set(locks) == expected
        marker = _read_json(root / 'locked.json')
        assert marker['models'] == 8
        assert marker['fits'] == {str(y): horizon.sha256(root / f'wf{y}' / 'fit.json')
                                  for y in horizon.YEARS}
        scored.append(year)
        return {}

    monkeypatch.setattr(horizon, 'train_one', lock_model)
    monkeypatch.setattr(horizon, 'score_fold', score_fold)
    monkeypatch.setattr(horizon, 'summarize', lambda daily: {'decision': {'status': 'synthetic'}})

    horizon.run(tmp_path)

    assert scored == list(horizon.YEARS)
    assert (tmp_path / 'complete.json').is_file()
