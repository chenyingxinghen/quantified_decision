from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.experiments import return_path_ema as exp


def test_epochs_are_taken_from_the_frozen_raw_points():
    cell = next(c for c in exp.cells() if c.name == 'order27')
    old = {'config': asdict(cell), 'checkpoints': {'fixed': {'epoch': 8, 'updates': 1104},
                                                  'best': {'epoch': 2, 'updates': 276}}}
    assert exp.epoch_plan(2021, cell, old) == {'fixed': 8, 'best': 2}
    with pytest.raises(ValueError, match='原始比较点'):
        exp.epoch_plan(2022, cell, old)
    old['checkpoints']['best']['updates'] -= 1
    with pytest.raises(ValueError, match='原始比较点'):
        exp.epoch_plan(2021, cell, old)


def test_raw_weight_gate_detects_one_ulp_or_different_dtype():
    model = torch.nn.Linear(1, 1, bias=False)
    ref = {k: v.clone() for k, v in model.state_dict().items()}
    exp.verify_state(model, ref)
    with pytest.raises(ValueError):
        exp.verify_state(model, {'weight': ref['weight'].double()})
    with pytest.raises(ValueError):
        exp.verify_state(model, {'weight': torch.nextafter(ref['weight'], torch.ones_like(ref['weight']))})


def test_replay_averages_post_step_weights_without_feedback(monkeypatch):
    cell = next(c for c in exp.cells() if c.name == 'base7')
    net = torch.nn.Linear(1, 1, bias=False)
    net.weight.detach().zero_()
    bank = SimpleNamespace(rank=torch.zeros(1))
    monkeypatch.setattr(exp, 'new_model', lambda arch, seed: net)
    monkeypatch.setattr(exp, 'optimizer', lambda *a: None)
    monkeypatch.setattr(exp, 'gate', lambda *a: None)
    order = []

    @torch.no_grad()
    def post_step(model, opt, dat, tg, i, **kw):
        order.append((kw['epoch'], i))
        model.weight.add_(1)
        return torch.ones(6)

    def capture(tag, ep, model, ema):
        t = exp.HALF_LIFE * ep
        assert ema.updates == t and model.weight.item() == t
        weights = ema.beta ** np.arange(t - 1, -1, -1, dtype=float)
        want = np.average(np.arange(1, t + 1), weights=weights)
        assert ema.state_dict()['weight'].item() == pytest.approx(want, rel=2e-5)
        return ep

    monkeypatch.setattr(exp, 'step', post_step)
    picked = exp.replay_one(cell, bank, None, list(range(138)), {'fixed': 8, 'best': 5}, capture, float('inf'))
    assert picked == {'best': 5, 'fixed': 8}
    rng = np.random.default_rng(7)
    assert order == [(ep, int(i)) for ep in range(1, 9) for i in rng.permutation(138)]
