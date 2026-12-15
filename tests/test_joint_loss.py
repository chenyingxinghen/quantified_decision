from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from core.models.joint_loss import mature_energy, point_loss, pair_loss, sample_pairs


def test_maturity_checks_exit_not_signal_date_and_preserves_order():
    lab = pd.DataFrame({'date': ['2023-11-01']*4, 'code': ['a', 'b', 'c', 'd'],
        'event_observed': [1, 1, 1, 0], 'is_censored': [0]*4, 'hold_days': [20]*4,
        'event_return_resid': [.2]*4, 'path_eff': [.5]*4,
        'exit_date': ['2023-12-29', '2024-01-02', None, '2023-12-20']})
    keys = lab.loc[[1, 0, 3, 2], ['date', 'code']]
    e, audit = mature_energy(keys, lab, '2023-12-29')
    assert np.isnan(e[[0, 2, 3]]).all()
    assert e[1] == pytest.approx(.005)
    assert audit == {'candidates': 4, 'mature': 1, 'excluded_immature': 2}


def test_mse_matches_original_with_masked_targets_and_gradients():
    x = torch.tensor([.5, -.5, 9.], requires_grad=True)
    y = torch.tensor([.1, .3, float('nan')])
    valid = torch.isfinite(y)
    loss = point_loss(x, y, valid, 'mse')
    assert loss.item() == pytest.approx((.4**2 + .8**2)/2)
    loss.backward()
    assert torch.allclose(x.grad, torch.tensor([.4, -.8, 0.]))


def test_huber_matches_mse_near_zero_but_bounds_tail_gradient():
    x = torch.tensor([.5, 5.], requires_grad=True)
    y = torch.zeros(2); valid = torch.ones(2, dtype=torch.bool)
    assert point_loss(x[:1], y[:1], valid[:1], 'huber') == point_loss(x[:1], y[:1], valid[:1], 'mse')
    huber = point_loss(x, y, valid, 'huber')
    assert huber < point_loss(x, y, valid, 'mse')
    huber.backward()
    assert torch.allclose(x.grad, torch.tensor([.5, 1.]))


def test_empty_labels_are_zero_and_have_finite_zero_gradient():
    for arm in ('mse', 'huber', 'mixed'):
        x = torch.tensor([1., 2.], requires_grad=True)
        loss = point_loss(x, torch.full((2,), float('nan')), torch.zeros(2, dtype=torch.bool), arm)
        loss.backward()
        assert loss.item() == 0 and torch.equal(x.grad, torch.zeros(2))


def test_pairs_stay_within_day_valid_rows_and_repeat_from_seed():
    ids = [np.array([10, 12, 14]), np.array([20]), np.array([30, 31])]
    a, b, w = sample_pairs(ids, 10, np.random.default_rng(7))
    a2, b2, w2 = sample_pairs(ids, 10, np.random.default_rng(7))
    assert np.array_equal(a, a2) and np.array_equal(b, b2) and np.array_equal(w, w2)
    assert (a != b).all() and w.sum() == pytest.approx(1.)
    assert set(a) <= {0, 2, 4, 20, 21}
    assert np.array_equal(a < 20, b < 20)


def test_pair_loss_prefers_correct_order_and_is_shift_invariant():
    target = torch.tensor([2., 1.]); a = torch.tensor([0]); b = torch.tensor([1]); w = torch.ones(1)
    good = torch.tensor([1., 0.], requires_grad=True)
    loss = pair_loss(good, target, a, b, w)
    assert loss < pair_loss(-good, target, a, b, w)
    assert loss == pair_loss(good + 7, target, a, b, w)
    loss.backward()
    assert good.grad[0] < 0 < good.grad[1]


def test_ties_and_no_pairs_have_no_gradient():
    for a, b, w in [(torch.tensor([0]), torch.tensor([1]), torch.ones(1)),
                    (torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long), torch.empty(0))]:
        score = torch.tensor([1., 2.], requires_grad=True)
        loss = pair_loss(score, torch.ones(2), a, b, w)
        loss.backward()
        assert loss.item() == 0 and torch.equal(score.grad, torch.zeros(2))
