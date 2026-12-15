import numpy as np
import pytest
import torch
from scripts.experiments import train_r10_head as head


def test_head_ties_no_backfill_and_gradient():
    y = np.arange(106, dtype=float)
    y[0] = np.nan
    scores = torch.zeros(106, requires_grad=True)
    labels = head.head_targets(y, [np.arange(1, 106)], np.arange(106), [slice(0, 106)])
    loss = head.head_loss(scores, slice(0, 106), labels, 1)
    assert loss.item() == pytest.approx(.8 * np.log(2))
    loss.backward()
    assert scores.grad[0] == scores.grad[5] == 0
    assert (scores.grad[1:5] > 0).all() and (scores.grad[-50:] < 0).all()
    assert head.head_loss(scores, slice(0, 106), [None], 1) == 0


def test_volatility_uses_only_available_labels_and_falls_back_per_date():
    bins = head.volatility_bins(np.array([1., 1., 2., np.nan, 10.]), [np.arange(4)])
    assert bins[0] == bins[1] and bins[2] > bins[1] and (bins[3:] == -1).all()
    pairs = (np.array([0, 0, 3]), np.array([1, 2, 4]), np.ones(3), np.array([.8, 1.2, 1.]))
    actual = head.same_bin_pairs(pairs, bins, [slice(0, 3), slice(3, 5)])[-1]
    np.testing.assert_allclose(actual, [.92, 1.08, 1.])


def test_interaction_reuses_weights_and_preserves_market_head():
    torch.manual_seed(7)
    args = (torch.randn(4, 49), torch.randn(2, 61, 8), torch.randn(1, 61, 8),
            torch.randn(61, 17), torch.tensor([0, 1, 0, 1]), torch.zeros(4, dtype=torch.long),
            torch.tensor([0, 0, 1, 1]))
    args[1][:, :, -1] = 1
    args[2][:, :, -1] = 1
    for mode in ('live', 'off'):
        original = head.f.ref.trial.Context(mode)
        model = head.Interaction(mode)
        model.load_state_dict(original.state_dict())
        before, after = [x.block_outputs(*args) for x in (original, model)]
        assert torch.equal(before['market'], after['market'])
        assert torch.equal(before['score'], after['score']) == (mode == 'off')
        after['score'].sum().backward()
        assert torch.isfinite(model.context_query.weight.grad).all()
