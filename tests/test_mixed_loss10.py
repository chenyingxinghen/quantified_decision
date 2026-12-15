import numpy as np
import pytest
import torch
from core.models.joint_loss import pair_loss, sample_pairs
from scripts.experiments.train_mixed_loss10 import block_pairs, pair_term


@pytest.mark.parametrize('days', [1, 5, 8])
def test_split_pair_loss_and_gradient_equal_whole_block(days):
    raw = np.array([1., 2., 2., np.nan, 0., 0., 0., 0., -1., np.nan, np.nan, np.nan,
                    3., 4., 5., -1.] * 3, dtype=np.float32)
    labels = torch.from_numpy(raw)
    ids = [g[np.isfinite(raw[g])] for g in np.arange(4, 4+days*4).reshape(days, 4)]
    score = torch.linspace(-1, 1, len(raw), requires_grad=True)
    rng = np.random.default_rng(123)
    pairs = block_pairs(ids, raw, rng)
    ref_rng = np.random.default_rng(123)
    a, b, w = map(torch.as_tensor, sample_pairs(ids, 0, ref_rng))
    expected = pair_loss(score, labels, a, b, w)
    assert rng.bit_generator.state == ref_rng.bit_generator.state
    slices = [slice(i, min(i+8, 4+days*4)) for i in range(4, 4+days*4, 8)]
    actual = sum(pair_term(score[s], s, pairs) for s in slices)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, score)[0], torch.autograd.grad(expected, score)[0])


def test_no_pairs_gives_zero_gradient():
    score = torch.randn(3, requires_grad=True)
    pairs = block_pairs([np.array([1])], np.zeros(3), np.random.default_rng(3))
    pair_term(score, slice(0, 3), pairs).backward()
    assert torch.equal(score.grad, torch.zeros(3))
