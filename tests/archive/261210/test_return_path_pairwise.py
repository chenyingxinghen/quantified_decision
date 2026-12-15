import numpy as np
import pytest
import torch

from core.models.norm import NormStats
from scripts.experiments.return_path_joint_archive import load_best, save_best
from scripts.experiments.return_path_joint_model import new_model
from scripts.experiments.return_path_joint_pairwise import binned_gain_loss, pairwise_loss, sampled_pairs


def test_best_checkpoint_roundtrip_and_refusal(tmp_path):
    rng = np.random.default_rng(7)
    norms = {k: NormStats.fit(rng.normal(size=(50, n))) for k, n in
             (("rank", 49), ("stage", 7), ("industry", 7), ("market", 17))}
    cols = [f"f{i}" for i in range(49)]
    model = new_model("joint", 7).eval()
    path = tmp_path / "mse_s7.pt"
    args = dict(rank_columns=cols, norms=norms, arm="mse", seed=7, epoch=3, val_ic=0.12, fit={"fit_days": 40})
    digest = save_best(path, model.state_dict(), **args)
    loaded, stats = load_best(path, rank_columns=cols, expected_sha256=digest)
    assert not loaded.training
    assert {k: v.to_dict() for k, v in stats.items()} == {k: v.to_dict() for k, v in norms.items()}
    x = (torch.randn(3, 49), torch.ones(3, 60, 8), torch.ones(2, 60, 8), torch.tensor([0, 1, 1]), torch.randn(60, 17))
    with torch.inference_mode():
        assert all(torch.equal(a, b) for a, b in zip(model(*x), loaded(*x), strict=True))
    with pytest.raises(ValueError, match="顺序"):
        load_best(path, rank_columns=cols[::-1], expected_sha256=digest)
    with pytest.raises(ValueError, match="SHA-256"):
        load_best(path, rank_columns=cols, expected_sha256="0" * 64)
    with pytest.raises(FileExistsError):
        save_best(path, model.state_dict(), **args)



def test_pairwise_loss_rewards_correct_order_and_has_finite_gradients():
    target = torch.tensor([0.0, 0.5, 1.0])
    correct = torch.tensor([-1.0, 0.0, 1.0], requires_grad=True)
    reversed_scores = torch.tensor([1.0, 0.0, -1.0], requires_grad=True)
    left = torch.tensor([0, 0, 1])
    right = torch.tensor([1, 2, 2])

    correct_loss = pairwise_loss(correct, target, left, right)
    reversed_loss = pairwise_loss(reversed_scores, target, left, right)

    assert correct_loss < reversed_loss
    correct_loss.backward()
    assert torch.isfinite(correct.grad).all()
    assert correct.grad[0] > 0 and correct.grad[2] < 0


def test_pairwise_loss_ignores_equal_target_pairs():
    score = torch.tensor([0.0, 1.0, 2.0], requires_grad=True)
    target = torch.tensor([0.0, 0.0, 1.0])
    loss = pairwise_loss(score, target, torch.tensor([0, 0]), torch.tensor([1, 2]))
    expected = torch.nn.functional.softplus(torch.tensor(-2.0))
    assert loss.item() == pytest.approx(expected.item())


@pytest.mark.parametrize("bins", [5, 10, 20])
def test_binned_gain_has_zero_within_bin_gradient(bins):
    score = torch.tensor([1., -1., 0.], requires_grad=True)
    target = torch.tensor([-4.99, -4.98, 4.99])
    loss = binned_gain_loss(score, target, torch.tensor([0]), torch.tensor([1]), bins)
    loss.backward()
    assert loss.item() == 0
    assert torch.equal(score.grad, torch.zeros_like(score))


def test_binned_gain_weights_pairs_by_linear_gain_difference():
    score = torch.tensor([0., 1., -1.], requires_grad=True)
    target = torch.tensor([-4., 0., 5.])  # bins 0, 2, 4 for K=5
    left, right = torch.tensor([0, 0]), torch.tensor([1, 2])
    loss = binned_gain_loss(score, target, left, right, 5)
    expected = (2 * torch.nn.functional.softplus(torch.tensor(-1.))
                + 4 * torch.nn.functional.softplus(torch.tensor(1.))) / 6
    assert loss.item() == pytest.approx(expected.item())
    loss.backward()
    assert torch.isfinite(score.grad).all()


def test_sampled_pairs_are_reproducible_and_never_self_pairs():
    left, right = sampled_pairs(50, np.random.default_rng(7))
    again_left, again_right = sampled_pairs(50, np.random.default_rng(7))

    assert len(left) > 0
    assert np.array_equal(left, again_left)
    assert np.array_equal(right, again_right)
    assert np.all(left != right)
    assert np.all((left >= 0) & (left < 50))
    assert np.all((right >= 0) & (right < 50))
