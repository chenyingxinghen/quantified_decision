from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from core.models.norm import NormStats
from scripts.experiments import return_path_controls_loss as controls
from scripts.experiments.return_path_joint_archive import features, load_best, save_best
from scripts.experiments.return_path_joint_model import JointRank, RankOnly
from scripts.experiments.return_path_joint_protocol import HISTORY, PATH_UNIT, sha256


def _pack(days, dates=("2022-11-01",)):
    edges = np.cumsum([0, *map(len, days)])
    raw = SimpleNamespace(parts=[slice(lo, hi) for lo, hi in zip(edges[:-1], edges[1:])], dates=dates)
    return controls.make_day_targets(raw, np.concatenate(days), "cpu")


def _truth(r7):
    y = np.full((len(r7), 7), np.nan, dtype=np.float64)
    y[:, -1] = r7
    return y


class _Outputs(nn.Module):
    """Independent outputs expose the exact gradients for every candidate and horizon."""
    def __init__(self, scores):
        super().__init__()
        self.score = nn.Parameter(torch.as_tensor(scores, dtype=torch.float64))
        self.path = nn.Parameter(torch.zeros(len(scores), 7, dtype=torch.float64))
        self.batches = []

    def forward(self, rows):
        self.batches.append(rows.tolist())
        return self.score[rows], self.path[rows]


def _step(model, tg, loss, i=0, *, seed=7, epoch=1):
    dat = SimpleNamespace(inputs=lambda j, arch: (torch.arange(len(tg[j].y)),))
    opt = torch.optim.SGD(model.parameters(), lr=0.0)
    return controls.step(model, opt, dat, tg, i, arch="rank", loss=loss, pair_seed=seed, epoch=epoch)


@pytest.mark.parametrize(("loss", "weights"), [
    ("binned_gain", [0, 1, 19, 0, 1, 0]),
    ("binned_equal", [0, 1, 1, 0, 1, 0]),
    ("continuous_gain", np.array([1, 1.5, 39, 0, 1, 1]) / 40),
    ("continuous_equal", [1, 1, 1, 0, 1, 1]),
])
def test_four_objectives_use_expected_targets_weights_and_scale(monkeypatch, loss, weights):
    r7 = 1 + np.arange(40) / 100
    r7[1] = np.nextafter(r7[0], 2.0)  # Different at float64 precision only.
    r7[3] = r7[2]  # Tied ranks 3 and 4 become 3.5, not 3 or 4.
    truth = _truth(np.insert(r7, 1, np.nan))
    truth[0, 0], truth[1, 0], truth[0, 2] = 0.05, 0.10, -0.10
    tg = _pack([truth])
    pairs = np.array([[0, 1, 39, 2, 19, 21], [1, 2, 0, 3, 20, 20]])

    def draw(n, date_key, seed, epoch):
        assert n == 40 and date_key == 20221101
        return pairs

    monkeypatch.setattr(controls, "_sample_pairs", draw)
    scores = np.linspace(-0.9, 1.1, len(truth)) ** 2
    model = _Outputs(scores)
    rows = np.flatnonzero(np.isfinite(truth[:, -1]))
    margins = (scores[rows[pairs[0]]] - scores[rows[pairs[1]]]) * [-1, -1, 1, 0, -1, 1]
    w = np.asarray(weights)
    rank = np.dot(w, np.logaddexp(0, -margins)) / w.sum()
    curve = (1.0 + 1.5 + (r7 / PATH_UNIT - 0.5).mean()) / 3  # Mean of the three nonempty heads.

    result = _step(model, tg, loss)
    assert result.shape == (6,) and not result.requires_grad and result.grad_fn is None
    assert model.batches == [list(range(len(truth)))]
    assert result[:3].tolist() == pytest.approx([rank + 0.2 * curve, rank, curve])
    assert result[4:].tolist() == pytest.approx([np.count_nonzero(w), w.sum() ** 2 / (w @ w)])
    assert model.score.grad[1] == 0  # Missing R7, but still part of the forward and path loss.
    assert model.path.grad[1, 0] != 0 and model.path.grad[1, -1] == 0
    assert model.path.grad[:, 1].count_nonzero() == 0


def test_continuous_gain_normalizes_sum_below_one(monkeypatch):
    tg = _pack([_truth(np.arange(40) / 100)])
    monkeypatch.setattr(controls, "_sample_pairs", lambda *_: np.array([[0], [1]]))
    model = _Outputs(np.r_[-0.5, 0.5, np.zeros(38)])
    result = _step(model, tg, "continuous_gain")  # Total pair weight is 1/40, not 1.
    assert result[1].item() == pytest.approx(np.logaddexp(0, -1))
    assert result[4:].tolist() == pytest.approx([1, 1])
    assert model.score.grad[:2].tolist() == pytest.approx([1 / (1 + np.e), -1 / (1 + np.e)])


@pytest.mark.parametrize("r7", [[np.nan] * 3, [np.nan, 0.03, np.nan], [0.05] * 3])
def test_no_effective_pairs_still_update_path_gradients(r7):
    truth = _truth(r7)
    truth[1, 0] = 0.10
    model = _Outputs([3, 10, -12])
    result = _step(model, _pack([truth]), "continuous_gain")
    assert torch.isfinite(result).all() and result[2] > 0
    assert result[0].item() == pytest.approx(0.2 * result[2].item())
    assert result[[1, 4, 5]].tolist() == [0, 0, 0]
    assert model.score.grad.count_nonzero() == 0 and model.path.grad[1, 0] < 0


def test_empty_labels_yield_differentiable_zero():
    model = _Outputs([3, 10, -12])
    result = _step(model, _pack([_truth([np.nan] * 3)]), "binned_gain")
    assert result.tolist() == [0] * 6
    assert all(p.grad.count_nonzero() == 0 for p in model.parameters())


def test_step_returns_global_preclip_norm():
    model = _Outputs([5.0, -5.0])
    result = _step(model, _pack([_truth([-0.05, 0.05])]), "binned_equal")
    rank_grad = 1 / (1 + np.exp(-10))
    expect = np.sqrt(2 * rank_grad**2 + 2 * 0.1**2)
    after = torch.linalg.vector_norm(torch.cat([p.grad.flatten() for p in model.parameters()])).item()
    assert result[3].item() == pytest.approx(expect)
    assert after == pytest.approx(1.0)


def test_percentiles_use_the_mature_cross_section_of_each_day():
    day = _truth([0.01, 0.02])
    later = _truth(0.1 + np.arange(40) / 100)
    model = _Outputs([1.0, -1.0])
    alone = _step(model, _pack([day]), "binned_gain")
    together = _step(model, _pack([day, later], ("2022-11-01", "2022-11-02")), "binned_gain")
    assert alone[1].item() == pytest.approx(np.logaddexp(0, 2))  # Pooled ranks would put both in bin 0.
    torch.testing.assert_close(alone, together, rtol=0, atol=0)


def test_pair_attempts_and_date_seed_are_independent_of_visit_order():
    dates = ("2022-04-12", "2022-07-21")
    n, seed, epoch = 11, 9, 4
    day = _truth(np.arange(n) / 100)
    tg = _pack([day, day], dates)
    reordered = _pack([day, day], dates[::-1])
    model = _Outputs(np.sin(np.arange(n)))
    a = _step(model, tg, "binned_equal", 0, seed=seed, epoch=epoch)
    _step(model, tg, "binned_equal", 1, seed=seed, epoch=epoch)
    b = _step(model, reordered, "binned_equal", 1, seed=seed, epoch=epoch)
    torch.testing.assert_close(a, b, rtol=0, atol=0)

    attempts = np.random.default_rng(np.random.SeedSequence([seed, 20220412, epoch])).integers(0, n, (2, 8192))
    pairs = controls._sample_pairs(n, 20220412, seed, epoch)
    np.testing.assert_array_equal(pairs, attempts[:, attempts[0] != attempts[1]])
    assert 0 < a[4].item() == pairs.shape[1] < 8192  # For n=11 every distinct rank is in its own bin.
    for other in ((20220721, seed, epoch), (20220412, seed + 1, epoch), (20220412, seed, epoch + 1)):
        assert not np.array_equal(pairs, controls._sample_pairs(n, *other))


def _inputs(arch):
    gen = torch.Generator().manual_seed(7)
    rank = torch.randn((3, 49), generator=gen)
    if arch == "rank":
        return (rank,)
    return (rank, torch.ones(3, HISTORY, 8), torch.ones(2, HISTORY, 8), torch.tensor([0, 1, 1]),
            torch.randn((HISTORY, 17), generator=gen))


@pytest.mark.parametrize(("arch", "model_type"), [("rank", RankOnly), ("joint", JointRank)])
def test_gradient_probe_matches_unclipped_shared_gradients_and_preserves_state(arch, model_type):
    model = model_type().train()
    model.heads.path.eval()
    truth = _truth([-0.05, np.nan, 0.1])
    truth[1, 0] = 0.01
    tg = _pack([truth])
    x = _inputs(arch)
    dat = SimpleNamespace(inputs=lambda i, a: x if a == arch else ())
    zs = []
    with torch.no_grad(), model.heads.register_forward_pre_hook(lambda _, inp: zs.append(inp[0])):
        model(*x)
    z = zs[0].requires_grad_()
    score, path = model.heads(z)
    rank = F.softplus(score[0] - score[2])  # The only two mature names; both orientations are equivalent.
    path_term = 0.1 * (F.smooth_l1_loss(path[[0, 2], -1], torch.tensor([-1., 2.]))
                       + F.smooth_l1_loss(path[1, 0], torch.tensor(0.2)))
    (gr,) = torch.autograd.grad(rank, z, retain_graph=True)
    (gp,) = torch.autograd.grad(path_term, z)
    rn, pn = gr.norm().item(), gp.norm().item()

    for i, p in enumerate(model.parameters()):
        p.grad = torch.full_like(p, 0.125) if i % 2 else None
    grads = [(p.grad, p.grad.clone() if p.grad is not None else None) for p in model.parameters()]
    modes = [m.training for m in model.modules()]
    state = {k: v.clone() for k, v in model.state_dict().items()}
    rng = torch.random.get_rng_state()
    np_rng = np.random.get_state()
    kwargs = dict(arch=arch, loss="continuous_gain", pair_seed=9, epoch=3)

    def draw_from_torch(*_):
        torch.rand(())

    # Probe enables autograd itself, and even a stochastic forward hook must not advance Torch RNG.
    with torch.no_grad(), model.register_forward_pre_hook(draw_from_torch):
        result = controls.gradient_probe(model, dat, tg, 0, **kwargs)
    # The full sampled loss accumulates thousands of repeated pairs into two FP32 scores.
    assert result["rank_norm"] == pytest.approx(rn, rel=1e-4)
    assert result["path_norm"] == pytest.approx(pn)
    assert result["ratio"] == pytest.approx(pn / rn, rel=1e-4)
    assert result["cosine"] == pytest.approx((gr * gp).sum().item() / rn / pn, abs=1e-6)
    assert result["pairs"] == controls._sample_pairs(2, 20221101, 9, 3).shape[1]
    assert result["ess"] == pytest.approx(result["pairs"])
    json.dumps(result, allow_nan=False)
    assert torch.equal(rng, torch.random.get_rng_state())
    np.testing.assert_equal(np.random.get_state(), np_rng)
    assert modes == [m.training for m in model.modules()]
    assert all(torch.equal(state[k], v) for k, v in model.state_dict().items())
    for p, (original, saved) in zip(model.parameters(), grads, strict=True):
        assert p.grad is original and (original is None or torch.equal(original, saved))

    opt = torch.optim.SGD(model.parameters(), lr=0.0)
    metrics = controls.step(model, opt, dat, tg, 0, **kwargs)
    assert metrics[4:].tolist() == pytest.approx([result["pairs"], result["ess"]])

    truth[:, -1] = np.nan
    path_only = controls.gradient_probe(model, dat, _pack([truth]), 0, **kwargs)
    assert path_only["rank_norm"] == path_only["pairs"] == path_only["ess"] == 0
    assert path_only["path_norm"] > 0 and path_only["ratio"] is None and path_only["cosine"] is None
    json.dumps(path_only, allow_nan=False)


@pytest.mark.parametrize(("arch", "model_type"), [("rank", RankOnly), ("joint", JointRank)])
def test_checkpoint_roundtrip_architecture_metadata_and_strictness(tmp_path, arch, model_type):
    model = model_type().eval()
    rng = np.random.default_rng(7)
    norms = {k: NormStats.fit(rng.normal(size=(16, n))) for k, n in
             (("rank", 49), ("stage", 7), ("industry", 7), ("market", 17))}
    cols = [f"f{i}" for i in range(49)]
    path = tmp_path / f"{arch}.pt"
    digest = save_best(path, model.state_dict(), rank_columns=cols, norms=norms,
                       arm="binned_gain", seed=7, epoch=4, val_ic=0.13, fit={"fold": 2}, architecture=arch)
    assert digest == sha256(path)
    data = torch.load(path, weights_only=True)
    assert data["format"] == "return_path_joint_checkpoint_v1" and data["architecture"] == model_type.__name__
    assert data["history"] == HISTORY and data["path_unit"] == PATH_UNIT
    assert data["columns"] == features(cols) and data["fit"] == {"fold": 2}
    assert (data["arm"], data["seed"], data["best_epoch"], data["best_val_r7_ic"]) == ("binned_gain", 7, 4, 0.13)
    # No expected type is required for v1 joint or rank; both dispatch on the stored tag.
    loaded, read_norms = load_best(path, rank_columns=cols, expected_sha256=digest)
    assert type(loaded) is model_type and not loaded.training
    assert {k: v.to_dict() for k, v in read_norms.items()} == {k: v.to_dict() for k, v in norms.items()}
    x = _inputs(arch)
    with torch.inference_mode():
        assert all(torch.equal(a, b) for a, b in zip(model(*x), loaded(*x), strict=True))
    other = "joint" if arch == "rank" else "rank"
    with pytest.raises(ValueError, match="结构"):
        load_best(path, rank_columns=cols, expected_sha256=digest, architecture=other)
    with pytest.raises(ValueError, match="顺序"):
        load_best(path, rank_columns=cols[::-1], expected_sha256=digest)
    with pytest.raises(ValueError, match="SHA-256"):
        load_best(path, rank_columns=cols, expected_sha256="0" * 64)

    # An archive with a checked SHA but a falsified architecture tag still fails strict state loading.
    bad = tmp_path / "mislabelled.pt"
    data["architecture"] = "JointRank" if arch == "rank" else "RankOnly"
    torch.save(data, bad)
    with pytest.raises(RuntimeError, match="state_dict"):
        load_best(bad, rank_columns=cols, expected_sha256=sha256(bad))
