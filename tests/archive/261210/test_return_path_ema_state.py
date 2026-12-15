from __future__ import annotations

import json
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from scripts.experiments.return_path_ema_state import ParamEMA, assert_raw_replay
from scripts.experiments.return_path_joint_model import JointRank


def _toy_params(*shapes, dtype=torch.float32):
    return nn.ParameterList(nn.Parameter(torch.full(shape, 1000.0, dtype=dtype, device="cpu"))
                            for shape in shapes)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_ema_matches_explicit_weighted_mean_without_initial_mass(dtype):
    model = _toy_params((3,), (2, 2), dtype=dtype)
    ema = ParamEMA(model, half_life=2.5)
    assert ema.updates == 0
    assert ema.beta == 2.0 ** (-1.0 / 2.5)
    with pytest.raises(RuntimeError, match="first update"):
        ema.state_dict()

    history = []
    for step in range(1, 13):
        with torch.no_grad():
            for i, p in enumerate(model):
                pattern = torch.arange(p.numel(), dtype=dtype, device="cpu").reshape_as(p)
                p.copy_((step - 4) * pattern + (-1)**step * (step + i))
        history.append([p.detach().clone() for p in model])
        ema.update(model)
        state = ema.state_dict()
        weights = 2.0 ** (-np.arange(step - 1, -1, -1) / 2.5)
        for i, actual in enumerate(state.values()):
            assert actual.dtype == dtype and actual.device.type == "cpu" and not actual.requires_grad
            if step == 1:
                assert torch.equal(actual, history[0][i])
            expected = sum(float(w) * row[i].double() for w, row in zip(weights, history, strict=True))
            torch.testing.assert_close(actual, (expected / float(weights.sum())).to(dtype))
        assert ema.updates == step


def test_default_half_life_halves_weight_of_observation_138_steps_ago():
    model = _toy_params((2,))
    ema = ParamEMA(model)
    assert ema.beta == 2.0 ** (-1.0 / 138)
    for t in range(139):
        with torch.no_grad():
            model[0].copy_(torch.tensor([t == 0, t == 138], device="cpu"))
        ema.update(model)
    old, newest = ema.state_dict()["0"]
    assert ema.updates == 139
    assert float(old / newest) == pytest.approx(0.5, abs=2e-6)


def test_joint_snapshots_are_independent_and_load_strictly():
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        model, restored = JointRank(), JointRank()
    ema = ParamEMA(model)
    with torch.inference_mode():
        ema.update(model)
        first = ema.state_dict()
    preserved = ema.state_dict()
    name, raw = next(model.named_parameters())
    expected = raw.detach().clone()
    first[name].add_(10)
    assert torch.equal(preserved[name], expected)
    assert torch.equal(raw, expected)
    assert torch.equal(ema.state_dict()[name], expected)

    with torch.no_grad():
        raw.add_(2)
    ema.update(model)
    assert torch.equal(preserved[name], expected)
    assert not torch.equal(ema.state_dict()[name], expected)
    restored.load_state_dict(preserved, strict=True)
    assert all(torch.equal(v, preserved[k]) for k, v in restored.state_dict().items())


def test_ema_leaves_cpu_optimizer_trajectory_gradients_and_rng_unchanged():
    def step(model, opt):
        opt.zero_grad(set_to_none=True)
        x = torch.randn((4, 3), device="cpu")
        model(x).square().mean().backward()
        opt.step()

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        raw = nn.Sequential(nn.Linear(3, 4, device="cpu"), nn.Dropout(0.4), nn.Linear(4, 2, device="cpu"))
        other = deepcopy(raw)
        raw_opt, other_opt = (torch.optim.AdamW(m.parameters()) for m in (raw, other))
        before = torch.get_rng_state()
        ema = ParamEMA(raw)
        assert torch.equal(torch.get_rng_state(), before)
        for _ in range(8):
            before = torch.get_rng_state()
            step(other, other_opt)
            expected_rng = torch.get_rng_state()
            torch.set_rng_state(before)
            step(raw, raw_opt)
            grads = [p.grad for p in raw.parameters()]
            versions = [p._version for p in raw.parameters()]
            ema.update(raw)
            ema.state_dict()
            assert torch.equal(torch.get_rng_state(), expected_rng)
            assert all(m.training for m in raw.modules())
            for p, expected, grad, version in zip(raw.parameters(), other.parameters(), grads, versions, strict=True):
                assert torch.equal(p, expected) and p._version == version
                assert p.grad is grad and torch.equal(p.grad, expected.grad)
                for key, value in other_opt.state[expected].items():
                    assert torch.equal(raw_opt.state[p][key], value)


@pytest.mark.parametrize("half_life", [0, -1, np.nan, np.inf])
def test_ema_rejects_invalid_half_life(half_life):
    with pytest.raises(ValueError, match="half_life"):
        ParamEMA(_toy_params((1,)), half_life=half_life)


@pytest.mark.parametrize("persistent", [True, False])
def test_ema_rejects_buffers(persistent):
    model = _toy_params((1,))
    model.register_buffer("unsupported", torch.zeros(1, device="cpu"), persistent=persistent)
    with pytest.raises(ValueError, match="buffers"):
        ParamEMA(model)


def test_ema_rejects_nonfloating_parameters_and_parameter_replacement():
    model = nn.ParameterList([nn.Parameter(torch.ones(1, dtype=torch.int64, device="cpu"), requires_grad=False)])
    with pytest.raises(ValueError, match="floating-point"):
        ParamEMA(model)
    model = _toy_params((1,))
    ema = ParamEMA(model)
    with pytest.raises(ValueError, match="original model"):
        ema.update(deepcopy(model))
    model[0] = nn.Parameter(model[0].detach().clone())
    with pytest.raises(ValueError, match="parameter layout"):
        ema.update(model)
    assert ema.updates == 0


@pytest.fixture
def replay_case():
    keys = pd.DataFrame({"date": ["2022-01-18", "2022-01-18", "2022-01-19"],
                         "code": ["000001", "000002", "000001"]}, index=[13, 8, 62])
    values = np.arange(1, 25, dtype=np.float32).reshape(3, 8) / np.float32(7)
    archived = keys.reset_index(drop=True).assign(seed=np.int16(7), score=values[:, 0], **{
        f"pred_r{h}": values[:, h] * np.float32(0.05) for h in range(1, 8)})
    return keys, values, archived


def test_replay_is_exact_and_json_serializable_with_archive_dtype_decode(replay_case):
    keys, values, archive = replay_case
    wide = values[:, 1].astype(np.float64) * 0.05
    assert np.any(wide.astype(np.float32) != archive["pred_r1"].to_numpy())
    expected = {"rows": 3, "seed": 7, "max_abs_score_diff": 0.0, "max_abs_path_diff": 0.0}
    report = assert_raw_replay(keys, values, archive, np.int16(7))
    assert json.loads(json.dumps(report, allow_nan=False)) == expected
    assert assert_raw_replay(keys, values, archive.assign(pred_r1=wide), 7) == expected


@pytest.mark.parametrize("col", ["score", *(f"pred_r{h}" for h in range(1, 8))])
def test_replay_rejects_one_ulp_drift_in_any_archived_prediction(replay_case, col):
    keys, values, archive = replay_case
    v = archive.at[0, col]
    archive.at[0, col] = np.nextafter(v, np.float32(np.inf))
    with pytest.raises(ValueError, match=f"{col} drift"):
        assert_raw_replay(keys, values, archive, 7)


@pytest.mark.parametrize("transform,message", [
    (lambda f: f.iloc[:-1], "row count"),
    (lambda f: f.iloc[[1, 0, 2]], "row order"),
    (lambda f: f.iloc[[0, 0, 2]], "duplicate date/code"),
    (lambda f: f.drop(columns="pred_r7"), "missing or duplicate columns"),
    (lambda f: pd.concat([f, f[["score"]]], axis=1), "missing or duplicate columns"),
    (lambda f: f.assign(code=["1", "000002", "000001"]), "date/code keys"),
    (lambda f: f.assign(code=[None, "000002", "000001"]), "missing or non-finite date/code"),
    (lambda f: f.assign(seed=[7, 27, 7]), "seed"),
    (lambda f: f.assign(seed=pd.array([7, None, 7], dtype="Int16")), "seed"),
])
def test_replay_rejects_incomplete_misaligned_or_wrong_seed_archive(replay_case, transform, message):
    keys, values, archive = replay_case
    with pytest.raises(ValueError, match=message):
        assert_raw_replay(keys, values, transform(archive), 7)


def test_replay_rejects_duplicate_raw_keys_even_when_they_match_archive(replay_case):
    keys, values, archive = replay_case
    with pytest.raises(ValueError, match="raw keys has duplicate"):
        assert_raw_replay(keys.iloc[[0, 0, 2]], values, archive.iloc[[0, 0, 2]], 7)


@pytest.mark.parametrize("transform", [lambda x: x[:, :7], lambda x: x.astype(np.float64)])
def test_replay_requires_fp32_scores_and_all_seven_paths(replay_case, transform):
    keys, values, archive = replay_case
    with pytest.raises(ValueError, match=r"\[N,8\] FP32"):
        assert_raw_replay(keys, transform(values), archive, 7)


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_replay_rejects_nonfinite_predictions_from_either_side(replay_case, invalid):
    keys, values, archive = replay_case
    corrupt = values.copy()
    corrupt[1, 2] = invalid
    with pytest.raises(ValueError, match="non-finite values from predict"):
        assert_raw_replay(keys, corrupt, archive, 7)
    archive.at[1, "pred_r2"] = np.float32(invalid)
    with pytest.raises(ValueError, match="non-finite archive values"):
        assert_raw_replay(keys, values, archive, 7)
