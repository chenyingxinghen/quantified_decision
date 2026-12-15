from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from scripts.experiments import return_path_stage_readout as probe
from scripts.experiments.return_path_joint_model import JointRank, masked_mean


def test_latest_uses_last_observation_only_inside_same_window():
    encoded = torch.arange(48.0).reshape(2, 2, 12).requires_grad_()
    mask = torch.zeros(2, 1, 12, dtype=torch.bool)
    mask[0, 0, [3, 9]] = True
    mask[1, 0, 1] = True
    out = probe.latest_ten(encoded, mask)
    torch.testing.assert_close(out, torch.tensor([[9., 21.], [0., 0.]]))
    out.sum().backward()
    expected = torch.zeros_like(encoded)
    expected[0, :, 9] = 1
    torch.testing.assert_close(encoded.grad, expected)


@pytest.mark.parametrize('groups', [0, 2])
def test_restoring_avg10_reproduces_original_both_heads_and_gradients(monkeypatch, groups):
    monkeypatch.setattr(probe, 'latest_ten', lambda h, m: masked_mean(h, m, 10))
    torch.manual_seed(7)
    baseline = JointRank()
    torch.manual_seed(7)
    candidate = probe.LatestStageRank()
    assert probe.fit.state_hash(candidate) == probe.fit.state_hash(baseline)
    assert sum(p.numel() for p in candidate.parameters()) == 10456
    stage = torch.randn(3, 60, 8)
    stage[..., -1] = 1.
    stage[0, -3:, -1] = 0.
    stage[2, :, -1] = 0.
    x = (torch.randn(3, 49), stage, torch.randn(groups, 60, 8),
         torch.tensor([0, groups, groups]), torch.randn(60, 17))
    a, b = (model(*x) for model in (baseline, candidate))
    for u, v in zip(a, b, strict=True):
        torch.testing.assert_close(u, v, rtol=0., atol=0.)
    grads = [torch.autograd.grad(sum(head.square().sum() for head in out), tuple(model.parameters()), allow_unused=True)
             for model, out in ((baseline, a), (candidate, b))]
    for u, v in zip(*grads, strict=True):
        if u is None:
            assert v is None
        else:
            torch.testing.assert_close(u, v, rtol=0., atol=0.)


def test_latest_encoding_is_causal_even_if_later_days_have_values():
    torch.manual_seed(7)
    model = probe.LatestStageRank()
    stage = torch.randn(2, 60, 8)
    mask = torch.ones(2, 1, 60, dtype=torch.bool)
    mask[..., -3:] = False
    stage[..., -1] = mask.squeeze(1)
    with torch.no_grad():
        full = model.stage['conv'](stage.transpose(1, 2))
        prefix = model.stage['conv'](stage[:, :-3].transpose(1, 2))
    torch.testing.assert_close(probe.latest_ten(full, mask), prefix[..., -1])


def test_pair_hit_and_scaled_loss_ignore_positive_score_rescaling():
    score = np.array([0., 1., 2.])
    scores = np.stack((score, 8. * score + 3., -score, score * 0), axis=1)
    hit, loss, std = probe.pair_metrics(scores, np.array([1, 1, 2]), np.array([0, 2, 0]), np.array([1, -1, 0]))
    np.testing.assert_array_equal(hit, [1., 1., 0., .5])
    assert loss[0] == pytest.approx(loss[1])
    assert loss[0] < np.log(2) < loss[2]
    assert loss[3] == pytest.approx(np.log(2)) and std[3] == 0


def test_daily_pairs_omit_any_seven_horizon_missing_before_pairing(monkeypatch):
    raw = SimpleNamespace(dates=['2022-01-04', '2022-01-05'], parts=[slice(0, 3), slice(3, 6)])
    truth = np.tile(np.arange(6.)[:, None], (1, 7))
    truth[0, 3] = np.nan
    truth[3:, -1] = np.nan
    def pairs(n, date, seed, epoch):
        assert n == 2 and date == 20220104 and seed == probe.EVAL_SEED
        return np.array([[1], [0]])
    monkeypatch.setattr(probe, '_sample_pairs', pairs)
    score = np.array([1000., 1., 2., 3., 4., 5.])
    frame = probe.daily_metrics(raw, truth, {(1, 7): np.stack((score, -score), axis=1)})
    assert frame.iloc[0]['avg_r1_s7_hit'] == 1.
    assert frame.iloc[0]['latest_r1_s7_hit'] == 0.
    assert frame.iloc[1].isna().all()


def test_gate_requires_r1_gain_not_just_harming_r7():
    daily = {}
    for year in probe.YEARS:
        columns = {}
        for seed in probe.SEEDS:
            for h in probe.HORIZONS:
                for metric in probe.METRICS:
                    columns[f'avg_r{h}_s{seed}_{metric}'] = np.full(42, .5)
                    columns[f'latest_r{h}_s{seed}_{metric}'] = np.full(42, .495 if h == 1 else .48)
        daily[year] = pd.DataFrame(columns)
    out = probe.summarize(daily)
    assert out['checks'] == {'r1': False, 'interaction': True}
    assert out['decision'] == 'not_supported'
    for frame in daily.values():
        frame[['latest_r1_s7_hit', 'latest_r1_s27_hit']] = .51
        frame.loc[0, 'avg_r7_s7_hit'] = np.nan
    out = probe.summarize(daily)
    assert out['decision'] == 'supports_r1_specific_readout'
    assert out['hit']['interaction']['delta'] == pytest.approx(.03)
    assert all(row['days'] == 41 for row in out['hit']['folds'].values())
