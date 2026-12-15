from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from scripts.experiments.return_path_joint_data import (
    MARKET, DeviceWindow, aligned_paths, build_inputs, fit_norms, make_targets,
)
from scripts.experiments.return_path_joint_model import CausalConv, gradient_audit, losses, new_model
from scripts.experiments.return_path_joint_protocol import HISTORY, PARAMETERS, Window


@pytest.fixture
def panel():
    days = pd.bdate_range("2022-01-03", periods=HISTORY + 10).strftime("%Y-%m-%d")
    codes = [f"{j+1:06d}" for j in range(7)]
    rank = [f"x{j}" for j in range(49)]
    rng = np.random.default_rng(7)
    rows = []
    for i, date in enumerate(days):
        for j, code in enumerate(codes):
            if i == 4 and j == 1:
                continue  # Missing market day, no row offset.
            name = ("Transport" if j < 3 else "Metal") if j != 5 else None
            if (i, j) == (HISTORY, 1):
                name = "Automotive"  # A new industry changes global ids but not prior stock inputs.
            suspended = (i, j) == (HISTORY - 2, 2)
            p = 10 + i / 100 + j / 10
            rows.append(dict(date=date, code=code, open=p * 0.99, high=p * 1.01, low=p * 0.98, close=p,
                             nav=p, pctChg=1.2 - 0.1 * j + 0.03 * (i % 7), is_suspended=int(suspended),
                             is_tradable=int(not suspended), volume=200 + 23 * j, amount=30 * p,
                             turnover_rate=0.5 + i / 100, industry_name=name, ind_asof_date=days[0] if name else None,
                             fin_pub_date=None, lim_asof_date=days[0], limit_is_rebuilt=0))
    bars = pd.DataFrame(rows)
    snapshots = bars.loc[bars.date >= days[HISTORY - 1], ["date", "code"]].reset_index(drop=True)
    snapshots = pd.concat((snapshots, pd.DataFrame(rng.random((len(snapshots), 49)), columns=rank)), axis=1)
    market = pd.DataFrame(rng.normal(size=(len(days), len(MARKET))), columns=MARKET).assign(date=days)
    return bars, snapshots, market, days, rank, codes


def _windows(panel):
    bars, snapshots, market, days, rank, _ = panel
    window = Window("fixture", days[HISTORY - 1], days[-1], len(days) - HISTORY + 1, len(snapshots), days[0], len(bars))
    arr = build_inputs(bars, snapshots, market, days, window.start, rank)
    truth = aligned_paths(arr, bars, window)
    target = make_targets(arr, truth)
    return window, arr, target, fit_norms(arr, target)


def test_point_in_time_inputs_keep_candidate_axis_and_industry_switch(panel):
    bars, snapshots, market, days, rank, codes = panel
    win, full, target, norms = _windows(panel)
    trunc = build_inputs(bars[bars.date <= win.start], snapshots[snapshots.date.eq(win.start)],
                         market[market.date <= win.start], days[:HISTORY], win.start, rank)
    a, b = DeviceWindow(full, norms, "cpu"), DeviceWindow(trunc, norms, "cpu")
    assert all(torch.equal(u, v) for u, v in zip(a.inputs(0, "joint"), b.inputs(0, "joint"), strict=True))
    # First day did not inherit the new group; second day does. Missing class stays a candidate.
    _, stage, industry, member, _ = a.inputs(0, "joint")
    assert tuple(stage.shape) == (len(codes), HISTORY, 8)
    assert member[1] == member[2] and member[5] == industry.shape[0]
    assert stage[1, 4, -1] == 0 and stage[2, HISTORY-2, -1] == 0
    _, _, ind_next, next_members, _ = a.inputs(1, "joint")
    assert ind_next.shape[0] == 3 and next_members[1] != next_members[2]
    assert not target.mask[full.parts[-1]].any()  # No labels, no deletion.
    assert full.keys.iloc[full.parts[-1]]["code"].tolist() == codes
    assert target.steps[-1] == len(full.parts) - 3
    assert not target.mask[full.parts[target.steps[-1]], -1].any()


def test_industry_aggregates_use_that_days_membership(panel):
    _, raw, _, _ = _windows(panel)
    t = HISTORY - 1
    own = raw.industry_ids[raw.parts[0]][0]
    # 3 names in Transport on the first signal day, 2 on the day a name switches.
    np.testing.assert_allclose(raw.industry[own, t:t+2, 5], np.log1p([3, 2]), atol=1e-7)
    raw_return = raw.stage[raw.stock_ids[raw.parts[0]][:3], t, 0]
    assert raw.industry[own, t, 0] == pytest.approx(float(raw_return.mean()))
    assert raw.industry[own, t, 1] == pytest.approx(float(raw_return.std()), rel=1e-5)


@pytest.mark.parametrize("column,value", [("ind_asof_date", "2025-01-01"), ("fin_pub_date", "2025-01-01"),
                                            ("limit_is_rebuilt", 1)])
def test_point_in_time_violations_fail_closed(panel, column, value):
    bars, snaps, market, days, cols, _ = panel
    bars.loc[bars.index[0], column] = value
    with pytest.raises(ValueError, match="未来"):
        build_inputs(bars, snaps, market, days, days[HISTORY - 1], cols)


def test_models_are_same_capacity_direct_heads_with_sorting_grads(panel):
    _, arr, target, norms = _windows(panel)
    dat = DeviceWindow(arr, norms, "cpu")
    q = torch.from_numpy(target.q[arr.parts[0]])
    for arm, p in PARAMETERS.items():
        model = new_model(arm, 7)
        assert sum(x.numel() for x in model.parameters()) == p
        x = dat.inputs(0, arm)
        assert len(x) == (1 if arm == "rank" else 5)
        s, curve = model(*x)
        assert s.shape == (7,) and curve.shape == (7, 7) and torch.unique(s).numel() > 1
        assert all(v > 0 for v in gradient_audit(model, x, q, arm).values())
        reread = new_model(arm, 7)
        assert torch.equal(s, reread(*x)[0])


def test_same_day_missing_r7_not_counted_and_shorter_path_still_trains():
    score = torch.tensor([10., 1., -1.], requires_grad=True)
    path = torch.ones((3, 7), requires_grad=True)
    q = torch.tensor([0., 0.8, 0.2])
    valid = torch.zeros_like(path, dtype=torch.bool)
    valid[0, 0] = True  # Stock 0 has valid R1, missing R7.
    total, rank, curve = losses(score, path, q, torch.zeros_like(path), valid)
    expect = -(q[1:] * score[1:].log_softmax(0)).sum()
    assert rank.item() == pytest.approx(expect.item()) and curve.item() == pytest.approx(0.5)
    total.backward()
    assert score.grad[0] == 0 and path.grad[0, 0] > 0 and path.grad[:, 1:].abs().sum() == 0
    assert losses(score, path, torch.zeros_like(q), torch.zeros_like(path), valid)[1] == 0


def test_causal_conv_respects_prefix_even_at_dilation():
    model = CausalConv(8, dilation=4).eval()
    x = torch.randn((4, 8, 61), generator=torch.Generator().manual_seed(7))
    mutated = x.clone()
    mutated[..., 50:] *= 100
    assert torch.equal(model(x)[..., :50], model(mutated)[..., :50])
