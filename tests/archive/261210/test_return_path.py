from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.experiments.return_path_labels import build_return_paths, return_columns
from scripts.experiments.return_path_metrics import block_interval
from scripts.experiments import return_path_probe as probe
from scripts.experiments.return_path_probe import _fit_predict, downside_score, paired_topk, validate_windows

DAYS = ["2022-12-29", "2022-12-30", "2023-01-03", "2023-01-04", "2023-01-05",
        "2023-01-06", "2023-01-09", "2023-01-10", "2023-01-11", "2023-01-12"]
T = DAYS[0]


def bars() -> pd.DataFrame:
    # 第三行模拟原始报价因公司行动变尺度；规范化开盘参考价仍为 100+i。
    return pd.DataFrame([
        {"date": day, "code": code, "open": 10.0 if i < 2 else 5.0,
         "close": 10.0 if i < 2 else 5.0, "nav": (100 + i) * scale,
         "is_suspended": 0, "is_tradable": 1}
        for code, scale in (("A", 1), ("B", 2)) for i, day in enumerate(DAYS)
    ])


def paths(d: pd.DataFrame, *, label_end: str = DAYS[-1]) -> pd.DataFrame:
    return build_return_paths(d, DAYS, start=T, end=T, label_end=label_end).set_index("code")


def test_exact_market_day_index_across_year_and_price_scale():
    d = bars().sample(frac=1, random_state=7)
    d.loc[d["date"].eq(DAYS[2]), "open"] *= 1.02  # 日内 open/close 也应进入计算。
    y = paths(d)
    for code in ("A", "B"):
        first = 102 * 1.02 / 101 - 1
        assert y.loc[code, "r_1"] == pytest.approx(first)
        assert y.loc[code, "r_7"] == pytest.approx(108 / 101 - 1)
    assert y["entry_observed"].all()


def test_missing_and_suspended_marks_do_not_shift_other_horizons_or_candidate_mask():
    d = bars()
    cut = d["code"].eq("A") & d["date"].eq(DAYS[2])
    suspended = d["code"].eq("A") & d["date"].eq(DAYS[3])
    b_entry = d["code"].eq("B") & d["date"].eq(DAYS[1])
    d.loc[suspended | b_entry, "is_suspended"] = 1
    d.loc[suspended | b_entry, "is_tradable"] = 0
    y = paths(d.loc[~cut])
    assert list(y.index) == ["A", "B"]  # 未来不可观测不删除 T 日候选。
    assert np.isnan(y.loc["A", "r_1"]) and np.isnan(y.loc["A", "r_2"])
    assert y.loc["A", "r_3"] == pytest.approx(104 / 101 - 1)
    assert not y.loc["B", "entry_observed"]
    assert y.loc["B", return_columns()].isna().all()


def test_label_cutoff_is_per_horizon_even_if_later_quotes_are_passed_in():
    short = paths(bars(), label_end=DAYS[3])
    assert short["r_2"].notna().all()
    assert short[return_columns()[2:]].isna().all().all()
    assert paths(bars(), label_end=T)[return_columns()].isna().all().all()


def test_duplicate_bars_and_invalid_calendar_fail_fast():
    d = bars()
    with pytest.raises(ValueError, match="键重复"):
        paths(pd.concat([d, d.iloc[:1]]))
    with pytest.raises(ValueError, match="市场日历"):
        build_return_paths(d, DAYS[::-1], start=T, end=T, label_end=DAYS[-1])


def test_downside_readout_can_swap_terminal_ranking():
    y = np.array([[-0.02, 0, 0.03], [0.01, 0.02, 0.025]])
    assert y[:, -1].argmax() == 0
    assert downside_score(y).argmax() == 1
    assert downside_score(y, weight=0).tolist() == y[:, -1].tolist()


def test_topk_masks_only_after_ranking_and_uses_deterministic_ties():
    d = pd.DataFrame({"date": [T, T, DAYS[1], DAYS[1]], "code": ["B", "A", "D", "C"],
                      "r_7": [0.03, np.nan, 0.02, 0.01]})
    a = np.array([0.5, 0.5, 1.0, 0.5])  # 同分按 code，第一天选 A，不补成 B。
    b = np.array([1.0, 0.5, 0.5, 1.0])
    out = paired_topk(d, a, b, k=1)
    assert out["ranked_days"] == out["changed_days"] == 2
    assert out["left_complete_days"] == out["paired_complete_days"] == 1
    assert out["right_complete_days"] == 2
    assert out["changed_paired_days"] == 1
    assert out["right_minus_left_R7_proxy"] == pytest.approx(-0.01)


def test_auxiliary_loss_affects_shared_terminal_prediction_and_seed_is_repeatable():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(40, 4)).astype(np.float32)
    y = rng.normal(scale=0.01, size=(40, 7)).astype(np.float32)
    y[::3, 0] = np.nan
    days = np.repeat(DAYS[:2], 20)
    kwargs = {"seed": 7, "epochs": 1}
    point = _fit_predict(x, y, days, x[:4], use_path=False, **kwargs)
    repeat = _fit_predict(x, y, days, x[:4], use_path=False, **kwargs)
    path = _fit_predict(x, y, days, x[:4], use_path=True, **kwargs)
    assert np.array_equal(point, repeat)
    assert not np.allclose(point[:, -1], path[:, -1], atol=1e-7, rtol=0)


def test_out_of_bounds_window_is_rejected_before_any_io():
    validate_windows("2022-10-01", "2022-11-30", "2023-01-01", "2023-03-31")
    for val_start, val_end in (("2025-01-01", "2025-03-31"), ("2022-11-01", "2023-03-31")):
        with pytest.raises(ValueError, match="开发期"):
            validate_windows("2022-10-01", "2022-11-30", val_start, val_end)
    with pytest.raises(ValueError, match="开发期"):
        validate_windows("2023-01-01", "2023-03-31", "2023-04-01", "2023-06-01")


def test_forward_reads_tail_only_for_label_maturity(monkeypatch):
    d = bars()
    halt = d["date"].eq(DAYS[1]) & d["code"].eq("B")
    d.loc[halt, ["is_suspended", "is_tradable"]] = [1, 0]
    calls = []

    def fake_read(folder, prefix, cols, start, end):
        calls.append((prefix, start, end))
        return d.loc[d["date"].between(start, end)].assign(f=1.0)[list(cols)].copy()

    monkeypatch.setattr(probe, "_read_window", fake_read)
    frame, report = probe.load_split(T, DAYS[-1], np.array(DAYS), ["f"], mature_dates_only=True)
    assert calls == [("daily", T, DAYS[-1]), ("features", T, DAYS[1])]
    assert report["signal_end"] == DAYS[1] and report["maturable_r7_days"] == 2
    assert frame["date"].unique().tolist() == DAYS[:2]
    assert frame.loc[frame["date"].eq(T) & frame["code"].eq("B"), "r_7"].isna().tolist() == [True]


def test_shape_difference_and_terminal_are_reported_on_same_full_path_days():
    records = []
    for day in (T, DAYS[2]):
        for code, r1, r7 in (("A", 0.01, 0.01), ("B", -0.04, 0.07), ("C", -0.01, 0.02)):
            label = dict.fromkeys(return_columns(), 0.0)
            label.update(r_1=r1, r_7=r7)
            if day != T and code == "C":
                label["r_2"] = np.nan
            records.append({"date": day, "code": code, **label})
    frame = pd.DataFrame(records)
    a, b = np.tile([2.0, 1.0, 0.0], 2), np.tile([2.0, 0.0, 1.0], 2)
    coverage, trace = probe._paired_topk_trace(frame, a, b, k=2, whole_path=True, market_days=DAYS[:3])
    assert coverage["left_complete_path_days"] == coverage["paired_complete_days"] == 2
    assert coverage["right_complete_path_days"] == coverage["paired_complete_path_days"] == 1
    assert trace[probe.DOWNSIDE_DIFF][0] == pytest.approx(-0.015)
    assert trace[probe.MATCHED_R7_DIFF][0] == pytest.approx(-0.025)
    assert np.isnan(trace[probe.MATCHED_R7_DIFF][1:]).all()
    assert np.isnan(trace[probe.R7_DIFF][1])  # 空白交易日没有被压缩。
    assert trace[probe.R7_DIFF][2] == pytest.approx(-0.025)


def test_block_interval_preserves_fold_lengths_and_requires_coverage():
    a, b = np.full(30, 0.02), np.full(60, 0.08)
    assert block_interval([a, b], reps=30) == pytest.approx([0.06, 0.06])
    assert block_interval([a[:19], b], reps=30) is None
    b[10:22] = np.nan
    one = block_interval([a, b], reps=100)
    assert one == block_interval([a, b], reps=100)
    assert one[0] < one[1]


def test_forward_cli_rejects_overrides_before_running(monkeypatch, capsys):
    def must_not_run():
        pytest.fail("固定协议收到覆盖参数不应读取数据或训练")

    monkeypatch.setattr(probe, "run_forward", must_not_run)
    monkeypatch.setattr(probe.sys, "argv", ["return_path_probe.py", "--forward", "--seed", "7"])
    with pytest.raises(SystemExit) as info:
        probe.main()
    assert info.value.code == 2
    assert "不接受" in capsys.readouterr().err


def test_terminal_only_equivalent_with_missing_and_late_quotes():
    d = bars()
    d.loc[d["code"].eq("B") & d["date"].eq(DAYS[8]), "is_suspended"] = 1
    for cap in (DAYS[7], DAYS[8], DAYS[-1]):
        expected = paths(d, label_end=cap)[["entry_observed", "r_7"]]
        terminal = build_return_paths(d, DAYS, start=T, end=T, label_end=cap, terminal_only=True)
        pd.testing.assert_frame_equal(terminal.set_index("code").drop(columns="date"), expected)


def test_rank_residual_day_targets_and_percentile_are_independent():
    from scripts.experiments import return_path_residual as res

    raw = np.array([0.2, 0.3, 0.3, 0.5, 0.0, 12.0, 11.0, 10.0, 9.0, 8.0])
    days = np.repeat(DAYS[:2], 5)
    parts = res.slices_by_day(days)
    full = res.day_percentile(raw, days)
    assert full[:5].tolist() == pytest.approx([0.4, 0.7, 0.7, 1.0, 0.2])
    assert np.array_equal(full[:5], res.day_percentile(raw[:5], days[:5]))
    q = res.list_targets(raw, days, parts)
    assert q[:5].sum() == pytest.approx(1) and q[5:].sum() == pytest.approx(1)
    assert q[3] > q[1] == q[2] > q[0] > q[4]
    changed = raw.copy()
    changed[5] = -100
    assert np.array_equal(q[:5], res.list_targets(changed, days, parts)[:5])
    with pytest.raises(ValueError, match="有限成熟标签"):
        res.list_targets(np.where(raw == 0.5, np.nan, raw), days, parts)


def test_rank_residual_uses_t_keys_and_keeps_missing_feature_values():
    from scripts.experiments import return_path_residual as res

    keys = pd.DataFrame({"date": [T, T], "code": ["000001", "000002"]})
    snap = keys.assign(f=[np.nan, 4.0]).iloc[::-1]
    x = res.align_values(keys, snap, ["f"], dtype=np.float32)
    assert x.dtype == np.float32 and np.isnan(x[0, 0]) and x[1, 0] == 4.0
    assert res.align_values(keys, snap, ["f"], mask=np.array([False, True])).tolist() == [[4.0]]
    with pytest.raises(ValueError, match="主键错位"):
        res.align_values(keys, snap.iloc[:1], ["f"])


def test_rank_residual_real_zero_head_and_fixed_fit_are_exact():
    import torch
    from scripts.experiments import return_path_residual as res

    torch.set_num_threads(2)
    rng = np.random.default_rng(78)
    x = rng.normal(size=(24, 49)).astype(np.float32)
    days = np.repeat(DAYS[:2], 12)
    parts = res.slices_by_day(days)
    b = rng.normal(size=len(x))
    q = res.list_targets(x[:, 0], days, parts)
    full = res.with_percentile(x, res.day_percentile(b, days))
    actual_first = res.with_percentile(x[:12], res.day_percentile(b[:12], days[:12]))
    model, zero, losses = res.fit_model(full, b, q, parts, seed=7, deadline=np.inf)
    delta = res.predict_delta(model, full, parts)
    assert np.array_equal(b + res.predict_delta(zero, full, parts), b)
    assert np.array_equal(res.predict_delta(model, actual_first, parts[:1]), delta[:12])
    assert np.any(delta != 0) and np.abs(delta).max() <= 1.0
    repeat, _, repeat_losses = res.fit_model(full, b, q, parts, seed=7, deadline=np.inf)
    assert losses == repeat_losses and np.array_equal(delta, res.predict_delta(repeat, full, parts))
