from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.eval import tilt
from core.eval.weighted_ic import alpha_for_width, daily_weighted_ic
from scripts.experiments import return_path_controls_data as ctl
from scripts.experiments.return_path_joint_data import MARKET, RawWindow
from scripts.experiments.return_path_labels import HORIZON

SEGMENTS = {"fit": 140, "select": 44, "test": 48}


@pytest.fixture
def axis():
    return pd.bdate_range("2020-10-01", "2023-01-05").strftime("%Y-%m-%d").drop(
        ["2021-12-31", "2022-12-26"])


@pytest.mark.parametrize(("year", "end"), [(2021, "2021-12-30"), (2022, "2022-12-30")])
def test_split_uses_last_market_day_and_true_warmup(axis, year, end):
    ranges = ctl.fold_ranges(axis, year)
    assert list(ranges) == list(SEGMENTS)
    assert ranges == ctl.fold_ranges(axis[axis <= end], year)  # 后续日期不移动该折。
    assert ranges["test"].end == end
    signal_days = []
    for name, n in SEGMENTS.items():
        r = ranges[name]
        assert r.days == n
        assert axis.get_loc(r.start) - axis.get_loc(r.warm) == 59
        signals = axis[axis.slice_indexer(r.start, r.end)]
        assert len(signals) == n
        signal_days.extend(signals)
    assert signal_days == axis[axis <= end][-232:].tolist()


def test_invalid_fold_rejected_before_reading(axis, monkeypatch):
    monkeypatch.setattr(ctl, "train_axis", lambda: pytest.fail("read an invalid fold"))
    for year in (2020, 2023, "2022", 2022.0):
        with pytest.raises(ValueError, match="只允许"):
            ctl.load_fold(year, ["x"])
    with pytest.raises(ValueError, match="暖机"):
        ctl.fold_ranges(axis[axis <= "2022-12-31"][-290:], 2022)
    with pytest.raises(ValueError, match="年末交易日"):
        ctl.fold_ranges(axis[axis < "2022-01-01"], 2022)
    with pytest.raises(ValueError, match="严格递增"):
        ctl.fold_ranges(axis[::-1], 2022)


@pytest.fixture
def inputs(axis, monkeypatch, tmp_path):
    days = axis[axis <= "2022-12-31"]
    codes = [f"{i:06d}" for i in range(1, 8)]
    bars = pd.MultiIndex.from_product([days, codes], names=["date", "code"]).to_frame(index=False)
    p = 10 + np.arange(len(bars), dtype=float) / 500
    bars = bars.assign(open=p, close=p, nav=p, high=p, low=p, pctChg=1., volume=100., amount=1000.,
                       turnover_rate=0.5, is_suspended=0, is_tradable=1, industry_name="Synthetic",
                       ind_asof_date=days[0], fin_pub_date=bars["date"], lim_asof_date=days[0], limit_is_rebuilt=0)
    for year in (2021, 2022):
        start = ctl.fold_ranges(days, year)["fit"].start
        t2 = days[days.get_loc(start) + 2]
        bars.loc[bars["date"].eq(t2) & bars["code"].eq(codes[0]), ["is_suspended", "is_tradable"]] = [1, 0]
    snapshots = bars[["date", "code"]].assign(x=p)
    market = pd.DataFrame(1., index=days, columns=MARKET).assign(date=days)
    frames = {"daily": bars, "features": snapshots, "market": market}
    calls = []

    root = tmp_path / "data"
    for field, path in {"DATA_DIR": root, "ACTIVE_DATA_DIR": root, "CLEAN_DIR": root / "clean",
                        "FEATURES_DIR": root / "features",
                        "MARKET_FEATURE_PANEL": root / "features" / "market_panel_dev.parquet"}.items():
        monkeypatch.setattr(ctl.cfg, field, path)

    def read_parquet(path, *, columns, filters):
        (_, _, start), (_, _, end) = filters
        assert filters == [("date", ">=", start), ("date", "<=", end)]
        assert start <= end <= "2022-12-31"
        if path == ctl.cfg.MARKET_FEATURE_PANEL:
            kind, frame, year = "market", frames["market"], None
        else:
            kind, year = path.stem.rsplit("_", 1)
            frame = frames[kind]
            frame = frame.loc[frame["date"].str.startswith(year)]
        calls.append((kind, year, start, end))
        return frame.loc[frame["date"].between(start, end), columns].iloc[::-1].reset_index(drop=True)

    monkeypatch.setattr(ctl, "train_axis", lambda: days)
    monkeypatch.setattr(pd, "read_parquet", read_parquet)
    return days, frames, calls


@pytest.mark.parametrize("year", [2021, 2022])
def test_load_fold_caps_each_read_and_each_horizon(inputs, year):
    days, frames, calls = inputs
    ranges = ctl.fold_ranges(days, year)
    fold = ctl.load_fold(year, ["x"])
    assert list(fold) == list(SEGMENTS)
    expected_calls = []
    prices = frames["daily"].set_index(["date", "code"])["nav"]
    for name, (raw, truth) in fold.items():
        span = ranges[name]
        for kind, start in (("daily", span.warm), ("features", span.start)):
            expected_calls += [(kind, str(y), start, span.end)
                               for y in range(int(start[:4]), int(span.end[:4]) + 1)]
        expected_calls.append(("market", None, span.warm, span.end))
        pd.testing.assert_index_equal(raw.axis, days[days.slice_indexer(span.warm, span.end)])
        pd.testing.assert_index_equal(raw.dates, days[days.slice_indexer(span.start, span.end)])
        assert truth.shape == (len(raw.keys), 7) and truth.dtype == np.float64
        assert raw.keys.iloc[raw.parts[-1]]["date"].tolist() == [span.end] * 7
        for h in range(1, 8):
            # Last mature signal is end - (h+1) market days, exactly end-8 for R7.
            assert np.isnan(truth[raw.parts[-h - 1].start:, h - 1]).all()
            last_mature = raw.parts[-h - 2]
            entry = raw.dates[-h - 1]
            expected = [prices[span.end, code] / prices[entry, code] - 1
                        for code in raw.keys.iloc[last_mature]["code"]]
            np.testing.assert_allclose(truth[last_mature, h - 1], expected, rtol=0, atol=1e-14)
    assert calls == expected_calls
    fit, y = fold["fit"]
    first = fit.parts[0].start
    assert fit.keys.iloc[first]["code"] == "000001"
    assert np.isnan(y[first, 0]) and np.isfinite(y[first, 1:]).all()


@pytest.mark.parametrize(("fault", "message"), [
    ("daily_limit", "单日超过"), ("segment_limit", "行情合计超过"), ("missing_warm", "行情日历不完整"),
    ("missing_feature", "候选缺少特征键"), ("future_asof", "未来 fin_pub_date"),
])
def test_load_fold_guards_coverage_limits_and_asof(inputs, monkeypatch, fault, message):
    days, frames, _ = inputs
    span = ctl.fold_ranges(days, 2022)["fit"]
    if fault == "segment_limit":
        monkeypatch.setattr(ctl, "MAX_BARS", 100)
    elif fault == "daily_limit":
        monkeypatch.setattr(ctl, "MAX_DAILY", 6)
    elif fault == "missing_warm":
        frames["daily"] = frames["daily"].loc[lambda x: x["date"].ne(span.warm)]
    elif fault == "missing_feature":
        frame = frames["features"]
        frames["features"] = frame.loc[~(frame["date"].eq(span.start) & frame["code"].eq("000001"))]
    else:
        frame = frames["daily"]
        frame.loc[frame["date"].eq(span.warm), "fin_pub_date"] = span.start
    with pytest.raises(ValueError, match=message):
        ctl.load_fold(2022, ["x"])


def _scoring_window(counts):
    axis = pd.bdate_range("2022-01-03", periods=59 + len(counts)).strftime("%Y-%m-%d")
    dates = axis[59:].rename("date")
    keys = pd.DataFrame([(day, f"{i:06d}") for day, n in zip(dates, counts, strict=True) for i in range(1, n + 1)],
                        columns=["date", "code"])
    edges = np.r_[0, np.cumsum(counts)]
    parts = [slice(a, b) for a, b in zip(edges[:-1], edges[1:], strict=True)]
    unused = np.empty(0)
    return RawWindow(keys, parts, dates, axis, unused, unused, unused, unused, unused, unused)


def test_daily_r7_uses_finite_pairs_average_ties_and_keeps_missing_days():
    counts = (54, 50, 49, 50, 50, 50)
    raw = _scoring_window(counts)
    scores = np.concatenate([np.arange(n, dtype=float) // 2 for n in counts])
    truth = np.full((len(scores), HORIZON), np.nan)
    truth[:, -1] = -scores
    truth[raw.parts[0], -1] = np.arange(54) % 7
    truth[0, -1], scores[1] = np.nan, np.inf
    truth[raw.parts[3], -1] = 0.01   # constant returns
    scores[raw.parts[4]] = 0         # constant scores
    truth[raw.parts[5], -1] = np.nan
    expected = pd.Series(scores[2:54]).corr(pd.Series(truth[2:54, -1]), method="spearman")
    ic = ctl.daily_r7(raw, truth, scores)
    pd.testing.assert_index_equal(ic.index, raw.dates)
    np.testing.assert_allclose(ic.to_numpy(), [expected, -1, np.nan, np.nan, np.nan, np.nan])
    with pytest.raises(ValueError, match="逐行对齐"):
        ctl.daily_r7(raw, truth, scores[:, None])


def test_evaluate_scores_matches_shared_tilt_and_reindexes_all_dates():
    counts = (65, 53, 63, 65, 72, 55, 68, 58, 60)
    raw = _scoring_window(counts)
    code = raw.keys["code"].astype(int).to_numpy()
    scores = code * np.repeat([1., -1.] * 4 + [1.], counts)
    truth = np.full((len(scores), HORIZON), np.nan)
    truth[:, 0] = code * np.repeat(np.arange(1, 10), counts) / 10_000
    truth[raw.parts[2], -1] = code[raw.parts[2]] / 1000
    for i in (1, 7, 8):
        truth[raw.parts[i], 0] = np.nan
    truth[raw.parts[3].start:raw.parts[3].start + 3, 0] = np.nan
    out = ctl.evaluate_scores(raw, truth, scores)
    pd.testing.assert_index_equal(out.index, raw.dates)
    assert out.columns.tolist() == ["ic_r7", "wic5", "net_active5", "net5", "wic50", "net_active50", "net50"]
    pd.testing.assert_series_equal(out["ic_r7"], ctl.daily_r7(raw, truth, scores))
    assert out.iloc[[1, 7, 8], 1:].isna().all().all()
    for n in (5, 50):
        ref = tilt.tilt_series(raw.keys.assign(score=scores), raw.keys.assign(r1=truth[:, 0]),
                               kind="breadth", top_n=n, ladder=5, buy_cost=0.0008, sell_cost=0.0013)
        alpha = alpha_for_width(n, int(np.median(counts)))
        wic = daily_weighted_ic(raw.keys["date"], scores, truth[:, 0], alpha).set_index("date")["ic"]
        np.testing.assert_allclose(out[f"wic{n}"], wic.reindex(raw.dates))
        for col, metric in ((f"net_active{n}", "active"), (f"net{n}", "gross")):
            want = pd.Series(ref[metric] - ref["cost"], index=ref["dates"]).reindex(raw.dates)
            np.testing.assert_allclose(out[col], want)
        r1 = truth[raw.parts[0], 0]
        assert out[f"net{n}"].iloc[0] == pytest.approx(r1[-n:].mean() - 0.0008)
        assert out[f"net_active{n}"].iloc[0] == pytest.approx(r1[-n:].mean() - r1.mean() - 0.0008)


def test_no_observable_r1_keeps_other_metrics_and_dates():
    raw = _scoring_window((60, 60))
    truth = np.full((len(raw.keys), HORIZON), np.nan)
    scores = np.tile(np.arange(60.), 2)
    truth[:, -1] = scores / 1000
    out = ctl.evaluate_scores(raw, truth, scores)
    pd.testing.assert_index_equal(out.index, raw.dates)
    np.testing.assert_allclose(out["ic_r7"], [1., 1.])
    assert out.iloc[:, 1:].isna().all().all()
