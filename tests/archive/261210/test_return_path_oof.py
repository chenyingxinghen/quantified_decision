from __future__ import annotations

import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def test_late_exit_does_not_perturb_same_day_training_relevance():
    from scripts.experiments.return_path_oof import mature_events, relevance

    d = pd.DataFrame([("A", "2022-06-29", 0.10, 0), ("B", "2022-06-30", 0.05, 0),
                      ("C", "2022-07-01", 0.99, 0), ("D", "2022-06-29", 0.90, 1)],
                     columns=["code", "exit_date", "event_return_resid", "is_censored"])
    d = d.assign(date="2022-06-27", entry_date="2022-06-28", event_observed=1, hold_days=2, path_eff=0.5)
    s, cut = "2022-06-01", "2022-06-30"
    mature, stats = mature_events(d, s, cut)
    assert stats == {"late_exits_excluded": 1, "mature_events_before_join": 2}
    assert mature["code"].tolist() == ["A", "B"]
    assert mature["energy_raw"].tolist() == pytest.approx([0.025, 0.0125])
    labels, groups = relevance(mature)
    assert (labels.tolist(), groups.tolist()) == ([4, 2], [2])
    d.loc[d["code"].eq("C"), "event_return_resid"] = -1000.0
    pd.testing.assert_frame_equal(mature, mature_events(d, s, cut)[0])
    with pytest.raises(ValueError, match="entry_date < exit_date"):
        mature_events(d.assign(entry_date=d["exit_date"]), s, cut)


def test_rank_groups_days_do_not_mix():
    from scripts.experiments.return_path_oof import relevance

    panel = pd.DataFrame({"date": ["2022-01-04"] * 3 + ["2022-01-05"] * 2,
                          "energy_raw": [1.0, 2.0, 2.0, 100.0, 99.0]})
    labels, groups = relevance(panel)
    assert (labels.tolist(), groups.tolist()) == ([1, 4, 4, 4, 2], [3, 2])


def test_scoring_uses_only_t_date_candidate_mask_and_preserves_missing_extra(monkeypatch):
    from scripts.experiments import return_path_oof as oof

    t = "2022-04-01"
    one_day = pd.DataFrame({"date": [t] * 3, "code": ["000001", "000002", "000003"]})
    panels = {"features": one_day.assign(f=[1, 2, 3]), "daily": one_day.assign(is_tradable=[1, 0, 1]),
              "factors": one_day.iloc[:1].assign(g=[0.25])}

    def read_mock(folder, prefix, columns, start, end):
        assert start == end == t and prefix in panels
        assert not {"can_enter", "event_observed", "exit_date"}.intersection(columns)
        return panels[prefix][columns]

    monkeypatch.setattr(oof, "read_window", read_mock)
    score, missing = oof.load_panel(t, t, ["f"], ["g"])
    assert score["code"].tolist() == ["000001", "000003"]
    assert missing == 1 and np.isnan(score["g"].iloc[-1])


def test_fold_guard_checks_cutoff_and_overlapping_predictions():
    from scripts.experiments.return_path_oof import WAVES, Wave, validate_waves

    validate_waves(WAVES)
    with pytest.raises(ValueError, match="开发期"):
        validate_waves((Wave("2022-01-01", "2022-06-30", (("2024-01-01", "2025-01-01"),)),))
    with pytest.raises(ValueError, match="开发期"):
        validate_waves((Wave("2022-01-01", "2022-06-30", (("2022-06-30", "2022-07-01"),)),))
    with pytest.raises(ValueError, match="重叠"):
        validate_waves((WAVES[0], WAVES[0]))


ROOT = Path(__file__).resolve().parents[3]
AUDIT = ROOT / "scripts/experiments/archive/261210/return_path_execution_audit.py"


def test_original_engine_fixture_in_isolated_process():
    # 与正式回放相同的进程隔离，不把两个项目的 config/core 载入同一解释器。
    proc = subprocess.run([sys.executable, "-X", "utf8", "-B", str(Path(__file__).resolve())],
                          check=False, capture_output=True, text=True, encoding="utf-8", timeout=55)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def run_engine_fixture():
    sys.path.insert(0, str(ROOT.with_name('quantified_decision')))
    api = runpy.run_path(str(AUDIT))
    days = ["2024-10-08", "2024-10-09", "2024-10-10", "2024-10-11", "2024-10-14"]
    codes = [f"600{i:03d}" for i in range(1, 11)]
    a, b, c, d, e, f = codes[:6]
    bar = dict(open=10.0, high=10.2, low=9.8, close=10.0, preclose=10.0,
               raw_open=10.0, raw_high=10.2, raw_close=10.0, raw_preclose=10.0,
               volume=1000.0, tradestatus=1, is_st=0)
    bars = {(code, day): dict(bar) for code in codes for day in days}
    del bars[a, days[1]]
    bars[b, days[1]].update(tradestatus=0, volume=0)
    bars[c, days[1]].update(open=11.0, raw_open=11.0)
    bars[d, days[2]].update(close=9.0, raw_high=9.0)
    bars[d, days[3]].update(close=8.5, raw_preclose=9.0, raw_high=9.0)
    history = pd.DataFrame({"high": [10.2] * 20, "low": [9.8] * 20, "close": [10.0] * 20})

    class Snapshot:
        def __init__(self, day):
            self.day = day

        def get_bar(self, code):
            return bars.get((code, self.day))

        def __getitem__(self, code):
            return history

    class Handler:
        _data_cache = True

        def get_trading_dates(self, start, end):
            return [day for day in days if start <= day <= end]

        def get_market_snapshot(self, day):
            return Snapshot(day)

        def get_bar_data(self, code, day):
            return bars.get((code, day))

        def prune_bar_cache(self, keep_dates):
            pass

    scores = pd.DataFrame(list(zip([days[0]] * len(codes), codes, (10, 10, 8, 7, 6, 5, 4, 3, 2, 1)))
                          + [(dt, e, 1.0) for dt in days[1:-1]] + [(days[-1], f, 1.0)],
                          columns=["date", "code", "rank"]).sample(frac=1, random_state=42)
    result, traces = api["audit_seed"](scores, Handler(), codes, {}, days[0], days[-1])
    assert result["exact_trace_match"] and traces["base"] == traces["zero"]
    assert result["control_first_decision"]["base_orders"] == codes[:5]  # 同分 a/b 用代码排序。
    assert result["control_first_decision"]["control_orders"] == codes[5:][::-1]
    assert result["base"]["checks_rejected"] == {"missing_bar": 1, "suspended": 1,
                                                  "open_limit_up": 1, "no_next_session": 1}
    assert result["base"]["buy_fills"] == 2 and result["base"]["sell_fills"] == 1
    assert result["base"]["positions_at_end"] == 1 and result["base"]["exit_checks_blocked"] == 1
    assert traces["base"][0]["buy_attempts"][0]["execution_date"] == days[1]
    assert all(t["code"] != e for day in traces["base"] for t in day["sell_attempts"])

    # 核对记录器没有改变未包装的原策略信号或原引擎净值。只屏蔽合成场景不适用的退市表。
    class NoMetaEngine(api["BacktestEngine"]):
        def _load_delist_map(self):
            return {}

    pure, _ = api["commissioned_scores"](scores, slope=None)
    strategy = api["PrecomputedScoreStrategy"](pure, max_positions=5)
    vanilla = NoMetaEngine(strategy, Handler(), max_positions=5, buy_cost_rate=0.005, sell_cost_rate=0.005)
    raw = vanilla.run(days[0], days[-1], stock_codes=codes, verbose=False)
    assert raw["equity_curve"] == [(v["date"], v["equity"]) for v in traces["base"]]
    assert [t.stock_code for t in raw["trades"]] == [d]
    pair, delta = api["compare_replays"](traces["base"], traces["control"], 1.0)
    first = pair["first_order_sequence_difference"]
    assert first["date"] == days[0] and first["same_recorded_decision_state"]
    assert first["base_orders"] == codes[:5] and first["residual_orders"] == codes[5:][::-1]
    assert pair["order_membership_changed_days"] >= 1 and pair["buy_fill_changed_days"] >= 1
    assert pair["daily_nav_increment_delta_ci95"] is None  # 五日不够两个 10 日块。
    assert delta.sum() == pytest.approx(traces["control"][-1]["equity"] - traces["base"][-1]["equity"])
    same, daily = api["compare_replays"](traces["base"], traces["zero"], 1.0)
    assert same["order_membership_changed_days"] == 0 and same["first_order_sequence_difference"] is None
    assert not np.any(daily)
    with pytest.raises(ValueError, match="交易日轴"):
        api["compare_replays"](traces["base"], traces["control"][:-1], 1.0)


if __name__ == "__main__":
    run_engine_fixture()
