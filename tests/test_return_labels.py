import numpy as np
import pandas as pd
import pytest

from core.labels.return_path import build_return_paths, return_columns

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


def test_terminal_only_equivalent_with_missing_and_late_quotes():
    d = bars()
    d.loc[d["code"].eq("B") & d["date"].eq(DAYS[8]), "is_suspended"] = 1
    for cap in (DAYS[7], DAYS[8], DAYS[-1]):
        expected = paths(d, label_end=cap)[["entry_observed", "r_7"]]
        terminal = build_return_paths(d, DAYS, start=T, end=T, label_end=cap, terminal_only=True)
        pd.testing.assert_frame_equal(terminal.set_index("code").drop(columns="date"), expected)
