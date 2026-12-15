from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.eval import weighted_ic as ri


def test_effective_width_shrinks_with_alpha_and_matches_definition():
    n = 1800
    assert ri.effective_width(0.0, n) == pytest.approx(n)
    assert 1.0 < ri.effective_width(4.0, n) < 2.0
    widths = [ri.effective_width(a, n) for a in (0.0, 0.5, 1.0, 1.5, 2.0)]
    assert all(x > y for x, y in zip(widths, widths[1:]))


def test_alpha_is_inverted_from_breadth_not_tuned():
    n = 1800
    for width in (5, 20, 50, 200):
        alpha = ri.alpha_for_width(width, n)
        assert ri.effective_width(alpha, n) == pytest.approx(width, rel=0.02)
    assert ri.alpha_for_width(5, n) > ri.alpha_for_width(50, n) > ri.alpha_for_width(200, n)


def test_weighted_ic_matches_plain_spearman_at_alpha_zero():
    rng = np.random.default_rng(3)
    n = 400
    y = rng.normal(size=n)
    rank = np.arange(1, n + 1)
    got = ri.weighted_rank_ic(rank, y, 0.0)
    want = pd.Series(-rank.astype(float)).corr(pd.Series(y), method="spearman")
    assert got == pytest.approx(want, abs=1e-9)
    assert ri.weighted_rank_ic(rank, -y, 0.0) == pytest.approx(-want, abs=1e-9)


def test_perfect_and_reversed_orders_hit_bounds():
    n = 60
    rank = np.arange(1, n + 1)
    good = np.arange(n, 0, -1).astype(float)  # 名次越靠前收益越高
    assert ri.weighted_rank_ic(rank, good, 1.0) == pytest.approx(1.0)
    assert ri.weighted_rank_ic(rank, -good, 1.0) == pytest.approx(-1.0)


def test_daily_table_ranks_within_day_and_keeps_ties_stable():
    n = 25
    score = list(np.linspace(0.5, 0.1, n)) * 2
    y = list(np.linspace(0.05, -0.05, n)) * 2
    tab = ri.daily_weighted_ic(["2024-10-08"] * n + ["2024-10-09"] * n, score, y, 1.0)
    assert len(tab) == 2 and tab["n"].tolist() == [n, n]
    assert (tab["ic"] - 1.0).abs().max() < 1e-9


def test_short_or_degenerate_days_are_dropped_not_zeroed():
    dates = ["2024-10-08"] * 19
    assert ri.daily_weighted_ic(dates, np.linspace(1, 19, 19), np.linspace(1, 19, 19), 1.0)["ic"].isna().all()
    flat = ri.daily_weighted_ic(["2024-10-08"] * 30, np.zeros(30), np.arange(30.0), 1.0)
    assert flat["ic"].isna().all()
