import numpy as np

from scripts.eval.replay_r10_head_risk import replace_top5


def test_screen_uses_original_order_and_distinct_reserves():
    order = np.arange(30, 5, -1)
    extreme = np.zeros(31, dtype=bool)
    extreme[order[[1, 3, 5, 7]]] = True
    np.testing.assert_array_equal(replace_top5(order, extreme), order[[0, 6, 2, 8, 4]])
    np.testing.assert_array_equal(order, np.arange(30, 5, -1))


def test_screen_does_not_look_past_rank_twenty():
    order = np.arange(25)
    extreme = order < 19
    np.testing.assert_array_equal(replace_top5(order, extreme), [19, 1, 2, 3, 4])
    extreme[19] = True
    np.testing.assert_array_equal(replace_top5(order, extreme), order[:5])


def test_screen_does_not_replace_unflagged_slots():
    order = np.arange(20)
    np.testing.assert_array_equal(replace_top5(order, order >= 5), order[:5])
