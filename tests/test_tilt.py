from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.eval import tilt as tl
from core.eval.model_evaluation import EvaluationWindow, ScoredModel
from scripts.eval.evaluate_model import main
from core.labels.return_path import build_return_paths

DAYS = ["2022-12-29", "2022-12-30", "2023-01-03", "2023-01-04", "2023-01-05"]
T = DAYS[0]
WINDOW = EvaluationWindow("2024-10-08", "2024-10-09")


def bars() -> pd.DataFrame:
    # 第三行模拟公司行动改尺度；规范化开盘参考价仍为 100+i。
    return pd.DataFrame([
        {"date": day, "code": code, "open": 10.0 if i < 2 else 5.0,
         "close": 10.0 if i < 2 else 5.0, "nav": (100 + i) * scale,
         "is_suspended": 0, "is_tradable": 1}
        for code, scale in (("A", 1), ("B", 2)) for i, day in enumerate(DAYS)
    ])


def scores(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["date", "code", "score"]).astype(
        {"date": str, "code": str, "score": float})


def test_next_open_returns_match_label_r1_across_scale_and_suspension():
    d = bars()
    d.loc[d["code"].eq("A") & d["date"].eq(DAYS[2]), "is_suspended"] = 1
    got = tl.next_open_returns(d, DAYS, start=T, end=DAYS[-2], quote_end=DAYS[-1])
    ref = build_return_paths(d, DAYS, start=T, end=DAYS[-2], label_end=DAYS[-1], horizon=1)
    ref = ref.set_index(["date", "code"])["r_1"]
    got = got.set_index(["date", "code"])["r1"]
    common = got.index.intersection(ref.index)
    assert len(common) == 8
    pd.testing.assert_series_equal(got.reindex(common), ref.reindex(common),
                                   check_names=False, check_exact=False, rtol=0, atol=1e-12)
    assert got.notna().sum() == 4  # 末日 T+2 越界；A 停牌那日两侧相邻的 r1 都不可观测
    # 停牌日不是有效开盘：入场或出场落在该日的 T 日 r1 都缺失。
    assert np.isnan(got.loc[(DAYS[0], "A")]) and np.isnan(got.loc[(DAYS[1], "A")])
    assert np.isfinite(got.loc[(DAYS[2], "A")])


def test_target_row_topn_and_tilt_are_monotone_and_normalized():
    s = np.array([4.0, 3.0, 2.0, 1.0])
    top2 = tl._target_row(s, "breadth", 2)
    assert top2.tolist() == [0.5, 0.5, 0.0, 0.0]
    topn_all = tl._target_row(s, "breadth", 10)
    assert topn_all.sum() == pytest.approx(1.0) and (topn_all > 0).sum() == 4
    tilt = tl._target_row(s, "tilt", 0)
    assert tilt.tolist() == pytest.approx([0.75, 0.25, 0.0, 0.0])
    partial = tl._target_row(np.array([4.0, np.nan, 2.0, 1.0]), "tilt", 0)
    assert partial.tolist() == pytest.approx([1.0, 0.0, 0.0, 0.0])
    assert tl._target_row(np.array([np.nan, np.nan]), "breadth", 5).sum() == 0.0


def test_series_arithmetic_cost_and_renormalization():
    d0, d1 = T, DAYS[1]
    sc = scores([(d0, "A", 3), (d0, "B", 2), (d0, "C", 1),
                 (d1, "A", 1), (d1, "B", 2), (d1, "C", 3)])
    rt = pd.DataFrame({"date": [d0] * 3 + [d1] * 3,
                       "code": ["A", "B", "C"] * 2,
                       "r1": [0.10, 0.00, -0.20, 0.00, 0.05, 0.10]})
    s = tl.tilt_series(sc, rt, kind="breadth", top_n=2, ladder=1, buy_cost=0.0008, sell_cost=0.0013)
    assert s["days"] == 2 and s["dates"] == [d0, d1]
    np.testing.assert_allclose(s["gross"], [0.05, 0.075])
    np.testing.assert_allclose(s["active"], [0.05 - (-0.10 / 3), 0.075 - 0.05])
    np.testing.assert_allclose(s["turnover_buy"], [1.0, 0.5])
    np.testing.assert_allclose(s["turnover_sell"], [0.0, 0.5])
    np.testing.assert_allclose(s["cost"], [1.0 * 0.0008, 0.5 * 0.0008 + 0.5 * 0.0013])
    np.testing.assert_allclose(s["effective_n"], [2.0, 2.0])
    # 第三只股票当日不可观测时，权重在可观测部分重新归一，不影响满仓。
    assert s["missing_weight"].tolist() == [0.0, 0.0]


def test_day_is_dropped_when_more_than_half_the_weight_is_unobserved():
    sc = scores([(T, "A", 3), (T, "B", 2), (DAYS[1], "A", 3), (DAYS[1], "B", 2)])
    rt = pd.DataFrame({"date": [DAYS[1], DAYS[1]], "code": ["A", "B"], "r1": [0.02, 0.04]})
    s = tl.tilt_series(sc, rt, kind="breadth", top_n=2, ladder=1)
    assert s["dates"] == [DAYS[1]]


def test_ladder_uses_expanding_mean_and_keeps_the_first_day():
    sc = scores([(T, "A", 3), (T, "B", 1), (DAYS[1], "A", 1), (DAYS[1], "B", 3)])
    rt = pd.DataFrame({"date": [T, T, DAYS[1], DAYS[1]], "code": ["A", "B", "A", "B"],
                       "r1": [0.0, 0.1, 0.2, 0.0]})
    s = tl.tilt_series(sc, rt, kind="breadth", top_n=1, ladder=2)
    assert s["dates"] == [T, DAYS[1]]
    np.testing.assert_allclose(s["gross"], [0.0, 0.1])  # 次日为两日目标的各半仓
    # 首个受评日仍是建仓：从全现金一次买满；次日换到另一只时买卖各半个仓。
    np.testing.assert_allclose(s["turnover_buy"], [1.0, 0.5])
    np.testing.assert_allclose(s["turnover_sell"], [0.0, 0.5])


def test_topk_coverage_and_window_guards():
    sc = scores([(WINDOW.start, "000001", 1.0)])
    model = ScoredModel("topk", sc, {}, coverage="top-k")
    with pytest.raises(ValueError, match="全截面"):
        tl.evaluate_tilt(WINDOW, [model])
    full = ScoredModel("full", sc, {})
    with pytest.raises(ValueError, match="reps|blocks|ladder"):
        tl.evaluate_tilt(WINDOW, [full], reps=0)


def test_cli_checks_breadth_and_rejects_topk_before_reading_bars(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["tilt", "--scores", str(tmp_path / "absent.parquet"), "--breadth", "0"])
    assert "正整数" in capsys.readouterr().err
    path = tmp_path / "prod.parquet"
    pd.DataFrame({"date": [WINDOW.start] * 2, "code": ["000002", "000001"],
                  "rank": [1, 2], "prob": [0.91, 0.44]}).to_parquet(path, index=False)
    with pytest.raises(SystemExit):
        main(["tilt", "--scores", str(path), "--start", WINDOW.start, "--end", WINDOW.end])
    assert "TopK 截断" in capsys.readouterr().err


def test_block_bootstrap_is_deterministic_and_centered():
    x = np.linspace(-0.01, 0.02, 40)
    a = tl._block_boot(x, 10, 200, 42)
    b = tl._block_boot(x, 10, 200, 42)
    np.testing.assert_allclose(a, b)
    assert abs(a.mean() - x.mean()) < 0.002
