from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from core.eval import model_evaluation as ev
from core.eval._production_worker import readonly_sqlite
from core.eval.ruler import COST_RT, eval_causal_candidates
from scripts.eval.evaluate_model import main

WINDOW = ev.EvaluationWindow("2024-10-08", "2024-10-09")


def test_window_and_output_are_checked_before_inputs(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["ruler", "--scores", str(tmp_path / "absent.parquet"), "--end", "2025-01-01"])
    assert "OOS 不可重跑" in capsys.readouterr().err
    path = tmp_path / "old.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["ruler", "--scores", str(tmp_path / "absent.parquet"), "--out", str(path)])
    assert "尚不存在" in capsys.readouterr().err and path.read_text(encoding="utf-8") == "{}"
    with pytest.raises(ValueError, match="OOS 隔离目录"):
        ev.read_score_table(tmp_path / "oos" / "x.parquet", WINDOW)


def test_production_topk_uses_prob_and_cannot_drive_account(tmp_path):
    path = tmp_path / "prod.parquet"
    pd.DataFrame({"date": [WINDOW.start] * 2, "code": ["000002", "000001"],
                  "rank": [1, 2], "prob": [0.91, 0.44]}).to_parquet(path, index=False)
    m = ev.read_score_table(path, WINDOW)
    assert m.coverage == "top-k" and m.source["score_column"] == "prob"
    assert m.scores["code"].tolist() == ["000002", "000001"]
    assert m.scores["score"].tolist() == [0.91, 0.44]
    for kwargs in ({"score_column": "rank"}, {"coverage": "full"}):
        with pytest.raises(ValueError, match="名次"):
            ev.read_score_table(path, WINDOW, **kwargs)
    with pytest.raises(ValueError, match="不接受 TopK"):
        ev.evaluate_account(WINDOW, [m], production_root=tmp_path, max_positions=5,
                            buy_cost=.005, sell_cost=.005)
    with pytest.raises(ValueError, match="eligible"):
        ev.evaluate_ruler(WINDOW, [m])


def test_seed_date_predicates_and_duplicate_rejection(tmp_path):
    path = tmp_path / "research.parquet"
    one = date.fromisoformat(WINDOW.start)
    raw = pd.DataFrame({"date": [one, one, date(2025, 1, 2)], "code": ["000001"] * 3,
                        "seed": [7, 27, 7], "rank": [0.13, 0.42, 900.0]})
    raw.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="明确指定"):
        ev.read_score_table(path, WINDOW, score_column="rank")
    m = ev.read_score_table(path, WINDOW, score_column="rank", seed=27)
    assert m.scores.to_dict("records") == [{"date": WINDOW.start, "code": "000001", "score": 0.42}]
    assert m.source["seed"] == 27
    pd.concat([raw, raw]).to_parquet(path, index=False)
    with pytest.raises(ValueError, match="重复"):
        ev.read_score_table(path, WINDOW, score_column="rank", seed=7)
    raw.assign(rank=np.inf).to_parquet(path, index=False)
    with pytest.raises(ValueError, match="非有限"):
        ev.read_score_table(path, WINDOW, score_column="rank", seed=7)


def test_legacy_rulers_differ_on_short_days_and_pool_denominator(monkeypatch):
    # Label order is intentional: the first two stocks tie at the fifth position.
    code = [f"{i:06d}" for i in (2, 1, 3, 4, 5, 6, 7, 8, 9, 10)]
    labels = pd.DataFrame({"date": [WINDOW.start] * 7 + [WINDOW.end] * 3,
                           "code": code, "event_return": [.02, .20, .01, .02, .05, .04, .60, .10, .20, .40],
                           "hold_days": 7, "can_enter": 1, "event_observed": 1, "is_censored": 0})
    labels.loc[6, "is_censored"] = 1
    scores = labels.iloc[[1, 0, 2, 3, 4, 5, 6, 7]][ev.KEYS].assign(score=[0, 0, 1, 2, 3, 4, 99, 11])
    full = ev.ScoredModel("full", scores, {})
    monkeypatch.setattr(ev, "load_ruler", lambda *a, **k: labels)
    day_one_top = np.mean([.02, .01, .02, .05, .04])
    old62 = ev.evaluate_ruler(WINDOW, [full], reps=16)["models"]["full"]["metrics"]
    old82 = ev.evaluate_ruler(WINDOW, [full], full_pool=True, reps=16)["models"]["full"]["metrics"]
    assert old62["days"] == 2 and [q["q"] for q in old62["quintiles"]] == [1, 2, 3, 4]
    assert old62["top5_net"] == pytest.approx((day_one_top + .10) / 2 - COST_RT)
    assert old62["pool_net"] == pytest.approx((np.mean([.02, .20, .01, .02, .05, .04]) + .10) / 2 - COST_RT)
    assert old82["days"] == 1 and old82["n_top5"] == 5
    assert old82["top5_net"] == pytest.approx(day_one_top - COST_RT)
    assert old82["pool_net"] == pytest.approx((np.mean([.02, .20, .01, .02, .05, .04]) + np.mean([.10, .20, .40])) / 2 - COST_RT)
    assert old82 == eval_causal_candidates(labels, scores.rename(columns={"score": "rank"}), 16, full_pool=True)
    with pytest.raises(ValueError, match="没有凑满"):
        ev.evaluate_ruler(WINDOW, [ev.ScoredModel("short", scores.iloc[-1:], {})], full_pool=True, reps=4)


def test_account_dispatch_shares_protocol_and_removes_staging(tmp_path, monkeypatch):
    engine = tmp_path / "core" / "backtest" / "engine.py"
    engine.parent.mkdir(parents=True)
    engine.touch()
    model = tmp_path / "native.pkl"
    model.touch()
    scores = pd.DataFrame({"date": [WINDOW.start], "code": ["000001"], "score": [-1.2]})
    staged = []

    def run(command, **options):
        assert command[1] == "-I" and options["cwd"] == tmp_path
        request = json.loads(options["input"])
        assert request["model"] == str(model)
        assert (request["max_positions"], request["buy_cost"], request["sell_cost"]) == (5, .0008, .0013)
        assert "MLFS_DEBUG_RANK" not in options["env"]
        staged.append(Path(request["scores"][0]["table"]))
        pd.testing.assert_frame_equal(pd.read_parquet(staged[0]), scores)
        return SimpleNamespace(returncode=0, stdout='{"protocol": "production_account"}')

    monkeypatch.setenv("MLFS_DEBUG_RANK", "not-written")
    monkeypatch.setattr(ev.subprocess, "run", run)
    report = ev.evaluate_account(WINDOW, [ev.ScoredModel("research", scores, {})], production_root=tmp_path,
                                 production_model=Path("native.pkl"), max_positions=5,
                                 buy_cost=.0008, sell_cost=.0013)
    assert report["protocol"] == "production_account" and staged and not staged[0].exists()


def test_native_sqlite_is_readonly_even_for_attached_tables(tmp_path):
    main_db, meta_db = tmp_path / "main.db", tmp_path / "meta.db"
    for path in (main_db, meta_db):
        with closing(sqlite3.connect(path)) as conn:
            conn.execute("CREATE TABLE t (value integer)")
    with readonly_sqlite(), closing(sqlite3.connect(main_db)) as conn:
        conn.execute("ATTACH DATABASE ? AS meta", (str(meta_db),))
        assert conn.execute("SELECT * FROM meta.t").fetchall() == []
        for table in ("t", "meta.t"):
            with pytest.raises(sqlite3.OperationalError, match="readonly"):
                conn.execute(f"INSERT INTO {table} VALUES (1)")


def test_nonfinite_old_metrics_are_serialized_as_null():
    assert json.loads(ev.json_result({"none": np.nan, "inf": float("inf"), "value": -0.42})) == {
        "none": None, "inf": None, "value": -0.42,
    }
