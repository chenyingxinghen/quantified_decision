from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from core.eval.null import industry_ic_null
from core.labels.industry import industry_excess_return
from core.labels.market import market_playability
from scripts.models import common


class PredictabilityTests(unittest.TestCase):
    def test_market_uses_only_finite_event_outcomes(self):
        rows = pd.DataFrame({"date": ["a"] * 4 + ["b"], "energy_label": [.01, -.01, np.nan, np.inf, np.nan]})
        label = market_playability(rows, min_stocks=2)
        self.assertEqual(label.loc["a"], .5)
        self.assertTrue(pd.isna(label.loc["b"]))

    def test_industry_follows_market_calendar_and_compounds(self):
        dates = pd.Index(["a", "b", "c", "d"], name="date")
        market = pd.Series([0, .05, .02, 0], index=dates)
        full = pd.DataFrame({"date": dates, "industry": "A", "industry_return": [.01, .1, .2, .3]})
        missing = full[full["date"] != "c"].assign(industry="B")
        label = industry_excess_return(pd.concat([full, missing]), market, horizon=2).set_index(["date", "industry"])
        self.assertAlmostEqual(label.loc[("a", "A"), "label"], 1.1 * 1.2 - 1.05 * 1.02)
        self.assertNotIn(("a", "B"), label.index)

    def test_industry_null_uses_daily_ranks(self):
        rng = np.random.default_rng(7)
        pred = rng.normal(size=(80, 16))
        target = pred + .3 * rng.normal(size=pred.shape)
        value = np.mean([spearmanr(p, y).statistic for p, y in zip(pred, target)])
        for days in (1, 20):
            with self.subTest(block_days=days):
                result = industry_ic_null(pred, target, reps=500, block_days=days)
                self.assertAlmostEqual(result["real"], value)
                self.assertLess(result["p"], .01)
                reverse = industry_ic_null(pred, -target, reps=500, block_days=days)
                self.assertAlmostEqual(reverse["real"], -value)
                self.assertGreater(reverse["p"], .99)

    def test_stage_b_requires_current_code_inputs_and_every_check(self):
        inputs = {"panel": [100, 200]}
        checks = {item: {"status": "PASS"} for item in common.STAGE_B_ITEMS}
        report = {"stage": "B", "verdict": "PASS", "fingerprint": "raw", "code_hash": "code",
                  "inputs": inputs, "checks": checks}
        with patch.object(common, "stage_b_code_hash", return_value="code"), patch.object(common, "stage_b_inputs", return_value=inputs):
            for changes in ({"inputs": {}}, {"code_hash": "stale"}, {"checks": {"1": checks["1"]}},
                            {"checks": checks | {"1": {"status": "FAIL"}}}):
                with self.subTest(changes=changes), patch.object(Path, "read_text", return_value=json.dumps(report | changes)):
                    with self.assertRaises(SystemExit):
                        common.require_stage_b("raw")
            with patch.object(Path, "read_text", return_value=json.dumps(report)):
                common.require_stage_b("raw")

    def test_stage_b_binds_discovered_causal_batches_and_marks_missing_splits(self):
        with TemporaryDirectory() as temp:
            data_dir = Path(temp)
            labels_dir = data_dir / "labels"
            keypoint_dir = labels_dir / "keypoint_causal"
            keypoint_dir.mkdir(parents=True)
            prefix = "labels/keypoint_causal/keypoint_"
            with patch.multiple(common.cfg, DATA_DIR=data_dir, LABELS_DIR=labels_dir):
                no_batches = common.stage_b_inputs()
                self.assertIsNone(no_batches[f"{prefix}train_batch*.parquet"])
                self.assertIsNone(no_batches[f"{prefix}val_batch*.parquet"])
                train = keypoint_dir / "keypoint_train_batch00.parquet"
                val = keypoint_dir / "keypoint_val_batch00.parquet"
                train.write_bytes(b"metadata binding fixture")
                val.write_bytes(b"independent validation fixture")
                bound = common.stage_b_inputs()
                for path in (train, val):
                    stamp = path.stat()
                    self.assertEqual(bound[path.relative_to(data_dir).as_posix()], [stamp.st_size, stamp.st_mtime_ns])
                self.assertNotIn(f"{prefix}train_batch*.parquet", bound)
                self.assertNotIn(f"{prefix}val_batch*.parquet", bound)
                more = keypoint_dir / "keypoint_val_batch01.parquet"
                more.write_bytes(b"new batch fixture")
                added = common.stage_b_inputs()
                self.assertEqual(added.keys() - bound.keys(), {more.relative_to(data_dir).as_posix()})
                train.unlink()
                removed = common.stage_b_inputs()
                self.assertIsNone(removed[f"{prefix}train_batch*.parquet"])
                self.assertNotIn(train.relative_to(data_dir).as_posix(), removed)

    def test_training_rejects_stale_and_smoke_predictability_reports(self):
        fp = {"fingerprint_sha256": "raw"}
        binding = {"fingerprint": "raw", "code_hash": "code", "inputs": {"panel": [100, 200]}}
        report = {"stage": "C", "verdict": "PASS", "binding": binding}
        with patch.object(common, "stage_c_binding", return_value=binding):
            for changes in ({"stage": "B-smoke"}, {"verdict": "FAIL"}, {"binding": {}}):
                with self.subTest(changes=changes), patch.object(Path, "read_text", return_value=json.dumps(report | changes)):
                    with self.assertRaises(SystemExit):
                        common.require_stage_c("market", fp)
            with patch.object(Path, "read_text", return_value=json.dumps(report)):
                common.require_stage_c("market", fp)


if __name__ == "__main__":
    unittest.main()
