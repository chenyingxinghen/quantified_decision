import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from scripts.experiments import return_path_controls_report as report
from scripts.experiments.return_path_metrics import block_interval


N_DAYS = 30
LEVELS = {"base7": 9, "base27": 4, "init27": 11, "order27": 8, "pairs27": 6, "rank7": 3, "rank27": 2,
          "continuous_equal7": 0, "continuous_equal27": 1, "continuous_gain7": 3, "continuous_gain27": 5,
          "binned_equal7": 6, "binned_equal27": 2}
HASH_FIELDS = {"checkpoint": "checkpoint_sha256", "daily_file": "daily_sha256",
               "select_scores": "select_sha256", "test_scores": "test_sha256"}


def _days(year, split):
    start = {"fit": "01-20", "select": "08-17", "test": "10-27"}[split]
    return pd.bdate_range(f"{year}-{start}", periods=N_DAYS).strftime("%Y-%m-%d").tolist()


def _daily(year, level, *, best=False):
    frames = []
    for split, change in (("fit", 0.01), ("select", 0.02), ("test", -0.03)):
        ic = level / 100 + (change if best else 0) - (0.11 if year == 2022 and level == 9 else 0)
        frame = pd.DataFrame({"split": split, "date": _days(year, split), "ic_r7": ic})
        frame.loc[N_DAYS - 1, "ic_r7"] = np.nan
        if split == "test":
            frame = frame.assign(wic5=level / 200, net_active5=level * np.arange(1, N_DAYS + 1) / 10_000,
                                 net5=level / 1_000, wic50=-level / 400, net_active50=-level / 5_000,
                                 net50=level / 500)
            frame.loc[N_DAYS - 1, "net_active5"] = np.nan
            if level in (9, 4):
                frame.loc[{9: 7, 4: 13}[level], "net_active5"] = np.nan
        frames.append(frame)
    return pd.concat(frames, ignore_index=True).iloc[::-1]


def _score_vectors():
    base = np.arange(60.0, 0.0, -1)
    base[[4, 49]] = base[[5, 50]]  # ties exactly at the two cutoffs, resolved by lower code
    other = base.copy()
    other[[5, 50]] += 1
    other[14:35] = other[14:35][::-1]  # changes the full-section rank correlation
    return base, other


def _scores(year, seed, *, change_tail=False):
    base, other = _score_vectors()
    values = np.tile(base, (N_DAYS, 1))
    if change_tail:
        values[-1] = other
    scores = pd.DataFrame({"date": np.repeat(_days(year, "test"), len(base)),
                           "code": [f"{i:06d}" for i in range(1, len(base) + 1)] * N_DAYS,
                           "score": values.ravel(), "seed": seed})
    return scores.assign(**{f"pred_r{i}": 0.0 for i in range(1, 8)}).iloc[::-1]


def _reference(point, field, path):
    point[field] = path.name
    point[HASH_FIELDS[field]] = hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def archive(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "ROOT", tmp_path)
    root = tmp_path / "data" / "experiments" / "nn_diagnostics" / "controls29"
    for year in (2021, 2022):
        fold = root / f"wf{year}"
        fold.mkdir(parents=True)
        weights, select = fold / "checkpoint.pt", fold / "select.archive"
        weights.write_bytes(b"not a serialized model")
        select.write_bytes(b"verified for provenance; not used to select a point")
        _scores(year, 7).to_parquet(fold / "test7.parquet", index=False)
        _scores(year, 27, change_tail=True).to_parquet(fold / "test27.parquet", index=False)
        _scores(year, 27).to_parquet(fold / "test27_same.parquet", index=False)
        cells = {}
        for cell, level in LEVELS.items():
            daily = fold / f"{cell}_fixed.parquet"
            _daily(year, level).to_parquet(daily, index=False)
            fixed = {"epoch": 8, "updates": 1104}
            _reference(fixed, "checkpoint", weights)
            _reference(fixed, "daily_file", daily)
            _reference(fixed, "select_scores", select)
            test_name = ("test27.parquet" if cell in ("base27", "init27") else
                         "test27_same.parquet" if cell.endswith("27") else "test7.parquet")
            _reference(fixed, "test_scores", fold / test_name)
            best = fixed.copy()
            if cell == "base7":
                best_daily = fold / "base7_best.parquet"
                _daily(year, level, best=True).to_parquet(best_daily, index=False)
                _reference(best, "daily_file", best_daily)
                best.update(epoch=6, updates=828)
            cells[cell] = {"config": {"cell": cell}, "curve": [], "gradients": {"cos": float("nan")},
                           "checkpoints": {"fixed": fixed, "best": best}}
        (fold / "manifest.json").write_text(json.dumps({"year": year, "cells": cells}), encoding="utf-8")
    return root


def _mean(pair, split="test", metric="ic_r7"):
    return pair["splits"][split][metric]["mean"]


def test_fold_means_units_paired_gaps_and_bootstrap(archive):
    result = report.run()
    json.dumps(result, allow_nan=False)
    assert list(result["folds"]) == ["wf2021", "wf2022"]
    assert result["bootstrap"] == {"block_days": 10, "reps": 2_000, "seed": 42}
    assert result["metric_units"]["net_active5"] == result["metric_units"]["net50"] == "pp/day"
    assert result["metric_units"]["ic_r7"] == result["metric_units"]["wic5"] == "unitless"
    fold = result["folds"]["wf2021"]
    dates = _days(2021, "test")
    assert fold["dates"]["test"] == dates
    cell = fold["cells"]["base7"]
    assert cell["gradients"]["cos"] is None
    assert cell["checkpoints"]["best"]["epoch"] == 6
    means = cell["checkpoints"]["fixed"]["splits"]["test"]
    assert means["ic_r7"]["mean"] == pytest.approx(0.09)
    assert means["ic_r7"]["missing_dates"] == dates[-1:]
    assert means["wic5"]["mean"] == pytest.approx(0.045)
    assert means["net5"]["mean"] == pytest.approx(0.9)
    assert means["net_active50"]["mean"] == pytest.approx(-0.18)
    assert means["net50"]["mean"] == pytest.approx(1.8)

    fixed = fold["paired"]["fixed"]["seed_gap"]
    second = result["folds"]["wf2022"]["paired"]["fixed"]["seed_gap"]
    assert fixed["lhs"] == {"cell": "base7", "point": "fixed"}
    assert fixed["rhs"] == {"cell": "base27", "point": "fixed"}
    for split in ("fit", "select", "test"):
        assert _mean(fixed, split) == pytest.approx(0.05)
        assert _mean(second, split) == pytest.approx(-0.06)
    paired = fixed["splits"]["test"]["net_active5"]
    delta = 0.05 * np.arange(1, N_DAYS + 1)
    delta[[7, 13, -1]] = np.nan
    assert (paired["n_days"], paired["n_valid"], paired["n_missing"]) == (N_DAYS, N_DAYS - 3, 3)
    assert paired["missing_dates"] == [dates[7], dates[13], dates[-1]]
    assert paired["mean"] == pytest.approx(np.nanmean(delta))
    assert paired["ci95"] == pytest.approx(block_interval([delta]))
    assert paired["ci95"] != pytest.approx(block_interval([delta[np.isfinite(delta)]]))


def test_contrast_matrix_and_full_section_score_agreement(archive):
    fold = report.run()["folds"]["wf2021"]
    pairs = fold["paired"]
    assert set(pairs["best_minus_fixed"]) == set(LEVELS)
    assert _mean(pairs["best_minus_fixed"]["base7"], "select") == pytest.approx(0.02)
    assert _mean(pairs["best_minus_fixed"]["base7"]) == pytest.approx(-0.03)
    assert _mean(pairs["best_minus_fixed"]["rank27"]) == 0
    expected_seed_pairs = {"joint_minus_rank": {"7": 0.06, "27": 0.02}}
    for mode in ("fixed", "best"):
        paired = pairs[mode]
        best = mode == "best"
        assert _mean(paired["seed_gap"]) == pytest.approx(0.02 if best else 0.05)
        assert {c: _mean(v) for c, v in paired["rng_vs_base7"].items()} == pytest.approx(
            {"init27": 0.05 if best else 0.02, "order27": 0.02 if best else -0.01,
             "pairs27": 0.0 if best else -0.03})
        assert {s: _mean(v) for s, v in paired["joint_minus_rank"].items()} == pytest.approx(
            {**expected_seed_pairs["joint_minus_rank"], "7": 0.03 if best else 0.06})
        for s, bin_equal, bin_gain, cont_weight, bin_weight in (("7", 0.06, 0.03 if best else 0.06, 0.03,
                                                               0.0 if best else 0.03),
                                                              ("27", 0.01, -0.01, 0.04, 0.02)):
            assert {k: _mean(v) for k, v in paired["binning_effect"][s].items()} == pytest.approx(
                {"equal": bin_equal, "gain": bin_gain})
            assert {k: _mean(v) for k, v in paired["weighting_effect"][s].items()} == pytest.approx(
                {"continuous": cont_weight, "binned": bin_weight})

    agreement = fold["fixed_score_agreement"]
    assert set(agreement) == {"base27", "init27", "order27", "pairs27"}
    for arm in ("base27", "init27"):
        assert agreement[arm]["spearman"]["n_valid"] == N_DAYS  # includes immature final IC day
        expected_rho = (N_DAYS - 1 + spearmanr(*_score_vectors()).statistic) / N_DAYS
        assert agreement[arm]["spearman"]["mean"] == pytest.approx(expected_rho)
        assert agreement[arm]["top5_overlap"]["mean"] == pytest.approx((N_DAYS - 1 + 4 / 5) / N_DAYS)
        assert agreement[arm]["top50_overlap"]["mean"] == pytest.approx((N_DAYS - 1 + 49 / 50) / N_DAYS)
    assert agreement["order27"]["top5_overlap"]["mean"] == 1


@pytest.mark.parametrize(("fault", "error"), [
    ("matrix", "13 格"), ("path", "折内相对路径"), ("digest", "select_scores SHA-256"),
    ("daily_axis", "select 逐日轴不一致"), ("score_axis", r"\(date, code\) 轴不一致"),
])
def test_rejects_invalid_archive(archive, monkeypatch, fault, error):
    fold = archive / "wf2021"
    manifest = fold / "manifest.json"
    body = json.loads(manifest.read_text(encoding="utf-8"))
    # Target a best checkpoint not used by the fixed-score agreement.
    point = body["cells"]["rank27"]["checkpoints"]["best"]
    if fault == "matrix":
        del body["cells"]["rank27"]
    elif fault == "path":
        point["checkpoint"] = "../wf2022/checkpoint.pt"
    elif fault == "digest":
        point["select_sha256"] = "0" * 64
    elif fault == "daily_axis":
        daily = pd.read_parquet(fold / point["daily_file"])
        daily.loc[daily["date"].eq(_days(2021, "select")[0]), "date"] = "2021-08-16"
        new_file = fold / "bad_daily.parquet"
        daily.to_parquet(new_file, index=False)
        _reference(point, "daily_file", new_file)
    elif fault == "score_axis":
        scores = pd.read_parquet(fold / point["test_scores"])
        scores.loc[scores.index[0], "code"] = "999999"  # same dates and counts, different candidate
        new_file = fold / "bad_scores.parquet"
        scores.to_parquet(new_file, index=False)
        _reference(point, "test_scores", new_file)
    manifest.write_text(json.dumps(body), encoding="utf-8")
    if fault in ("matrix", "path", "digest"):
        def unexpected_read(*args, **kwargs):
            pytest.fail("Parquet must not be read before manifest/file validation")

        monkeypatch.setattr(pd, "read_parquet", unexpected_read)
    with pytest.raises(ValueError, match=error):
        report.run()


def test_cli_print_and_exclusive_save(archive, monkeypatch, capsys):
    result = {"folds": {"wf2021": {}}}
    monkeypatch.setattr(report, "run", lambda: result)
    report.main([])
    assert json.loads(capsys.readouterr().out) == result
    dst = archive / "summary.json"
    assert not dst.exists()
    report.main(["--save-result"])
    assert json.loads(dst.read_text(encoding="utf-8")) == result
    with pytest.raises(FileExistsError, match="拒绝覆盖"):
        report.main(["--save-result"])
    assert json.loads(dst.read_text(encoding="utf-8")) == result
