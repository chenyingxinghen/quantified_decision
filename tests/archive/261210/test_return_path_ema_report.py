from __future__ import annotations

import hashlib
import json
import shutil

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from core.eval import tilt
from core.eval.weighted_ic import alpha_for_width, daily_weighted_ic
from scripts.experiments import return_path_ema_report as report
from scripts.experiments.return_path_metrics import block_interval

KEY = ["date", "code"]
CODES = [f"{i:06d}" for i in range(1, 61)]
N_TEST = 32


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dump(path, payload):
    path.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")


def _manifest(directory):
    return json.loads((directory / "manifest.json").read_text(encoding="utf-8"))


def _keys(days):
    return pd.MultiIndex.from_product([days, CODES], names=KEY).to_frame(index=False)


def _scores(keys, score):
    return keys.assign(score=score, seed=np.int16(7), **{f"pred_r{h}": h / 100 for h in range(1, 8)})


def _archived_test(dates, raw_scores, truth):
    rho = []
    for _, rows in truth.assign(score=raw_scores["score"]).groupby("date"):
        ok = rows["r7"].notna()
        rho.append(spearmanr(rows.loc[ok, "score"], rows.loc[ok, "r7"]).statistic if ok.sum() >= 50 else np.nan)
    daily = pd.DataFrame({"ic_r7": rho}, index=pd.Index(dates, name="date"))
    for n in (5, 50):
        alpha = alpha_for_width(n, len(CODES))
        wic = daily_weighted_ic(raw_scores["date"], raw_scores["score"], truth["r1"], alpha)
        daily[f"wic{n}"] = wic.set_index("date")["ic"]
        series = tilt.tilt_series(raw_scores, truth[[*KEY, "r1"]], kind="breadth", top_n=n,
                                  ladder=5, buy_cost=0.0008, sell_cost=0.0013)
        for name, key in (("net_active", "active"), ("net", "gross")):
            daily[f"{name}{n}"] = pd.Series(series[key] - series["cost"], index=series["dates"])
    return daily.reset_index().assign(split="test")


def _test_bars(year, dates):
    t, k = np.arange(len(dates))[:, None], np.arange(1, len(CODES) + 1)[None, :]
    quote = 20 * np.exp((0.0004 * t + 0.000002 * t ** 2) * k)
    quote[10] = np.nan
    quote[16, :10] = np.nan
    keys = _keys(dates)
    bars = keys.assign(open=5., close=10., nav=2 * quote.ravel(), is_suspended=0, is_tradable=1)
    truth = keys.copy()
    for h, col in ((1, "r1"), (7, "r7")):
        values = np.full(quote.shape, np.nan)
        values[:-(1 + h)] = quote[(1 + h):] / quote[1:-h] - 1
        truth[col] = values.ravel()
    # Extra same-year dates must not be read; extra noncandidates must not enter the R1 baseline.
    extra = pd.DataFrame({"date": [f"{year}-10-01", *dates, f"{year}-12-31"], "code": "999999"})
    extra = extra.assign(open=1., close=1., nav=100 * 1.5 ** np.arange(len(extra)), is_suspended=0,
                         is_tradable=extra["date"].isin([f"{year}-10-01", f"{year}-12-31"]).astype(int))
    return pd.concat([bars, extra], ignore_index=True).iloc[::-1], truth


@pytest.fixture(scope="module")
def archive_template(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ema_report")
    root = tmp / "experiments" / "nn_diagnostics"
    clean = tmp / "clean"
    clean.mkdir()
    for year in (2021, 2022):
        folders = {p: root / p / f"wf{year}" for p in ("controls29", "ema30")}
        raw, ema = folders.values()
        for folder in folders.values():
            folder.mkdir(parents=True)
            (folder / "checkpoint.pt").write_bytes(folder.parent.name.encode())  # Not a model; hash only.
        dates = {split: pd.bdate_range(f"{year}-{start}", periods=n).strftime("%Y-%m-%d").tolist()
                 for split, start, n in (("fit", "01-18", 8), ("select", "08-17", 10), ("test", "10-25", N_TEST))}
        splits = {name: {"start": days[0], "end_and_quote_cap": days[-1], "warm": f"{year - 1}-12-02",
                         "days": len(days), "rows": len(days) * len(CODES)} for name, days in dates.items()}
        bars, truth = _test_bars(year, dates["test"])
        bars.to_parquet(clean / f"daily_{year}.parquet", index=False)
        select = _scores(_keys(dates["select"]), 1.)
        select.to_parquet(raw / "select.parquet", index=False)
        select.iloc[::-1].to_parquet(ema / "select.parquet", index=False)
        old_m, new_m = {}, {}
        for cell, shift in (("base7", 1), ("order27", 3)):
            old_p, new_p = {}, {}
            for tag, epoch in (("fixed", 8), ("best", 7 - shift)):
                tag_name = f"{cell}_{tag}"
                a, b = (np.tile(s * np.arange(1., 61.), (N_TEST, 1)) for s in (-1, 1))
                a[3:6] = np.roll(a[3:6], shift, axis=1)
                b[12:15] = np.roll(b[12:15], -shift, axis=1)
                if tag == "best":
                    b[:] = a  # The best-point diagnostic must not determine the fixed screen.
                raw_scores = _scores(truth[KEY], a.ravel())
                raw_scores.to_parquet(raw / f"{tag_name}.parquet", index=False)
                _scores(truth[KEY], b.ravel()).iloc[::-1].to_parquet(ema / f"{tag_name}.parquet", index=False)
                daily = _archived_test(dates["test"], raw_scores, truth)
                others = [pd.DataFrame({"date": dates[split], "split": split, "ic_r7": 0.}) for split in ("fit", "select")]
                pd.concat([*others, daily], ignore_index=True).iloc[::-1].to_parquet(raw / f"{tag_name}_daily.parquet", index=False)
                old_p[tag] = {"epoch": epoch, "updates": 138 * epoch}
                new_p[tag] = dict(old_p[tag])
                for path, prefix, point in ((raw, "", old_p[tag]), (ema, "ema_", new_p[tag])):
                    for key, sha_key, name in (("checkpoint", "checkpoint_sha256", "checkpoint.pt"),
                                               ("select_scores", "select_sha256", "select.parquet"),
                                               ("test_scores", "test_sha256", f"{tag_name}.parquet")):
                        point[prefix + key], point[prefix + sha_key] = name, _sha(path / name)
                daily_name = f"{tag_name}_daily.parquet"
                old_p[tag].update(daily_file=daily_name, daily_sha256=_sha(raw / daily_name))
                new_p[tag]["raw_replay"] = {split: {"rows": splits[split]["rows"], "max_abs_score_diff": 0.,
                                                     "max_abs_path_diff": 0.} for split in ("select", "test")}
            old_m[cell], new_m[cell] = {"checkpoints": old_p}, {"points": new_p}
        _dump(raw / "manifest.json", {"protocol": "s29_train_forward", "year": year, "splits": splits, "cells": old_m})
        _dump(ema / "manifest.json", {"protocol": "s30_same_trajectory_ema", "year": year, "splits": splits,
                                      "cells": new_m, "source_manifest_sha256": _sha(raw / "manifest.json"), "raw_verified": True})
    return tmp


@pytest.fixture
def archive(tmp_path, monkeypatch, archive_template):
    data = tmp_path / "data"
    shutil.copytree(archive_template, data)
    monkeypatch.setattr(report, "ROOT", tmp_path)
    monkeypatch.setattr(report.cfg, "CLEAN_DIR", data / "clean")
    return data / "experiments" / "nn_diagnostics", data / "clean"


def test_test_only_replay_pairing_and_cost_decomposition(archive, monkeypatch):
    root, clean = archive
    read_parquet = pd.read_parquet
    calls = []

    def filtered_read(path, **kwargs):
        if path.parent == clean:
            year = path.stem[-4:]
            span = _manifest(root / "controls29" / f"wf{year}")["splits"]["test"]
            assert path == clean / f"daily_{year}.parquet"
            assert set(kwargs["columns"]) == {*KEY, "open", "close", "nav", "is_suspended", "is_tradable"}
            assert kwargs["filters"] == [("date", ">=", span["start"]), ("date", "<=", span["end_and_quote_cap"])]
            calls.append(year)
        return read_parquet(path, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", filtered_read)
    result = report.run()
    json.dumps(result, allow_nan=False)
    assert calls == ["2021", "2022"]
    assert result["bootstrap"] == {"block_days": 10, "reps": 2000, "seed": 42}
    assert result["metric_units"]["cost5"] == result["metric_units"]["net_active5"] == "pp/day"
    assert result["metric_units"]["wic5"] == result["metric_units"]["ic_r7"] == "unitless"
    assert result["fixed_gate"]["passed"]
    assert result["fixed_gate"]["recommendation"] == "retest_only"
    assert not result["fixed_gate"]["production_evidence"]
    for year, fold in result["folds"].items():
        dates = fold["test_dates"]
        assert len(dates) == N_TEST
        assert fold["test_return_coverage"]["r1"]["n_rows"] == len(dates) * len(CODES)
        for cell in ("base7", "order27"):
            points = fold["cells"][cell]["points"]
            fixed = points["fixed"]
            assert (fixed["epoch"], fixed["updates"]) == (8, 1104)
            assert points["best"]["epoch"] == {"base7": 6, "order27": 4}[cell]
            assert points["best"]["ema_minus_raw"]["net_active5"]["mean"] == 0
            assert fixed["raw"]["ic_r7"]["missing_dates"][-8:] == dates[-8:]
            assert fixed["raw"]["wic5"]["missing_dates"][-2:] == dates[-2:]
            assert dates[8] in fixed["raw"]["wic5"]["missing_dates"]
            ref = read_parquet(root / "controls29" / year / f"{cell}_fixed_daily.parquet")
            reference = ref.loc[ref["split"].eq("test")]
            assert fixed["raw"]["net_active5"]["mean"] == pytest.approx(100 * reference["net_active5"].mean())
            assert fixed["raw"]["wic50"]["mean"] == pytest.approx(reference["wic50"].mean())
            for n in (5, 50):
                pair = fixed["ema_minus_raw"]
                def delta(name):
                    return np.asarray(pair[f"{name}{n}"]["daily"], dtype=float)
                np.testing.assert_allclose(delta("net_active"), delta("active") - delta("cost"), atol=1e-13)
                np.testing.assert_allclose(delta("cost"), 100 * (0.0008 * delta("turnover_buy") +
                                                                 0.0013 * delta("turnover_sell")), atol=1e-13)
                assert pair[f"net_active{n}"]["ci95"] == pytest.approx(block_interval([delta("net_active")]))
            assert fixed["ema_minus_raw"]["cost5"]["mean"] != 0
        for arm in ("raw", "ema"):
            assert fold["fixed_full_section_spearman"][arm]["n_valid"] == len(dates)
        assert fold["equal_order_ema_minus_raw"]["fixed"]["net_active5"]["daily"][-2:] == [None, None]


def test_average_two_orders_on_the_same_day_before_resampling():
    dates = pd.bdate_range("2022-10-03", periods=29).strftime("%Y-%m-%d")
    a = np.arange(len(dates), dtype=float)
    b = (a ** 2) / 3
    a[[1, -1]] = np.nan
    b[[10, 11]] = np.nan
    frames = [pd.DataFrame({"net_active5": x}, index=dates) for x in (a, b)]
    stats = report._stats(report._equal_order(*frames)["net_active5"], paired=True)
    expected = (a + b) / 2
    assert stats["missing_dates"] == dates[[1, 10, 11, -1]].tolist()
    assert stats["mean"] == pytest.approx(np.nanmean(expected))
    assert stats["mean"] != pytest.approx((np.nanmean(a) + np.nanmean(b)) / 2)
    assert stats["ci95"] == pytest.approx(block_interval([expected]))
    assert stats["ci95"] != pytest.approx(block_interval([expected[np.isfinite(expected)]]))
    with pytest.raises(ValueError, match="配对日轴"):
        report._equal_order(frames[0], frames[1].iloc[::-1])


def test_fixed_gate_cannot_be_carried_by_one_order():
    folds = {}
    for name, net in (("wf2021", 0.1), ("wf2022", 0.3)):
        folds[name] = {"equal_order_ema_minus_raw": {"fixed": {"net_active5": {"mean": net}, "wic5": {"mean": 0}}},
                       "cells": {cell: {"points": {"fixed": {"ema_minus_raw": {"net_active5": {"mean": m}}}}}
                                 for cell, m in (("base7", net * 2), ("order27", 0.))}}
    gate = report._fixed_gate(folds)
    assert all(f["passed"] for f in gate["by_fold"].values())
    assert gate["equal_fold_by_order"]["base7"]["delta_net_active5"] == pytest.approx(0.4)
    assert not gate["equal_fold_by_order"]["order27"]["passed"]
    assert not gate["passed"] and gate["recommendation"] == "do_not_advance"


@pytest.mark.parametrize(("fault", "message"), [
    ("source", "source_manifest_sha256"), ("replay", "raw_replay/test"), ("rows", "raw_replay/select"),
    ("epoch", "epoch/updates"), ("select_digest", "select_scores.*SHA-256"),
    ("daily_recomputed", "raw 复评未复现.*net_active5"), ("oos", "不得使用 OOS"),
])
def test_raw_failure_in_second_fold_blocks_all_ema_reads(archive, monkeypatch, fault, message):
    root, _ = archive
    raw_dir, ema_dir = root / "controls29" / "wf2022", root / "ema30" / "wf2022"
    source, ema = _manifest(raw_dir), _manifest(ema_dir)
    raw_point = source["cells"]["order27"]["checkpoints"]["best"]
    ema_point = ema["cells"]["order27"]["points"]["best"]
    if fault == "source":
        ema["source_manifest_sha256"] = "0" * 64
    elif fault == "replay":
        ema_point["raw_replay"]["test"]["max_abs_path_diff"] = 1e-30
    elif fault == "rows":
        ema_point["raw_replay"]["select"]["rows"] -= 1
    elif fault == "epoch":
        ema_point.update(epoch=8, updates=1104)
    elif fault == "select_digest":
        (raw_dir / raw_point["select_scores"]).write_bytes(b"tampered")
    elif fault == "daily_recomputed":
        daily_path = raw_dir / raw_point["daily_file"]
        daily = pd.read_parquet(daily_path)
        daily["net_active5"] += 1e-5
        daily.to_parquet(daily_path, index=False)
        raw_point["daily_sha256"] = _sha(daily_path)
    elif fault == "oos":
        raw_point["checkpoint"] = "oos/checkpoint.pt"
    if fault in ("daily_recomputed", "oos"):
        _dump(raw_dir / "manifest.json", source)
        ema["source_manifest_sha256"] = _sha(raw_dir / "manifest.json")
    _dump(ema_dir / "manifest.json", ema)

    def raw_only(path):
        assert path.is_relative_to(root / "controls29"), f"EMA opened before raw gate: {path}"
        return _sha(path)

    monkeypatch.setattr(report, "sha256", raw_only)
    with pytest.raises(ValueError, match=message):
        report.run()


@pytest.mark.parametrize(("fault", "message"), [
    ("ema_select_scores", r"\(date, code\) 键"), ("ema_test_scores", r"\(date, code\) 键"),
    ("ema_checkpoint", "ema_checkpoint.*SHA-256"),
])
def test_ema_scores_require_matching_candidates_and_verified_bytes(archive, fault, message):
    root, _ = archive
    fold = root / "ema30" / "wf2021"
    manifest = _manifest(fold)
    point = manifest["cells"]["base7"]["points"]["fixed"]
    path = fold / point[fault]
    if fault == "ema_checkpoint":
        path.write_bytes(b"changed checkpoint")
    else:
        frame = pd.read_parquet(path)
        frame.loc[frame.index[0], "code"] = "999999"
        frame.to_parquet(path, index=False)
        point[fault.replace("_scores", "_sha256")] = _sha(path)
        _dump(fold / "manifest.json", manifest)
    with pytest.raises(ValueError, match=message):
        report.run()


def test_cli_default_read_only_and_save_is_exclusive(archive, monkeypatch, capsys):
    root, _ = archive
    result = {"folds": {"wf2021": {}, "wf2022": {}}}
    monkeypatch.setattr(report, "run", lambda: result)
    report.main([])
    assert json.loads(capsys.readouterr().out) == result
    dest = root / "ema30" / "summary.json"
    assert not dest.exists()
    report.main(["--save-result"])
    assert json.loads(dest.read_text(encoding="utf-8")) == result
    monkeypatch.setattr(report, "run", lambda: pytest.fail("must reject an existing result before reading inputs"))
    with pytest.raises(FileExistsError, match="拒绝覆盖"):
        report.main(["--save-result"])
    assert json.loads(dest.read_text(encoding="utf-8")) == result
