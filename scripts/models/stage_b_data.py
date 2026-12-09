from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from config import labels as lb
from config import pipeline as cfg
from core.data.calendar import development_label_end, trading_calendar
from core.data.industry import OTHER, UNCLASSIFIED, load_industry_map
from core.data.io import ro_connect
from core.data.panels import STAGE_REUSED_COLS, load_industry_panel, load_market_panel, rank_events, rank_pool_columns
from core.features.forward import forward_returns
from core.features.rolling import min_periods, nav_from_pctchg, rolling_beta
from core.features.scaling import check_scale_invariance
from core.features.timeseries import STAGE_TS_FEATURES, stage_ts_features
from core.labels.energy import monotonicity_check
from core.labels.market import market_playability
from scripts.models.common import DEV_YEARS, date_masks
from scripts.panels import build_industry_panel as industry
from scripts.panels import build_market_panel as market


def fingerprints(fp: dict) -> dict:
    raw = fp["databases"]
    clean = json.loads((cfg.META_DIR / "manifest_clean.json").read_text(encoding="utf-8"))
    errors = [f"{db}.{table}" for db, info in raw.items() for table, data in info["tables"].items()
              if not {"row_count", "max_date"} <= data.keys()]
    recorded = clean["fingerprint_sha256"]
    complete = (clean.get("source_end") == cfg.SPLIT["val_end"]
                and set(clean.get("years_built", ())) == set(map(str, DEV_YEARS)))
    labels = json.loads((cfg.META_DIR / "manifest_labels_v2.json").read_text(encoding="utf-8"))
    same_label_source = labels.get("clean_fingerprint") == recorded
    return {"ok": not errors and recorded == fp["fingerprint_sha256"] and complete and same_label_source,
            "raw": raw, "clean_fingerprint": recorded, "labels_clean_fingerprint": labels.get("clean_fingerprint"),
            "clean_development_coverage": complete, "missing_fields": errors}


def readonly() -> dict:
    result = {}
    for key, path in cfg.DB_PATHS.items():
        peer = cfg.TORCH_PYTHON.parents[2] / "database" / path.name
        shared_main = path.samefile(peer)
        before = path.stat()
        with path.open("rb") as raw:
            header = raw.read(100)
        with closing(ro_connect(key)) as con:
            query_only = con.execute("PRAGMA query_only").fetchone()[0] == 1
            # 无旁文件时 immutable 模式下 PRAGMA 不反映 WAL；直接读 SQLite 头字节。
            wal = header[18:20] == b"\x02\x02"
            con.execute("SELECT count(*) FROM sqlite_schema").fetchone()
        after = path.stat()
        sidecars = {}
        for suffix in ("-wal", "-shm"):
            own, other = Path(f"{path}{suffix}"), Path(f"{peer}{suffix}")
            present = own.exists(), other.exists()
            sidecars[suffix] = {"research": own.stat().st_size if present[0] else None,
                                "writer": other.stat().st_size if present[1] else None,
                                "shared": all(present) and own.samefile(other)}
        unchanged = (before.st_mtime_ns, before.st_size) == (after.st_mtime_ns, after.st_size)
        result[key] = {"ok": shared_main and query_only and wal and unchanged
                       and not any(s["shared"] for s in sidecars.values()),
                       "shared_main": shared_main, "query_only": query_only,
                       "wal_mode": wal, "main_unchanged": unchanged, "sidecars": sidecars}
    return {"ok": all(r["ok"] for r in result.values()), "databases": result}


def asof(finance: bool) -> dict:
    cols = ([f"fin_{k}_date_{t}" for t in cfg.FINANCE_TABLES for k in ("pub", "stat")]
            if finance else ["ind_asof_date", "industry_name"])
    ahead, mismatch, checked = 0, 0, 0
    examples = []
    with closing(ro_connect("finance" if finance else "meta")) as con:
        for year in DEV_YEARS:
            d = pd.read_parquet(cfg.CLEAN_DIR / f"daily_{year}.parquet", columns=["date", "code", *cols])
            for col in cols[::2]:
                ahead += int((d[col].notna() & (d[col] > d["date"])).sum())
            sample = d.sample(n=min(64, len(d)), random_state=7)
            for row in sample.itertuples(index=False, name=None):
                date, code, *cached = row
                if finance:
                    expected = []
                    for table in cfg.FINANCE_TABLES:
                        match = con.execute(
                            f"SELECT pub_date, stat_date FROM {table} WHERE code=? AND pub_date<=? "
                            "AND date(pub_date) IS NOT NULL AND date(stat_date) IS NOT NULL "
                            "ORDER BY stat_date DESC, pub_date ASC LIMIT 1", (code, date)).fetchone()
                        expected.extend(match or (None, None))
                else:
                    expected = con.execute(
                        "SELECT update_date, industry FROM stock_industry WHERE code=? AND update_date<=? "
                        "ORDER BY update_date DESC LIMIT 1", (code, date)).fetchone() or (None, None)
                actual = [None if pd.isna(x) else x for x in cached]
                if actual != list(expected):
                    mismatch += 1
                    if len(examples) < 5:
                        examples.append({"date": date, "code": code, "actual": actual, "expected": expected})
                checked += 1
        unmapped = []
        categories = None
        if not finance:
            mapping = load_industry_map()
            raw = con.execute("SELECT DISTINCT industry FROM stock_industry WHERE update_date<=?",
                              (cfg.SPLIT["val_end"],)).fetchall()
            unmapped = sorted({name for (name,) in raw if name and name not in mapping})
            categories = len(set(mapping.values()) - {UNCLASSIFIED, OTHER})
            # 粒度正确性：除「其他/未分类」外，每个组必须只对应一个原生行业名，
            # 禁止把不同类合并（合并会让组内异质性淹没截面信号）
            origin: dict[str, set[str]] = {}
            for raw, grp in mapping.items():
                if grp in (UNCLASSIFIED, OTHER) or not isinstance(raw, str):
                    continue
                origin.setdefault(grp, set()).add(raw)
            merged = {k: sorted(v) for k, v in origin.items() if len(v) > 1}
    expected = cfg.INDUSTRY_CATEGORIES[cfg.INDUSTRY_SCHEME]
    ok_taxonomy = True if finance else (not merged and categories == expected)
    return {"ok": checked > 0 and not (ahead or mismatch or unmapped) and ok_taxonomy,
            "sampled_keys": checked, "future_rows": ahead, "source_mismatches": mismatch,
            "examples": examples, "unmapped_industries": unmapped, "mapped_categories": categories, "expected_categories": expected,
            "groups_merging_multiple_industries": merged if not finance else {}}


def suspension() -> dict:
    d = pd.read_parquet(cfg.CLEAN_DIR / "daily_2023.parquet",
                        columns=["date", "code", "nav", "pctChg", "is_suspended"])
    d = d.sort_values(["code", "date"])
    ratios = d["nav"] / d.groupby("code")["nav"].shift() - 1
    suspended = d["is_suspended"].astype(bool) & ratios.notna()
    err = float(ratios[suspended].abs().max())
    sample = pd.DataFrame({"code": ["A"] * 3, "pctChg": [1.0, -80.7, 2.0],
                           "is_suspended": [False, True, False]})
    np.testing.assert_allclose(nav_from_pctchg(sample), [1.01, 1.01, 1.0302])
    assert [min_periods(w) for w in (20, 60, 120, 250)] == [16, 48, 96, 200]
    legacy = importlib.import_module("scripts.pipeline.32_build_labels_v2")
    rng = np.random.default_rng(7)
    g = pd.DataFrame({"pctChg": np.nan, "mkt_ret_ew": rng.normal(0, .02, 60),
                      "block_ret": rng.normal(0, .02, 60), "is_new": False, "is_outlier": False,
                      "is_suspended": True})
    estimates = legacy._rolling_beta_joint(g)
    fitted_on_suspensions = any(np.isfinite(b[-1]) for b in estimates)
    nav = 1 + np.arange(45) * .01
    quotes = pd.DataFrame({"date": pd.bdate_range("2023-01-02", periods=len(nav)), "code": "A",
                           "nav": nav, "high": nav * 1.01, "low": nav * .99, "close": nav,
                           "is_suspended": False})
    quotes.loc[30:, "is_suspended"] = True
    rolling = stage_ts_features(quotes)
    assert rolling.loc[30:, ["boll_width", "rsi14", "kdj_k", "kdj_d", "kdj_j"]].isna().all().all()
    assert rolling.loc[29, ["boll_width", "rsi14", "kdj_k"]].notna().all()
    return {"ok": bool(suspended.any()) and err < 1e-9 and not fitted_on_suspensions,
            "suspended_nav_rows": int(suspended.sum()), "nav_max_error": err,
            "nav_moved_on_suspensions": int((suspended & (ratios.abs() >= 1e-9)).sum()),
            "v2_beta_fits_all_suspended_window": fitted_on_suspensions}


def stage_source() -> pd.DataFrame:
    cols = ["date", "code", "nav", "high", "low", "close", "is_suspended"]
    data = pd.concat([pd.read_parquet(cfg.CLEAN_DIR / f"daily_{year}.parquet", columns=cols)
                      for year in (2022, 2023)], ignore_index=True)
    return data[data["code"].isin(sorted(data["code"].unique())[:40])]


def scale() -> dict:
    factor = float(np.random.default_rng(7).uniform(2, 10))
    stage_err = check_scale_invariance(stage_source(), STAGE_TS_FEATURES, stage_ts_features, factor=factor)
    cached = {}
    for tag in ("", "_b", "_ij", "_k", "_rest"):
        name = f"manifest_features{tag}"
        m = json.loads((cfg.META_DIR / f"{name}.json").read_text(encoding="utf-8"))
        cached[name] = m.get("scale_invariant_max_rel", m.get("scale_invariant", False))
    a_prime = json.loads((cfg.META_DIR / "features_manifest.json").read_text(encoding="utf-8"))
    cached["A′"] = max(a_prime["layers"]["A_prime"]["scale_invariant_check"].values())
    assert all(x is True or (type(x) is float and x < 1e-8) for x in cached.values())
    return {"scale": factor, "stage": stage_err, "reused_family_manifests": cached}


def causality() -> dict:
    end, cut = "2024-12-31", "2023-06-30"
    checked = {}

    def compare(name, a, b, keys, cols):
        a = a[[*keys, *cols]].sort_values(keys).reset_index(drop=True)
        b = b[[*keys, *cols]].sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(a[keys], b[keys])
        checked[name] = [c for c in cols if not np.allclose(a[c], b[c], rtol=1e-10, atol=1e-10, equal_nan=True)]

    d = stage_source()
    a = stage_ts_features(d)
    compare("stage", a[a["date"] <= cut], stage_ts_features(d[d["date"] <= cut]),
            ["date", "code"], STAGE_TS_FEATURES)
    stored = pd.read_parquet(cfg.SAMPLES_DIR / "stage_panel_2023.parquet", columns=["date", "code", *STAGE_TS_FEATURES],
                             filters=[("code", "in", d["code"].unique().tolist())])
    compare("stage_cache", a[a["date"].str.startswith("2023")], stored, ["date", "code"], STAGE_TS_FEATURES)
    m = pd.read_parquet(cfg.CLEAN_DIR / "market_daily.parquet", columns=market.SRC_COLS,
                        filters=[("date", "<=", end)]).sort_values("date")
    prem = market._limitup_premium(list(DEV_YEARS))
    # 个股层聚合列（分化度/宽度/集中度）逐日截面计算，无跨日滚动；这里按日期对齐传入，
    # 滚动列的因果性由截断 m 的对照验证（因子层的无前视见 tests/test_factors.py）。
    xs = market._cross_section(list(DEV_YEARS))
    a = market.market_features(m, prem, xs)
    compare("market", a[a["date"] <= cut],
            market.market_features(m[m["date"] <= cut], prem.loc[:cut], xs[xs["date"] <= cut]),
            ["date"], market.MARKET_FEATURES + ["is_macro_stale"])
    compare("market_cache", a, load_market_panel(end), ["date"], market.MARKET_FEATURES)
    mapping = load_industry_map()
    d = pd.concat([industry._aggregate_year(year, mapping)[0] for year in DEV_YEARS], ignore_index=True)
    a = industry._rolling_features(d)
    compare("industry", a[a["date"] <= cut], industry._rolling_features(d[d["date"] <= cut]),
            ["date", "industry"], industry.INDUSTRY_FEATURES)
    compare("industry_cache", a, load_industry_panel(end), ["date", "industry"], industry.INDUSTRY_FEATURES)
    proc = subprocess.run([sys.executable, "tests/test_causality.py"], cwd=cfg.ROOT,
                          env={**os.environ, "PYTHONIOENCODING": "utf-8"}, capture_output=True,
                          encoding="utf-8", timeout=120, check=False)
    inherited = proc.stdout.splitlines()
    return {"ok": not any(checked.values()) and proc.returncode == 0,
            "per_panel_mismatched_columns": checked, "cut": cut,
            "reused_family_checks": [line for line in inherited if line.startswith(("FAIL", "结果"))],
            **({"reused_family_error": proc.stderr[-3000:]} if proc.returncode else {})}


def macro() -> dict:
    cols = pq.read_schema(cfg.MARKET_FEATURE_PANEL).names
    assert set(cols) == {"date", "is_macro_stale", *market.MARKET_FEATURES}
    with closing(ro_connect("meta")) as con:
        last = con.execute("SELECT MAX(date) FROM market_macro_daily").fetchone()[0]
    d = pd.read_parquet(cfg.CLEAN_DIR / "market_daily.parquet", columns=["date", "is_macro_stale"],
                        filters=[("date", "<=", cfg.SPLIT["val_end"])])
    return {"ok": bool((d["is_macro_stale"].astype(bool) == (d["date"] > last)).all()),
            "raw_macro_last_date": last, "market_columns": cols, "development_rows": len(d),
            "post_cutoff_rows": int((d["date"] > last).sum()), "post_cutoff_values_not_opened": True}


def feature_schema() -> dict:
    rank = rank_pool_columns()
    labels = set(pq.read_schema(cfg.LABELS_DIR / "labels_2023.parquet").names) - {"date", "code", "beta_mkt_60"}
    expected = set(rank) | set(STAGE_REUSED_COLS)
    issues_for_input = labels & expected
    bad = {"model_inputs": sorted(issues_for_input)} if issues_for_input else {}
    for year in DEV_YEARS:
        shared = set(pq.read_schema(cfg.FEATURES_DIR / f"features_{year}.parquet").names)
        stage = set(pq.read_schema(cfg.SAMPLES_DIR / f"stage_panel_{year}.parquet").names)
        issues = (labels & shared) | (expected - shared) | (set(STAGE_TS_FEATURES) - stage)
        if issues:
            bad[str(year)] = sorted(issues)
    panels = (("market", cfg.MARKET_FEATURE_PANEL, {"date", "is_macro_stale", *market.MARKET_FEATURES}),
              ("industry", cfg.INDUSTRY_FEATURE_PANEL,
               {"date", "industry", "industry_return", "n_stocks", *industry.INDUSTRY_FEATURES}))
    for name, path, allowed in panels:
        cols = set(pq.read_schema(path).names)
        if cols != allowed:
            bad[name] = sorted(cols ^ allowed)
    return {"ok": len(rank) == len(set(rank)) == 49 and not bad, "rank_columns": len(rank), "violations": bad}


def event_timing() -> dict:
    days = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    fixture = pd.DataFrame({"code": ["A"] * 4 + ["B"] * 3, "date": days + days[:1] + days[2:],
                            "pctChg": [0, 99, 2, 3, 0, 2, 3], "is_buyable": 1, "is_sellable": 1})
    fwd = forward_returns(fixture, (1,)).set_index(["date", "code"])["fwd1"]
    np.testing.assert_allclose(fwd.loc[(days[0], "A")], .02)
    assert pd.isna(fwd.loc[(days[0], "B")])
    legacy = importlib.import_module("scripts.pipeline.32_build_labels_v2")
    n = 70
    dates = np.arange(n)
    nav = 1.0 + dates * .01
    for reason in ("R1", "R2", "STAGE_EXIT"):
        ma = np.ones(n) * .9
        excess, stage = np.ones(n), np.full(n, legacy.STAGE_CODE["UP_START"])
        sell = np.ones(n, dtype=bool)
        sell[4] = False
        if reason == "R1":
            ma[4] = 2
        elif reason == "R2":
            excess[2:5] = -1
        else:
            stage[4] = legacy.STAGE_CODE["UP_LATE"]
        ma[7] = 2
        daily = np.linspace(0, .01, n)
        event = legacy._event_for_signal(0, nav, ma, excess, sell, stage, daily, daily, daily,
                                         1.0, 0.0, dates)
        assert (event["entry_date"], event["exit_date"], event["exit_reason"]) == (1, 5, reason)
        np.testing.assert_allclose(event["mkt_ret_hold"], np.prod(1 + daily[2:6]) - 1)
    year = 2023
    lab = pd.read_parquet(cfg.LABELS_DIR / f"labels_{year}.parquet",
                          columns=["code", "date", "entry_date", "exit_date", "hold_days", "can_enter",
                                   "event_observed", "event_return"])
    lab = lab[(lab["can_enter"] == 1) & (lab["date"] <= "2023-09-01")]
    clean = pd.read_parquet(cfg.CLEAN_DIR / f"daily_{year}.parquet",
                            columns=["code", "date", "is_buyable", "nav"]).set_index(["code", "date"])
    cal = pd.Index(trading_calendar())
    ent_pos, start = cal.get_indexer(lab["entry_date"]), cal.get_indexer(lab["date"])
    ent = clean.reindex(pd.MultiIndex.from_frame(lab[["code", "entry_date"]]))
    obs = lab["event_observed"].to_numpy() == 1
    ex = clean.reindex(pd.MultiIndex.from_frame(lab.loc[obs, ["code", "exit_date"]]))
    hold = cal.get_indexer(lab.loc[obs, "exit_date"]) - ent_pos[obs]
    returns = ex["nav"].to_numpy() / ent["nav"].to_numpy()[obs] - 1
    err = np.abs(returns - lab.loc[obs, "event_return"].to_numpy())
    violations = int(np.count_nonzero((ent_pos != start + 1) | (ent["is_buyable"].to_numpy() != 1)))
    violations += int(np.count_nonzero((hold != lab.loc[obs, "hold_days"].to_numpy()) | ~(err < 1e-9)))
    return {"ok": bool(obs.any()) and violations == 0, "entries": len(lab), "observed": int(obs.sum()),
            "timing_or_return_violations": violations, "synthetic_exits": ["R1", "R2", "STAGE_EXIT"]}


def beta() -> dict:
    legacy = importlib.import_module("scripts.pipeline.32_build_labels_v2")
    rng = np.random.default_rng(27)
    m, e = rng.normal(0, .01, (2, 60))
    y = 1.2 * m + .7 * e
    g = pd.DataFrame({"pctChg": 100 * y, "mkt_ret_ew": m, "block_ret": m + e,
                      "is_new": False, "is_outlier": False, "is_suspended": False})
    g.loc[:19, "block_ret"] = np.nan
    matched = np.arange(60) >= 20
    def slope(a):
        return (a[matched] @ y[matched]) / (a[matched] @ a[matched])
    expected = [slope(m) - slope(e), slope(e)]
    actual = [b[-1] for b in legacy._rolling_beta_joint(g)]
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
    g.loc[20, "block_ret"] = np.nan
    assert all(np.isnan(b[-1]) for b in legacy._rolling_beta_joint(g))
    x = pd.Series(m)
    target = (2 * x).mask(~matched)
    np.testing.assert_allclose(rolling_beta(target, x, min_obs=40).iloc[-1], 2)
    assert pd.isna(rolling_beta(target.mask(x.index == 20), x, min_obs=40).iloc[-1])
    return {"production_beta_at_40": actual, "nan_at_39": True}


def censoring() -> dict:
    bad, censored = 0, 0
    cols = ["is_censored", "event_observed", "energy_label"]
    for year in DEV_YEARS:
        for path in (cfg.LABELS_DIR / f"labels_{year}.parquet", cfg.SAMPLES_DIR / f"rank_index_{year}.parquet"):
            d = pd.read_parquet(path, columns=cols)
            cens = d[d["is_censored"] == 1]
            censored += len(cens)
            bad += int((np.isfinite(cens["energy_label"]) | (cens["event_observed"] != 0)).sum())
    fixture = pd.DataFrame({"is_censored": [0, 1, 0, 0], "event_observed": [1, 1, 0, 1],
                            "energy_label": [.01, .02, .01, np.inf]})
    assert rank_events(fixture).index.tolist() == [0]
    outcomes = pd.DataFrame({"date": ["2023-01-03"] * 4, "energy_label": [.01, -.01, np.nan, np.inf]})
    assert market_playability(outcomes, mode="positive_share", min_stocks=2).iloc[0] == .5
    return {"ok": censored > 0 and bad == 0, "censored_rows_in_two_layers": censored, "violations": bad,
            "market_denominator_excludes_invalid_events": True}


def purge() -> dict:
    cal = trading_calendar()
    masks = date_masks(pd.Series(cal))
    for split in ("train", "val"):
        end_pos = cal.searchsorted(cfg.SPLIT[f"{split}_end"], side="right") - 1
        cut_pos = cal.searchsorted(masks[f"{split}_cut"])
        assert end_pos - cut_pos == lb.OBS_MAX
        for name in ("train", "val", "oos"):
            assert not masks[name][cut_pos + 1:end_pos + 1].any()
    legacy = importlib.import_module("scripts.pipeline.32_build_labels_v2")
    pos = np.arange(160)
    nav = np.where(pos < 140, 1 + pos * .004, 1.56 - (pos - 140) * .02)
    prices = pd.DataFrame({"nav": nav, "close": nav, "high": nav * 1.005,
                           "low": nav * .995, "preclose": np.r_[nav[0], nav[:-1]]})
    split_end = 120
    kept = split_end - lb.OBS_MAX + 1
    pre, full = legacy._zigzag_stages(prices.iloc[:split_end]), legacy._zigzag_stages(prices)
    changed = int(np.count_nonzero(pre[:kept] != full[:kept]))
    source_ends = json.loads((cfg.META_DIR / "manifest_labels_v2.json").read_text(encoding="utf-8")).get(
        "source_end_by_year", {})
    expected = {str(year): development_label_end(year) for year in DEV_YEARS}
    bad_ends = {year: source_ends.get(year) for year, end in expected.items() if source_ends.get(year) != end}
    boundary_violations = {}
    for year in DEV_YEARS:
        d = pd.read_parquet(cfg.LABELS_DIR / f"labels_{year}.parquet", columns=["date", "entry_date", "exit_date"])
        limit = expected[str(year)]
        bad = int(sum((d[col].notna() & (d[col] > limit)).sum() for col in ("date", "entry_date", "exit_date")))
        if bad:
            boundary_violations[str(year)] = bad
    replay, forward_crossing = {}, {}
    for split, year in (("train", int(cfg.SPLIT["train_end"][:4])), ("val", int(cfg.SPLIT["val_end"][:4]))):
        end = expected[str(year)]
        calendar = cal[(cal >= f"{year - 1}-01-01") & (cal <= end)]
        fwd = pd.read_parquet(cfg.SAMPLES_DIR / f"rank_index_{year}.parquet", columns=["date", "fwd5", "fwd10"],
                              filters=[("date", ">=", calendar[-11])])
        forward_crossing[split] = {f"fwd{h}": int(fwd.loc[fwd["date"] >= calendar[-h - 1], f"fwd{h}"].notna().sum())
                                   for h in (5, 10)}
        sample = pd.read_parquet(cfg.LABELS_DIR / f"labels_{year}.parquet",
                                 columns=["date", "code", "stage_label"],
                                 filters=[("date", "<=", masks[f"{split}_cut"])])
        candidates = sorted(sample["code"].unique())[:32]
        raw = pd.concat([pd.read_parquet(cfg.CLEAN_DIR / f"daily_{y}.parquet",
                                         columns=["date", "code", "nav", "close", "high", "low", "preclose"],
                                         filters=[("code", "in", candidates), ("date", "<=", end)])
                         for y in (year - 1, year)], ignore_index=True)
        outputs = []
        for _, stock in raw.sort_values("date").groupby("code"):
            if np.array_equal(stock["date"].to_numpy(), calendar):
                outputs.append(stock[["date", "code"]].assign(recomputed=legacy._zigzag_stages(stock)))
        pairs = sample.merge(pd.concat(outputs, ignore_index=True), on=["date", "code"], how="inner") if outputs else sample.iloc[:0]
        replay[split] = {"compared": len(pairs), "disagreed": int((pairs["stage_label"] != pairs["recomputed"]).sum()) if len(pairs) else 0}
    return {"ok": changed > 0 and not (bad_ends or boundary_violations)
            and all(r["compared"] > 0 and r["disagreed"] == 0 for r in replay.values())
            and all(not any(values.values()) for values in forward_crossing.values()),
            "train_cut": masks["train_cut"], "val_cut": masks["val_cut"], "uncapped_fixture_changes": changed,
            "incorrect_label_source_ends": bad_ends, "boundary_violations": boundary_violations,
            "bounded_stage_replay": replay, "forward_returns_crossing_boundary": forward_crossing}


def monotonicity() -> dict:
    cols = ["date", "is_censored", "event_observed", "energy_label", "fwd5", "fwd10"]
    frames = []
    for year in DEV_YEARS:
        d = pd.read_parquet(cfg.SAMPLES_DIR / f"rank_index_{year}.parquet", columns=cols)
        masks = date_masks(d["date"])
        frames.append(rank_events(d[masks["train"] | masks["val"]])[["energy_label", "fwd5", "fwd10"]])
    d = pd.concat(frames, ignore_index=True)
    return {"events": len(d), "results": {col: monotonicity_check(d, fwd_col=col) for col in ("fwd5", "fwd10")}}
