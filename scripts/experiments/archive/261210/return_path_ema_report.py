"""§30 同轨迹 EMA 只读评价：先核验两折 raw，再评价固定步和原选轮快照。"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))
from config import pipeline as cfg
from core.eval import tilt
from core.eval.weighted_ic import alpha_for_width, daily_weighted_ic
from scripts.experiments.return_path_joint_protocol import sha256
from scripts.experiments.return_path_labels import BAR_COLUMNS, HORIZON, build_return_paths
from scripts.experiments.return_path_metrics import BLOCK_DAYS, BOOT_REPS, BOOT_SEED, block_interval

PROTOCOL = "s30_same_trajectory_ema"
YEARS = (2021, 2022)
CELLS = ("base7", "order27")
POINTS = ("fixed", "best")
SPLITS = ("fit", "select", "test")
SCORE_SPLITS = ("select", "test")
FIXED_EPOCH, STEPS_PER_EPOCH, MAX_EPOCH = 8, 138, 24
LADDER, BUY_COST, SELL_COST = 5, 0.0008, 0.0013
WIDTHS = (5, 50)
MIN_R7_PAIRS = 50  # §29 的普通全截面 Spearman 门槛。
KEY = ["date", "code"]
SCORE_FIELDS = [*KEY, "score", "seed"]
SCORE_SCHEMA = {*SCORE_FIELDS, *(f"pred_r{h}" for h in range(1, HORIZON + 1))}
RAW_FILES = {"checkpoint": "checkpoint_sha256", "select_scores": "select_sha256",
             "test_scores": "test_sha256", "daily_file": "daily_sha256"}
EMA_FILES = {k: f"ema_{v}" for k, v in RAW_FILES.items() if k != "daily_file"}
S29_METRICS = ["ic_r7", *(f"{m}{n}" for n in WIDTHS for m in ("wic", "net_active", "net"))]
METRIC_UNITS = {"ic_r7": "unitless"}
for _n in WIDTHS:
    METRIC_UNITS.update({f"wic{_n}": "unitless",
                         **{f"{m}{_n}": "pp/day" for m in ("gross", "active", "cost", "net_active", "net")},
                         **{f"{m}{_n}": "fraction" for m in ("turnover_buy", "turnover_sell", "missing_weight")}})
OOS_PART = re.compile(r"(?:^|[_.-])oos(?:$|[_.-])", re.IGNORECASE)


@dataclass(frozen=True)
class VerifiedFold:
    directory: Path
    manifest: dict
    raw_files: dict[tuple[str, str], dict[str, Path]]


@dataclass(frozen=True)
class RawTest:
    labels: pd.DataFrame
    dates: pd.Index
    select_keys: pd.DataFrame
    alphas: dict[int, float]
    n_reference: int
    daily: dict[tuple[str, str], pd.DataFrame]
    fixed_scores: dict[str, np.ndarray]


def _canonical(path: Path) -> Path:
    if any(OOS_PART.search(part) for part in path.parts) or path.resolve() != path:
        raise ValueError(f"不得使用 OOS 或重解析路径：{path}")
    return path


def _diagnostics_dir() -> Path:
    return _canonical(ROOT / "data" / "experiments" / "nn_diagnostics")


def _file(directory: Path, name: str) -> Path:
    if not isinstance(name, str) or not name:
        raise ValueError(f"缺少折内相对路径：{directory} / {name!r}")
    rel = Path(name)
    if not rel.parts or rel.anchor or any(p == ".." or ":" in p for p in rel.parts):
        raise ValueError(f"必须使用折内相对路径：{directory} / {name}")
    path = _canonical(directory / rel)
    if not path.is_file():
        raise FileNotFoundError(f"缺少文件：{path}")
    return path


def _expect_sha(actual: str, expected, where: str) -> None:
    if not isinstance(expected, str) or actual != expected.lower():
        raise ValueError(f"{where}: SHA-256 不匹配")


def _verified_files(directory: Path, point: dict, fields: dict, digests: dict, *, prefix: str = "") -> dict:
    files = {}
    for key, hash_key in fields.items():
        path = _file(directory, point.get(prefix + key))
        if path not in digests:
            digests[path] = sha256(path)
        _expect_sha(digests[path], point.get(hash_key), f"{prefix}{key}: {path}")
        files[key] = path
    return files


def _iso(value) -> bool:
    if not isinstance(value, str):
        return False
    try:
        return date.fromisoformat(value).isoformat() == value
    except ValueError:
        return False


def _split_spec(splits, year: int, where: Path) -> None:
    if not isinstance(splits, dict) or set(splits) != set(SPLITS):
        raise ValueError(f"{where}: splits 必须含 fit/select/test")
    previous_end = ""
    for name in SPLITS:
        span = splits[name]
        if not isinstance(span, dict) or set(span) != {"start", "end_and_quote_cap", "warm", "days", "rows"}:
            raise ValueError(f"{where}: {name} 切分字段不符 §29")
        start, end, warm = (span[k] for k in ("start", "end_and_quote_cap", "warm"))
        if (not all(map(_iso, (start, end, warm))) or not warm < start <= end <= cfg.SPLIT["train_end"]
                or not (start[:4] == end[:4] == str(year)) or start <= previous_end
                or not all(type(span[k]) is int for k in ("days", "rows"))
                or not 0 < span["days"] <= span["rows"]):
            raise ValueError(f"{where}: {name} 切分日期或行数不符 §29")
        previous_end = end


def _verify_raw_point(raw: dict, ema: dict, splits: dict, tag: str, where: str) -> None:
    if (not all(isinstance(item, dict) and all(type(item.get(k)) is int for k in ("epoch", "updates"))
                for item in (raw, ema))
            or not 1 <= raw["epoch"] <= MAX_EPOCH or raw["updates"] != raw["epoch"] * STEPS_PER_EPOCH
            or (tag == "fixed" and raw["epoch"] != FIXED_EPOCH)
            or any(ema[k] != raw[k] for k in ("epoch", "updates"))):
        raise ValueError(f"{where}: epoch/updates 与 §29 的 {tag} 不符")
    replay = ema.get("raw_replay")
    if not isinstance(replay, dict) or set(replay) != set(SCORE_SPLITS):
        raise ValueError(f"{where}: raw_replay 必须含 select/test")
    for split in SCORE_SPLITS:
        row = replay[split]
        if (not isinstance(row, dict) or type(row.get("rows")) is not int or row["rows"] != splits[split]["rows"]
                or any(type(row.get(k)) not in (int, float) or row[k] != 0
                       for k in ("max_abs_score_diff", "max_abs_path_diff"))):
            raise ValueError(f"{where}: raw_replay/{split} 须全零差且行数与 §29 一致")


def _points(cells: dict, cell: str, field: str, where: Path) -> dict:
    item = cells.get(cell)
    points = item.get(field) if isinstance(item, dict) else None
    if not isinstance(points, dict) or set(points) != set(POINTS):
        raise ValueError(f"{where}/{cell}: {field} 必须含 fixed/best")
    return points


def _verify_manifest(root: Path, year: int) -> VerifiedFold:
    raw_dir, ema_dir = (root / protocol / f"wf{year}" for protocol in ("controls29", "ema30"))
    payload = _file(raw_dir, "manifest.json").read_bytes()
    source = json.loads(payload)
    manifest = json.loads(_file(ema_dir, "manifest.json").read_bytes())
    if not isinstance(source, dict) or source.get("protocol") != "s29_train_forward" or source.get("year") != year:
        raise ValueError(f"{raw_dir}: 不是对应折的 §29 manifest")
    if (not isinstance(manifest, dict) or manifest.get("protocol") != PROTOCOL or manifest.get("year") != year
            or manifest.get("raw_verified") is not True):
        raise ValueError(f"{ema_dir}: protocol/year/raw_verified 不符")
    _expect_sha(hashlib.sha256(payload).hexdigest(), manifest.get("source_manifest_sha256"),
                f"{ema_dir}: source_manifest_sha256")
    for directory, body in ((raw_dir, source), (ema_dir, manifest)):
        _split_spec(body.get("splits"), year, directory)
    if manifest["splits"] != source["splits"]:
        raise ValueError(f"{ema_dir}: splits 与 §29 不一致")
    raw_cells, ema_cells = source.get("cells"), manifest.get("cells")
    if not isinstance(raw_cells, dict) or not isinstance(ema_cells, dict) or set(ema_cells) != set(CELLS):
        raise ValueError(f"{ema_dir}: cells 必须恰为 base7/order27")
    files, digests = {}, {}
    for cell in CELLS:
        raw = _points(raw_cells, cell, "checkpoints", raw_dir)
        ema = _points(ema_cells, cell, "points", ema_dir)
        for tag in POINTS:
            _verify_raw_point(raw[tag], ema[tag], source["splits"], tag, f"{ema_dir}/{cell}/{tag}")
            files[cell, tag] = _verified_files(raw_dir, raw[tag], RAW_FILES, digests)
    return VerifiedFold(ema_dir, manifest, files)


def _sorted_keys(frame: pd.DataFrame, path: Path) -> pd.DataFrame:
    frame = frame.astype({"date": "string", "code": "string"})
    if (frame[KEY].isna().any().any() or frame.duplicated(KEY).any()
            or not frame["code"].str.fullmatch(r"[0-9]{6}").all()):
        raise ValueError(f"{path}: (date, code) 必须唯一且 code 保留六位数字")
    return frame.sort_values(KEY, ignore_index=True)


def _check_dates(dates: pd.Index, span: dict, path: Path) -> None:
    if (len(dates) != span["days"] or dates.hasnans or not dates.is_unique or not dates.is_monotonic_increasing
            or dates[0] != span["start"] or dates[-1] != span["end_and_quote_cap"] or not all(map(_iso, dates))):
        raise ValueError(f"{path}: 日期轴与 manifest 不符")


def _read_scores(path: Path, span: dict) -> tuple[pd.DataFrame, np.ndarray]:
    with pq.ParquetFile(path) as pq_file:
        if pq_file.metadata.num_rows != span["rows"] or not SCORE_SCHEMA.issubset(pq_file.schema_arrow.names):
            raise ValueError(f"{path}: 分数列或行数与 §29 契约不符")
        frame = _sorted_keys(pq_file.read(columns=SCORE_FIELDS).to_pandas(), path)
    _check_dates(pd.Index(frame["date"].unique()), span, path)
    scores = frame["score"].to_numpy(dtype=float, na_value=np.nan)
    if (not pd.api.types.is_integer_dtype(frame["seed"]) or not frame["seed"].eq(7).fillna(False).all()
            or not np.isfinite(scores).all()):
        raise ValueError(f"{path}: 预期 seed=7 且所有分数有限")
    return frame[KEY], scores


def _require_keys(keys: pd.DataFrame, reference: pd.DataFrame, path: Path) -> None:
    if not keys.equals(reference):
        raise ValueError(f"{path}: (date, code) 键与原始完整候选不一致")


def _test_labels(year: int, span: dict) -> tuple[pd.DataFrame, pd.Index]:
    path = _file(cfg.CLEAN_DIR, f"daily_{year}.parquet")
    start, end = span["start"], span["end_and_quote_cap"]
    bars = pd.read_parquet(path, engine="pyarrow", columns=list(BAR_COLUMNS),
                           filters=[("date", ">=", start), ("date", "<=", end)])
    if not bars["date"].between(start, end).fillna(False).all():
        raise ValueError(f"{path}: 行情越过 test 报价上限或起点")
    dates = pd.Index(bars["date"].astype("string").unique(), name="date").sort_values()
    _check_dates(dates, span, path)
    bars = bars.astype({"date": "string", "code": "string"})
    labels = build_return_paths(bars, dates, start=start, end=end, label_end=end)
    labels = _sorted_keys(labels[[*KEY, "r_1", "r_7"]], path).rename(columns={"r_1": "r1", "r_7": "r7"})
    if len(labels) != span["rows"] or not pd.Index(labels["date"].unique()).equals(dates):
        raise ValueError(f"{path}: T 日合格候选行数或日期与 §29 不一致")
    return labels, dates


def _daily_spearman(dates: pd.Series, x: np.ndarray, y: np.ndarray, *, minimum: int) -> pd.Series:
    daily = {}
    for dt, idx in dates.groupby(dates, sort=False).indices.items():
        a, b = x[idx], y[idx]
        ok = np.isfinite(a) & np.isfinite(b)
        a, b = a[ok], b[ok]
        if len(a) >= minimum and a.min() < a.max() and b.min() < b.max():
            daily[dt] = np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1]
    return pd.Series(daily, dtype=float)


def _daily(labels: pd.DataFrame, dates: pd.Index, scores: np.ndarray, alphas: dict[int, float]) -> pd.DataFrame:
    out = pd.DataFrame(np.nan, index=dates, columns=list(METRIC_UNITS))
    out["ic_r7"] = _daily_spearman(labels["date"], scores, labels["r7"].to_numpy(), minimum=MIN_R7_PAIRS)
    score_frame, returns = labels[KEY].assign(score=scores), labels[[*KEY, "r1"]]
    for n, alpha in alphas.items():
        ic = daily_weighted_ic(labels["date"], scores, labels["r1"], alpha)
        if not ic.empty:
            out[f"wic{n}"] = ic.set_index("date")["ic"]
        try:
            s = tilt.tilt_series(score_frame, returns, kind="breadth", top_n=n, ladder=LADDER,
                                 buy_cost=BUY_COST, sell_cost=SELL_COST)
        except ValueError as exc:
            if str(exc) != "没有可评估的交易日：权重与收益无可观测交集":
                raise
            continue
        for m in ("gross", "active", "cost", "turnover_buy", "turnover_sell", "missing_weight"):
            out[f"{m}{n}"] = pd.Series(s[m], index=s["dates"])
        out[f"net_active{n}"] = out[f"active{n}"] - out[f"cost{n}"]
        out[f"net{n}"] = out[f"gross{n}"] - out[f"cost{n}"]
    if np.isinf(out.to_numpy()).any():
        raise ValueError("逐日指标不可为无穷")
    return out


def _verify_daily(path: Path, daily: pd.DataFrame) -> None:
    ref = pd.read_parquet(path, engine="pyarrow", columns=["date", *S29_METRICS], filters=[("split", "==", "test")])
    ref = ref.assign(date=ref["date"].astype("string")).set_index("date").sort_index()
    if not ref.index.equals(daily.index):
        raise ValueError(f"{path}: §29 daily 的 test 日期轴不一致")
    for metric in S29_METRICS:
        if not np.allclose(ref[metric], daily[metric], atol=1e-12, rtol=0, equal_nan=True):
            raise ValueError(f"{path}: raw 复评未复现 §29 test 日指标 {metric}")


def _measure_raw(fold: VerifiedFold) -> RawTest:
    splits = fold.manifest["splits"]
    labels, dates = _test_labels(fold.manifest["year"], splits["test"])
    test_keys = labels[KEY]
    n_ref = int(np.median(labels.groupby("date", sort=False).size()))
    alphas = {n: alpha_for_width(min(n, n_ref), n_ref) for n in WIDTHS}
    select_keys, daily, fixed = None, {}, {}
    for (cell, tag), files in fold.raw_files.items():
        keys, _ = _read_scores(files["select_scores"], splits["select"])
        if select_keys is None:
            select_keys = keys
        _require_keys(keys, select_keys, files["select_scores"])
        keys, scores = _read_scores(files["test_scores"], splits["test"])
        _require_keys(keys, test_keys, files["test_scores"])
        daily[cell, tag] = _daily(labels, dates, scores, alphas)
        _verify_daily(files["daily_file"], daily[cell, tag])
        if tag == "fixed":
            fixed[cell] = scores
    return RawTest(labels, dates, select_keys, alphas, n_ref, daily, fixed)


def _stats(values: pd.Series, *, paired: bool = False, scale: float = 1) -> dict:
    x = values.to_numpy() * scale
    ok = np.isfinite(x)
    count = int(ok.sum())
    result = {"mean": float(x[ok].mean()) if count else None, "n_days": len(x), "n_valid": count,
              "n_missing": len(x) - count, "missing_dates": values.index[~ok].tolist()}
    if paired:
        result.update(ci95=block_interval([x], block=BLOCK_DAYS, reps=BOOT_REPS),
                      daily=[float(v) if valid else None for v, valid in zip(x, ok, strict=True)])
    return result


def _summarize(frame: pd.DataFrame, *, paired: bool = False) -> dict:
    return {m: _stats(frame[m], paired=paired, scale=100 if unit == "pp/day" else 1)
            for m, unit in METRIC_UNITS.items()}


def _check_axis(a: pd.DataFrame, b: pd.DataFrame) -> None:
    if not a.index.equals(b.index) or not a.columns.equals(b.columns):
        raise ValueError("配对日轴和指标列必须完全一致")


def _difference(ema: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    _check_axis(ema, raw)
    delta = ema - raw
    for n in WIDTHS:
        if not np.allclose(delta[f"net_active{n}"], delta[f"active{n}"] - delta[f"cost{n}"],
                           atol=1e-12, rtol=0, equal_nan=True):
            raise ValueError(f"Top{n}: Δnet_active 不等于 Δactive − Δcost")
    return delta


def _equal_order(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    _check_axis(a, b)
    # 逐指标要求两个日序同日都有配对差；不对日序的均值或区间再平均。
    return (a + b) * 0.5


def _report_fold(fold: VerifiedFold, raw: RawTest) -> dict:
    manifest = fold.manifest
    splits, cells, deltas, fixed, digests = manifest["splits"], {}, {}, {}, {}
    for cell in CELLS:
        points = cells[cell] = {"points": {}}
        for tag in POINTS:
            point = manifest["cells"][cell]["points"][tag]
            files = _verified_files(fold.directory, point, EMA_FILES, digests, prefix="ema_")
            keys, _ = _read_scores(files["select_scores"], splits["select"])
            _require_keys(keys, raw.select_keys, files["select_scores"])
            keys, scores = _read_scores(files["test_scores"], splits["test"])
            _require_keys(keys, raw.labels[KEY], files["test_scores"])
            ema_daily = _daily(raw.labels, raw.dates, scores, raw.alphas)
            raw_daily = raw.daily[cell, tag]
            delta = deltas[cell, tag] = _difference(ema_daily, raw_daily)
            points["points"][tag] = {"epoch": point["epoch"], "updates": point["updates"],
                                      "raw": _summarize(raw_daily), "ema": _summarize(ema_daily),
                                      "ema_minus_raw": _summarize(delta, paired=True)}
            if tag == "fixed":
                fixed[cell] = scores
    equal_order = {tag: _summarize(_equal_order(deltas["base7", tag], deltas["order27", tag]), paired=True)
                   for tag in POINTS}
    stability = {}
    for arm, scores in (("raw", raw.fixed_scores), ("ema", fixed)):
        rho = _daily_spearman(raw.labels["date"], scores["base7"], scores["order27"], minimum=2)
        stability[arm] = _stats(rho.reindex(raw.dates))
    coverage = {key: {"n_rows": len(raw.labels), "n_valid": int(raw.labels[key].count())} for key in ("r1", "r7")}
    return {**{k: manifest[k] for k in ("year", "source_manifest_sha256", "raw_verified", "splits")},
            "test_dates": raw.dates.tolist(), "test_return_coverage": coverage,
            "n_reference": raw.n_reference, "wic_alpha": {str(n): alpha for n, alpha in raw.alphas.items()},
            "cells": cells, "equal_order_ema_minus_raw": equal_order, "fixed_full_section_spearman": stability}


def _fixed_gate(folds: dict) -> dict:
    by_fold, by_order = {}, {}
    for name, fold in folds.items():
        delta = fold["equal_order_ema_minus_raw"]["fixed"]
        net, wic = (delta[m]["mean"] for m in ("net_active5", "wic5"))
        by_fold[name] = {"delta_net_active5": net, "delta_wic5": wic,
                         "passed": net is not None and net > 0 and wic is not None and wic >= 0}
    for cell in CELLS:
        means = {name: fold["cells"][cell]["points"]["fixed"]["ema_minus_raw"]["net_active5"]["mean"]
                 for name, fold in folds.items()}
        avg = sum(means.values()) / len(means) if all(v is not None for v in means.values()) else None
        by_order[cell] = {"delta_net_active5": avg, "by_fold": means, "passed": avg is not None and avg > 0}
    passed = all(v["passed"] for v in by_fold.values()) and all(v["passed"] for v in by_order.values())
    return {"by_fold": by_fold, "equal_fold_by_order": by_order, "passed": passed,
            "recommendation": "retest_only" if passed else "do_not_advance", "production_evidence": False}


def run() -> dict:
    """只评预登记两折的 test，所有 raw gate 通过后才打开任何 EMA 产物。"""
    root = _diagnostics_dir()
    inputs = {f"wf{year}": _verify_manifest(root, year) for year in YEARS}
    raw = {name: _measure_raw(fold) for name, fold in inputs.items()}
    folds = {name: _report_fold(fold, raw[name]) for name, fold in inputs.items()}
    return {"protocol": PROTOCOL, "metric_units": METRIC_UNITS.copy(),
            "spec": {"evaluated_split": "test", "primary_point": "fixed", "primary_width": 5,
                     "widths": list(WIDTHS), "weighted_ic_horizon": 1, "ordinary_ic_horizon": 7,
                     "ladder": LADDER, "buy_cost": BUY_COST, "sell_cost": SELL_COST},
            "bootstrap": {"block_days": BLOCK_DAYS, "reps": BOOT_REPS, "seed": BOOT_SEED},
            "folds": folds, "fixed_gate": _fixed_gate(folds)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--save-result", action="store_true", help="另存 ema30/summary.json，拒绝覆盖")
    args = parser.parse_args(argv)
    if args.save_result:
        dest = _diagnostics_dir() / "ema30" / "summary.json"
        _canonical(dest.parent)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(f"拒绝覆盖：{dest}")
    text = json.dumps(run(), ensure_ascii=False, indent=2, allow_nan=False)
    if args.save_result:
        with dest.open("x", encoding="utf-8") as stream:
            stream.write(text + "\n")
        print(dest)
    else:
        print(text)


if __name__ == "__main__":
    main()
