"""离线汇总 §29 的两折归档，不读取行情、不拟合或选择权重。"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))
from scripts.experiments.return_path_metrics import BLOCK_DAYS, BOOT_REPS, BOOT_SEED, block_interval

YEARS = (2021, 2022)
POINTS = ("fixed", "best")
SEEDS = (7, 27)
RNG_CELLS = ("init27", "order27", "pairs27")
CELL_IDS = ("base7", "base27", *RNG_CELLS, "rank7", "rank27", "continuous_equal7", "continuous_equal27",
            "continuous_gain7", "continuous_gain27", "binned_equal7", "binned_equal27")
CELL_METADATA = ("config", "curve", "gradients")
FILE_HASHES = {"checkpoint": "checkpoint_sha256", "daily_file": "daily_sha256",
               "select_scores": "select_sha256", "test_scores": "test_sha256"}
METRIC_UNITS = {"ic_r7": "unitless", "wic5": "unitless", "net_active5": "pp/day", "net5": "pp/day",
                "wic50": "unitless", "net_active50": "pp/day", "net50": "pp/day"}
SPLIT_METRICS = {"fit": ("ic_r7",), "select": ("ic_r7",), "test": tuple(METRIC_UNITS)}
WIDTHS = (5, 50)
SCORE_KEYS = ["date", "code"]
SCORE_FIELDS = [*SCORE_KEYS, "score", "seed"]
TEST_SCORE_FIELDS = {*SCORE_FIELDS, *(f"pred_r{i}" for i in range(1, 8))}
OOS_PART = re.compile(r"(?:^|[_.-])oos(?:$|[_.-])", re.IGNORECASE)


def _controls_dir() -> Path:
    path = ROOT.resolve() / "data" / "experiments" / "nn_diagnostics" / "controls29"
    if path.resolve() != path:
        raise ValueError(f"不接受重解析的 §29 归档目录：{path}")
    return path


def _fold_file(fold: Path, name: str) -> Path:
    if not isinstance(name, str) or not name:
        raise ValueError(f"归档路径必须为折内相对路径：{fold} / {name!r}")
    rel = Path(name)
    if rel.anchor or ".." in rel.parts or any(OOS_PART.search(part) for part in rel.parts):
        raise ValueError(f"归档路径必须为折内相对路径且不得读 OOS：{fold} / {name}")
    path = (fold / rel).resolve()
    if not path.is_relative_to(fold) or any(OOS_PART.search(part) for part in path.relative_to(fold).parts):
        raise ValueError(f"归档路径越出折目录或指向 OOS：{fold} / {name}")
    if not path.is_file():
        raise FileNotFoundError(f"缺少归档文件：{path}")
    return path


def _json_float(text: str) -> float | None:
    value = float(text)
    return value if np.isfinite(value) else None


def _verified_inputs(fold: Path, year: int) -> tuple[dict, dict]:
    if fold.resolve() != fold:
        raise ValueError(f"不接受重解析的折目录：{fold}")
    manifest = json.loads(_fold_file(fold, "manifest.json").read_text(encoding="utf-8"),
                          parse_constant=lambda _: None, parse_float=_json_float)
    if not isinstance(manifest, dict) or manifest.get("year") != year:
        raise ValueError(f"{fold}: manifest 年份不匹配")
    cells = manifest.get("cells")
    if not isinstance(cells, dict) or set(cells) != set(CELL_IDS):
        raise ValueError(f"{fold}: cell 矩阵必须恰好包含约定的 13 格")

    # Verify all four artifacts at both points before parsing any Parquet in the fold.
    files, digests = {}, {}
    fixed_budget = None
    for cell_id in CELL_IDS:
        cell = cells[cell_id]
        if not isinstance(cell, dict) or not all(k in cell for k in CELL_METADATA):
            raise ValueError(f"{fold}/{cell_id}: 缺少 config/curve/gradients")
        points = cell.get("checkpoints")
        if not isinstance(points, dict) or set(points) != set(POINTS):
            raise ValueError(f"{fold}/{cell_id}: 必须同时归档 fixed 和 best")
        for mode in POINTS:
            where = f"{fold}/{cell_id}/{mode}"
            point = points[mode]
            if not isinstance(point, dict) or not all(
                type(point.get(k)) is int and point[k] > 0 for k in ("epoch", "updates")
            ):
                raise ValueError(f"{where}: 缺少有效的 epoch/updates")
            budget = (point["epoch"], point["updates"])
            if mode == "fixed":
                if fixed_budget is not None and budget != fixed_budget:
                    raise ValueError(f"{where}: fixed 的 epoch/updates 必须配对")
                fixed_budget = budget

            paths = files[cell_id, mode] = {}
            for key, hash_key in FILE_HASHES.items():
                path = _fold_file(fold, point.get(key))
                expected = point.get(hash_key)
                if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
                    raise ValueError(f"{where}: 缺少有效的 {hash_key}")
                if path not in digests:
                    with path.open("rb") as stream:
                        digests[path] = hashlib.file_digest(stream, "sha256").hexdigest()
                if digests[path] != expected.lower():
                    raise ValueError(f"{where}: {key} SHA-256 不匹配：{path}")
                paths[key] = path
    return cells, files


def _read_daily(path: Path, year: int) -> dict[str, pd.DataFrame]:
    frame = pd.read_parquet(path, columns=["split", "date", *METRIC_UNITS])
    dates = frame["date"].astype("string")
    try:
        valid_dates = not dates.isna().any() and all(
            (day := date.fromisoformat(text)).year == year and day.isoformat() == text for text in dates.unique()
        )
    except ValueError:
        valid_dates = False
    if not valid_dates or dates.duplicated().any() or set(frame["split"]) != set(SPLIT_METRICS):
        raise ValueError(f"{path}: 逐日轴必须为折内无重复的 fit/select/test 日期")
    frame = frame.assign(date=dates).sort_values("date").set_index("date")
    parts, end = {}, ""
    for split, metrics in SPLIT_METRICS.items():
        part = frame.loc[frame["split"].eq(split), list(metrics)].astype(float)
        if part.index[0] <= end:
            raise ValueError(f"{path}: 逐日轴必须按 fit/select/test 依次排列")
        end = part.index[-1]
        part = part.mul([100 if METRIC_UNITS[k] == "pp/day" else 1 for k in metrics], axis="columns")
        if np.isinf(part.to_numpy()).any():
            raise ValueError(f"{path}: {split} 含无穷指标")
        parts[split] = part
    return parts


def _stats(values: np.ndarray, dates: pd.Index, *, paired: bool = False) -> dict:
    valid = np.isfinite(values)
    n_valid = int(valid.sum())
    result = {"mean": float(values[valid].mean()) if n_valid else None, "n_days": len(values),
              "n_valid": n_valid, "n_missing": len(values) - n_valid, "missing_dates": dates[~valid].tolist()}
    if paired:
        # Keep gaps at their original positions on the market-day axis for the block bootstrap.
        result["ci95"] = block_interval([values], block=BLOCK_DAYS, reps=BOOT_REPS)
    return result


def _split_stats(parts: dict, other: dict | None = None) -> dict:
    result = {}
    for split, frame in parts.items():
        result[split] = {}
        for metric in frame:
            values = frame[metric].to_numpy()
            if other is not None:
                values = values - other[split][metric].to_numpy()
            result[split][metric] = _stats(values, frame.index, paired=other is not None)
    return result


def _contrast(daily: dict, lhs: tuple[str, str], rhs: tuple[str, str]) -> dict:
    return {"lhs": {"cell": lhs[0], "point": lhs[1]}, "rhs": {"cell": rhs[0], "point": rhs[1]},
            "splits": _split_stats(daily[lhs], daily[rhs])}


def _paired(daily: dict) -> dict:
    result = {}
    for mode in POINTS:
        def compare(lhs, rhs):
            return _contrast(daily, (lhs, mode), (rhs, mode))

        result[mode] = {
            "seed_gap": compare("base7", "base27"),
            "rng_vs_base7": {cell: compare(cell, "base7") for cell in RNG_CELLS},
            "joint_minus_rank": {str(s): compare(f"base{s}", f"rank{s}") for s in SEEDS},
            "binning_effect": {str(s): {"equal": compare(f"binned_equal{s}", f"continuous_equal{s}"),
                                        "gain": compare(f"base{s}", f"continuous_gain{s}")} for s in SEEDS},
            "weighting_effect": {str(s): {"continuous": compare(f"continuous_gain{s}", f"continuous_equal{s}"),
                                          "binned": compare(f"base{s}", f"binned_equal{s}")} for s in SEEDS},
        }
    result["best_minus_fixed"] = {cell: _contrast(daily, (cell, "best"), (cell, "fixed")) for cell in CELL_IDS}
    return result


def _read_test_scores(path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    with pq.ParquetFile(path) as parquet:
        if missing := TEST_SCORE_FIELDS.difference(parquet.schema_arrow.names):
            raise ValueError(f"{path}: 缺少测试分数列 {sorted(missing)}")
        frame = parquet.read(columns=SCORE_FIELDS).to_pandas()
    frame[SCORE_KEYS] = frame[SCORE_KEYS].astype("string")
    if frame.empty or frame[SCORE_KEYS].isna().any().any() or frame.duplicated(SCORE_KEYS).any():
        raise ValueError(f"{path}: 测试分数必须有唯一且非空的 (date, code) 键")
    if not frame["code"].str.fullmatch(r"[0-9]{6}").all():
        raise ValueError(f"{path}: code 必须保留六位数字和前导零")
    if frame["seed"].isna().any() or frame["seed"].nunique() != 1:
        raise ValueError(f"{path}: 每个测试分数文件须为单一 seed")
    frame = frame.sort_values(SCORE_KEYS, ignore_index=True)
    scores = frame["score"].to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(scores).all():
        raise ValueError(f"{path}: 测试分数必须有限")
    return frame[SCORE_KEYS], scores


def _agreement(left: np.ndarray, right: np.ndarray, counts: np.ndarray, dates: pd.Index) -> dict:
    names = ["spearman", *(f"top{k}_overlap" for k in WIDTHS)]
    daily = np.full((len(dates), len(names)), np.nan)
    cuts = counts.cumsum()[:-1]
    for i, (a, b) in enumerate(zip(np.split(left, cuts), np.split(right, cuts), strict=True)):
        # Standard Spearman (average ranks for ties) on the full cross-section.
        ar, br = (pd.Series(x).rank().to_numpy() - (len(x) + 1) / 2 for x in (a, b))
        norm = np.linalg.norm(ar) * np.linalg.norm(br)
        if norm:
            daily[i, 0] = np.clip(ar @ br / norm, -1, 1)
        # Rows are code-ordered within the date, so stable descending sort breaks score ties by code.
        ai, bi = (np.argsort(-x, kind="stable")[:max(WIDTHS)] for x in (a, b))
        for j, width in enumerate(WIDTHS, start=1):
            if len(a) >= width:
                daily[i, j] = len(np.intersect1d(ai[:width], bi[:width], assume_unique=True)) / width
    return {name: _stats(daily[:, i], dates) for i, name in enumerate(names)}


def _score_diagnostics(files: dict, dates: pd.Index) -> dict:
    arms = ("base27", *RNG_CELLS)
    used = {cell: files[cell, "fixed"]["test_scores"] for cell in ("base7", *arms)}
    wanted = set(used.values())
    checked, scores = set(), {}
    axis, counts = None, None
    for paths in files.values():
        path = paths["test_scores"]
        if path in checked:
            continue
        keys, values = _read_test_scores(path)
        if axis is None:
            groups = keys.groupby("date", sort=False).size()
            if groups.index.tolist() != dates.tolist():
                raise ValueError(f"{path}: 测试分数日期与逐日 test 轴不一致")
            axis, counts = keys, groups.to_numpy()
        elif not keys.equals(axis):
            raise ValueError(f"{path}: 测试分数 (date, code) 轴不一致，不能配对全截面")
        checked.add(path)
        if path in wanted:
            scores[path] = values
    reference = scores[used["base7"]]
    return {cell: _agreement(scores[used[cell]], reference, counts, dates) for cell in arms}


def _fold_report(fold: Path, year: int) -> dict:
    cells, files = _verified_inputs(fold, year)
    report_cells, daily, cache = {}, {}, {}
    axis = None
    for cell_id in CELL_IDS:
        cell = cells[cell_id]
        summary = report_cells[cell_id] = {k: cell[k] for k in CELL_METADATA}
        summary["checkpoints"] = {}
        for mode in POINTS:
            path = files[cell_id, mode]["daily_file"]
            if path not in cache:
                cache[path] = _read_daily(path, year)
            parts = daily[cell_id, mode] = cache[path]
            dates = {split: part.index for split, part in parts.items()}
            if axis is None:
                axis = dates
            for split in dates:
                if not dates[split].equals(axis[split]):
                    raise ValueError(f"{fold}/{cell_id}/{mode}: {split} 逐日轴不一致，不能配对")
            summary["checkpoints"][mode] = {**cell["checkpoints"][mode], "splits": _split_stats(parts)}
    return {"year": year, "dates": {split: dates.tolist() for split, dates in axis.items()}, "cells": report_cells,
            "paired": _paired(daily), "fixed_score_agreement": _score_diagnostics(files, axis["test"])}


def run() -> dict:
    """只读两折归档。每折、每个 seed 对照单独计算，不用 test 选择 checkpoint。"""
    controls = _controls_dir()
    return {"protocol": "return_path_controls29", "metric_units": METRIC_UNITS.copy(),
            "bootstrap": {"block_days": BLOCK_DAYS, "reps": BOOT_REPS, "seed": BOOT_SEED},
            "folds": {f"wf{year}": _fold_report(controls / f"wf{year}", year) for year in YEARS}}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--save-result", action="store_true", help="另存 summary.json，拒绝覆盖")
    args = parser.parse_args(argv)
    result = _controls_dir() / "summary.json"
    if args.save_result and (result.exists() or result.is_symlink()):
        raise FileExistsError(f"拒绝覆盖：{result}")
    text = json.dumps(run(), ensure_ascii=False, indent=2, allow_nan=False)
    if args.save_result:
        with result.open("x", encoding="utf-8") as stream:
            stream.write(text + "\n")
        print(result)
    else:
        print(text)


if __name__ == "__main__":
    main()
