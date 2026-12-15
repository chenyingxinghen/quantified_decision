"""仅开发期的有界点/线对照：可自选短窗烟测，或运行固定前推协议。"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config import pipeline as cfg
from core.data.calendar import trading_calendar
from core.data.panels import rank_pool_columns
from core.models.norm import NormStats
from scripts.experiments.return_path_labels import BAR_COLUMNS, HORIZON, build_return_paths, return_columns
from scripts.experiments.return_path_metrics import BLOCK_DAYS, BOOT_REPS, BOOT_SEED, block_interval

MAX_DAYS = 65  # 短窗模式每段上限。
MAX_ROWS = 400_000
START = "2009-01-01"
HIDDEN = 32
THREADS = 2
AUX_WEIGHT = 0.2
DOWNSIDE_WEIGHT = 0.5

# docs/design/收益路径研究执行计划.md §3：先登记，再运行；前推入口不接受覆盖。
FORWARD_FOLDS = (
    ("2022-Q2", "2021-10-01", "2022-03-31", "2022-04-01", "2022-06-30"),
    ("2023-Q3", "2022-01-01", "2022-06-30", "2023-07-01", "2023-09-30"),
    ("2024-Q4", "2022-07-01", "2022-12-31", "2024-10-01", "2024-12-31"),
)
FORWARD_TRAIN_LIMIT = (130, 750_000)  # (市场日, 行)
FORWARD_VAL_LIMIT = (70, 430_000)
FORWARD_SEEDS = (7, 27)
FORWARD_EPOCHS = 3
FORWARD_TOP_K = 5
FORWARD_SECONDS = 300
FORWARD_FEATURE_COUNT = 49
R7_DIFF = "right_minus_left_R7_proxy"
DOWNSIDE_DIFF = "right_minus_left_open_downside_proxy"
MATCHED_R7_DIFF = "right_minus_left_R7_on_complete_paths"


def validate_windows(train_start: str, train_end: str, val_start: str, val_end: str) -> None:
    dates = (train_start, train_end, val_start, val_end)
    if any(date.fromisoformat(x).isoformat() != x for x in dates):
        raise ValueError("日期必须为 YYYY-MM-DD")
    if not (START <= train_start <= train_end < val_start <= val_end <= cfg.SPLIT["val_end"]
            and train_end <= cfg.SPLIT["train_end"]):
        raise ValueError("只允许开发期不重叠窗口，探针训练最迟 2022 年末，验证最迟 2024 年末")


def _require_dev_path(path: Path) -> None:
    if cfg.DATA_DIR != cfg.ACTIVE_DATA_DIR or not path.resolve().is_relative_to(cfg.ACTIVE_DATA_DIR):
        raise ValueError("收益路径探针只允许读取现役 data/ 下按日期截断的开发数据")


def _read_window(folder: Path, prefix: str, cols, start: str, end: str) -> pd.DataFrame:
    tables = []
    for y in range(int(start[:4]), int(end[:4]) + 1):
        path = folder / f"{prefix}_{y}.parquet"
        _require_dev_path(path)
        tables.append(pd.read_parquet(path, columns=list(cols), filters=[("date", ">=", start), ("date", "<=", end)]))
    return tables[0] if len(tables) == 1 else pd.concat(tables, ignore_index=True)


def load_split(
    start: str, end: str, calendar, features: list[str], *,
    mature_dates_only: bool = False, limits: tuple[int, int] = (MAX_DAYS, MAX_ROWS),
) -> tuple[pd.DataFrame, dict]:
    if not START <= start <= end <= cfg.SPLIT["val_end"]:
        raise ValueError("窗口超出开发期边界")
    max_days, max_rows = limits
    market_days = calendar[(calendar >= start) & (calendar <= end)]
    day_count = len(market_days)
    if not HORIZON + 1 < day_count <= max_days:
        raise ValueError(f"每个窗口需 {HORIZON + 2}–{max_days} 个市场交易日，实际 {day_count}")
    # 只用市场日历确定哪些日期能成熟；这不是逐股的未来可交易性筛选。
    signal_end = str(market_days[-(HORIZON + 2)]) if mature_dates_only else end
    t0 = time.perf_counter()
    bars = _read_window(cfg.CLEAN_DIR, "daily", BAR_COLUMNS, start, end)
    snapshot = _read_window(cfg.FEATURES_DIR, "features", ("date", "code", *features), start, signal_end)
    if max(len(bars), len(snapshot)) > max_rows:
        raise ValueError(f"窗口至多 {max_rows:,} 行，实际行情 {len(bars):,} / 特征 {len(snapshot):,}")
    t1 = time.perf_counter()
    labels = build_return_paths(bars, calendar, start=start, end=signal_end, label_end=end)
    panel = (labels.merge(snapshot, on=["date", "code"], validate="one_to_one")
             .sort_values(["date", "code"], kind="stable", ignore_index=True))
    if panel.empty:
        raise ValueError("开发期行情与特征无共同候选")
    coverage = {col: int(panel[col].notna().sum()) for col in return_columns()}
    return panel, {
        "start": start, "end": end, "signal_end": signal_end, "calendar_days": day_count,
        "maturable_r7_days": day_count - HORIZON - 1,
        "rows": len(panel), "unmatched_candidates": len(labels) - len(panel),
        "bar_rows_read": len(bars), "feature_rows_read": len(snapshot),
        "label_rows_by_horizon": coverage,
        "read_seconds": round(t1 - t0, 3), "label_join_seconds": round(time.perf_counter() - t1, 3),
    }


def downside_score(paths: np.ndarray, weight: float = DOWNSIDE_WEIGHT) -> np.ndarray:
    """惩罚相对入场价的最深预测浮亏，不是止损概率或峰谷回撤。"""
    return paths[:, -1] - weight * np.maximum(0.0, -paths.min(axis=1))


def _mean_observed(values: np.ndarray) -> float | None:
    valid = np.isfinite(values)
    return float(values[valid].mean()) if valid.any() else None


def _paired_topk_trace(
    frame: pd.DataFrame, a: np.ndarray, b: np.ndarray, *, k: int,
    market_days=None, whole_path: bool = False,
) -> tuple[dict, dict[str, np.ndarray]]:
    """先选股再查标签；日差保留在原市场日轴，其余日期用 NaN 占位。"""
    if k <= 0 or a.shape != (len(frame),) or b.shape != a.shape:
        raise ValueError("分数必须逐行对齐，且 k 为正")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("评分不得缺失或非有限")
    r = frame[f"r_{HORIZON}"].to_numpy(dtype=float)
    code = frame["code"].to_numpy(dtype=str)
    groups = frame.groupby("date", sort=True).indices
    dates = pd.Index(list(groups) if market_days is None else market_days)
    if not dates.is_monotonic_increasing or not dates.is_unique or not set(groups).issubset(dates):
        raise ValueError("评价日历必须严格递增且覆盖候选日期")
    trace = {R7_DIFF: np.full(len(dates), np.nan)}
    downside = None
    if whole_path:
        path = frame[return_columns()].to_numpy(dtype=float)
        downside = np.where(np.isfinite(path).all(axis=1), np.maximum(0.0, -path.min(axis=1)), np.nan)
        trace[DOWNSIDE_DIFF] = np.full(len(dates), np.nan)
        trace[MATCHED_R7_DIFF] = np.full(len(dates), np.nan)
    ranked = changed = changed_paired = left_complete = right_complete = 0
    changed_path = left_path = right_path = 0
    for i, day in enumerate(dates):
        idx = groups.get(day)
        if idx is None or len(idx) < k:
            continue
        ranked += 1
        left = idx[np.lexsort((code[idx], -a[idx]))[:k]]
        right = idx[np.lexsort((code[idx], -b[idx]))[:k]]
        add, remove = np.setdiff1d(right, left), np.setdiff1d(left, right)
        swapped = bool(len(add))
        changed += swapped
        ok_a, ok_b = np.isfinite(r[left]).all(), np.isfinite(r[right]).all()
        left_complete += int(ok_a)
        right_complete += int(ok_b)
        if ok_a and ok_b:
            changed_paired += swapped
            trace[R7_DIFF][i] = (r[add].sum() - r[remove].sum()) / k
        if downside is not None:
            path_a, path_b = np.isfinite(downside[left]).all(), np.isfinite(downside[right]).all()
            left_path += int(path_a)
            right_path += int(path_b)
            if path_a and path_b:
                changed_path += swapped
                trace[DOWNSIDE_DIFF][i] = (downside[add].sum() - downside[remove].sum()) / k
                trace[MATCHED_R7_DIFF][i] = trace[R7_DIFF][i]
    coverage = {
        "ranked_days": ranked, "changed_days": changed,
        "left_complete_days": left_complete, "right_complete_days": right_complete,
        "paired_complete_days": int(np.isfinite(trace[R7_DIFF]).sum()), "changed_paired_days": changed_paired,
    }
    if whole_path:
        coverage.update(
            left_complete_path_days=left_path, right_complete_path_days=right_path,
            paired_complete_path_days=int(np.isfinite(trace[DOWNSIDE_DIFF]).sum()),
            changed_paired_path_days=changed_path,
        )
    return coverage, trace


def paired_topk(frame: pd.DataFrame, a: np.ndarray, b: np.ndarray, *, k: int = cfg.TOP_K) -> dict:
    coverage, trace = _paired_topk_trace(frame, a, b, k=k)
    return {**coverage, R7_DIFF: _mean_observed(trace[R7_DIFF])}


def _report_pairs(parts: list[tuple[dict, dict[str, np.ndarray]]]) -> dict:
    coverage = {key: sum(counts[key] for counts, _ in parts) for key in parts[0][0]}
    traces = {key: [trace[key] for _, trace in parts] for key in parts[0][1]}
    return {
        **coverage,
        **{key: _mean_observed(np.concatenate(values)) for key, values in traces.items()},
        "ci95": {key: block_interval(values) for key, values in traces.items()},
    }


def _check_deadline(stop_at: float | None) -> None:
    if stop_at is not None and time.perf_counter() >= stop_at:
        raise ValueError(f"固定前推已用完 {FORWARD_SECONDS} 秒预算，终止且不保存结果")


def _fit_predict(x, y, days, xv, *, seed: int, epochs: int, use_path: bool,
                 stop_at: float | None = None) -> np.ndarray:
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = nn.Sequential(nn.Linear(x.shape[1], HIDDEN), nn.GELU(), nn.Linear(HIDDEN, HORIZON))
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    observed = np.isfinite(y)
    xt = torch.from_numpy(x)
    yt = torch.from_numpy(np.where(observed, y * 100, 0).astype(np.float32))  # 百分点
    mt = torch.from_numpy(observed)
    edges = np.r_[0, np.flatnonzero(days[1:] != days[:-1]) + 1, len(days)]
    net.train()
    for _ in range(epochs):
        for j in rng.permutation(len(edges) - 1):
            _check_deadline(stop_at)
            part = slice(edges[j], edges[j + 1])
            out = net(xt[part])
            truth = yt[part]
            loss = F.smooth_l1_loss(out[:, -1], truth[:, -1])
            if use_path:
                mask = mt[part, :-1]
                counts = mask.sum(dim=0)
                err = F.smooth_l1_loss(out[:, :-1], truth[:, :-1], reduction="none")
                aux = ((err * mask).sum(dim=0) / counts.clamp_min(1)).sum() / (counts > 0).sum().clamp_min(1)
                loss = loss + AUX_WEIGHT * aux
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    net.eval()
    with torch.inference_mode():
        pred = np.concatenate([net(batch).numpy() for batch in torch.from_numpy(xv).split(16384)]) / 100
    if not np.isfinite(pred).all():
        raise ValueError("探针预测产生非有限值")
    return pred


def _read_dev_inputs() -> tuple[np.ndarray, list[str]]:
    _require_dev_path(cfg.CLEAN_DIR / "market_daily.parquet")
    _require_dev_path(cfg.META_DIR / "feature_whitelist.csv")
    calendar, features = trading_calendar(), rank_pool_columns()
    if not features or len(features) != len(set(features)):
        raise ValueError("rank POOL 列不能为空或重复")
    return calendar, features


def _prepare_fold(tr: pd.DataFrame, va: pd.DataFrame, features: list[str]) -> tuple:
    cols = return_columns()
    fit = tr[cols[-1]].notna()
    if not fit.any() or not va[cols[-1]].notna().any():
        raise ValueError("训练或验证没有成熟的 R7 标签")
    start = time.perf_counter()
    tx = tr.loc[fit, features].to_numpy(dtype=np.float32, na_value=np.nan)
    norm = NormStats.fit(tx)
    x = norm.transform(tx, block=100_000)
    del tx
    vx = va[features].to_numpy(dtype=np.float32, na_value=np.nan)
    xv = norm.transform(vx, block=100_000)
    y = tr.loc[fit, cols].to_numpy(dtype=np.float32)
    days = tr.loc[fit, "date"].to_numpy()
    return x, y, days, xv, round(time.perf_counter() - start, 3)


def _fit_arms(x, y, days, xv, *, seed: int, epochs: int, stop_at: float | None = None) -> tuple:
    stats, predictions = {}, []
    for name, use_path in (("point", False), ("path", True)):
        _check_deadline(stop_at)
        start = time.perf_counter()
        predictions.append(_fit_predict(x, y, days, xv, seed=seed, epochs=epochs,
                                        use_path=use_path, stop_at=stop_at))
        stats[name] = round(time.perf_counter() - start, 3)
    return *predictions, stats


def run(args) -> dict:
    validate_windows(args.train_start, args.train_end, args.val_start, args.val_end)
    import torch

    all_start = time.perf_counter()
    torch.set_num_threads(THREADS)
    cal, features = _read_dev_inputs()
    tr, tr_report = load_split(args.train_start, args.train_end, cal, features)
    va, va_report = load_split(args.val_start, args.val_end, cal, features)
    x, y, days, xv, normalize_seconds = _prepare_fold(tr, va, features)
    point, path, stats = _fit_arms(x, y, days, xv, seed=args.seed, epochs=args.epochs)
    return {
        "scope": "bounded_development_smoke_not_research_verdict",
        "epochs": args.epochs, "seed": args.seed, "feature_count": len(features),
        "train": tr_report, "val": va_report, "paired_training_rows": len(x),
        "normalize_seconds": normalize_seconds, "fit_predict_seconds": stats,
        "max_terminal_score_difference_pp": float(np.abs(point[:, -1] - path[:, -1]).max() * 100),
        "terminal_point_vs_path": paired_topk(va, point[:, -1], path[:, -1]),
        "same_path_terminal_vs_downside": paired_topk(va, path[:, -1], downside_score(path)),
        "total_seconds": round(time.perf_counter() - all_start, 3),
    }


def run_forward() -> dict:
    """固定前推点线实验：数据/归一化按折共用，两 seed 独立报告。"""
    previous_end = ""
    for _, ts, te, vs, ve in FORWARD_FOLDS:
        validate_windows(ts, te, vs, ve)
        if vs <= previous_end:
            raise ValueError("固定前推验证折不得重叠或反序")
        previous_end = ve

    import torch

    start = time.perf_counter()
    stop_at = start + FORWARD_SECONDS
    torch.set_num_threads(THREADS)
    cal, features = _read_dev_inputs()
    if len(features) != FORWARD_FEATURE_COUNT:
        raise ValueError(f"固定前推需要 {FORWARD_FEATURE_COUNT} 列 rank POOL")
    folds, all_pairs = [], {str(seed): {} for seed in FORWARD_SEEDS}
    for fold, ts, te, vs, ve in FORWARD_FOLDS:
        fold_start = time.perf_counter()
        _check_deadline(stop_at)
        tr, tr_report = load_split(ts, te, cal, features, mature_dates_only=True, limits=FORWARD_TRAIN_LIMIT)
        _check_deadline(stop_at)
        va, va_report = load_split(vs, ve, cal, features, mature_dates_only=True, limits=FORWARD_VAL_LIMIT)
        _check_deadline(stop_at)
        x, y, days, xv, normalize_seconds = _prepare_fold(tr, va, features)
        outcome = va[["date", "code", *return_columns()]].copy()
        del tr, va
        market_days = cal[(cal >= vs) & (cal <= va_report["signal_end"])]
        by_seed = {}
        for seed in FORWARD_SEEDS:
            point, path, fit_stats = _fit_arms(x, y, days, xv, seed=seed, epochs=FORWARD_EPOCHS, stop_at=stop_at)
            pairs = {
                "terminal_point_vs_path": _paired_topk_trace(
                    outcome, point[:, -1], path[:, -1], k=FORWARD_TOP_K, market_days=market_days),
                "same_path_terminal_vs_downside": _paired_topk_trace(
                    outcome, path[:, -1], downside_score(path), k=FORWARD_TOP_K,
                    market_days=market_days, whole_path=True),
            }
            seed_key = str(seed)
            by_seed[seed_key] = {"fit_predict_seconds": fit_stats}
            for name, pair in pairs.items():
                all_pairs[seed_key].setdefault(name, []).append(pair)
                by_seed[seed_key][name] = _report_pairs([pair])
        folds.append({
            "fold": fold, "train": tr_report, "val": va_report, "paired_training_rows": len(x),
            "normalize_seconds": normalize_seconds, "by_seed": by_seed,
            "seconds": round(time.perf_counter() - fold_start, 3),
        })
        del x, y, days, xv, outcome, point, path
    _check_deadline(stop_at)
    return {
        "scope": "preregistered_development_open_proxy_not_engine_or_oos",
        "horizon": HORIZON, "top_k": FORWARD_TOP_K, "features": features,
        "aux_weight": AUX_WEIGHT, "downside_weight": DOWNSIDE_WEIGHT,
        "epochs": FORWARD_EPOCHS, "seeds": FORWARD_SEEDS, "torch_threads": THREADS,
        "bootstrap": {"block_days": BLOCK_DAYS, "reps": BOOT_REPS, "rng_seed": BOOT_SEED},
        "folds": folds,
        "combined_by_seed": {seed: {name: _report_pairs(parts) for name, parts in groups.items()}
                             for seed, groups in all_pairs.items()},
        "total_seconds": round(time.perf_counter() - start, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--forward", action="store_true", help="运行已登记的前推折，不接受窗口/超参覆盖")
    ap.add_argument("--save-result", action="store_true", help="前推完成后保存 JSON，不覆盖已有结果")
    for arg in ("train-start", "train-end", "val-start", "val-end"):
        ap.add_argument(f"--{arg}", help="短窗模式：YYYY-MM-DD")
    ap.add_argument("--epochs", type=int, choices=range(1, 4), help="短窗模式，默认 1")
    ap.add_argument("--seed", type=int, help="短窗模式，默认 7")
    args = ap.parse_args()
    dates = (args.train_start, args.train_end, args.val_start, args.val_end)
    if args.forward and any(value is not None for value in (*dates, args.epochs, args.seed)):
        ap.error("固定前推不接受日期、epoch 或 seed 覆盖")
    if not args.forward and (not all(dates) or args.save_result):
        ap.error("短窗需要四个日期；--save-result 仅用于 --forward")
    if args.epochs is None:
        args.epochs = 1
    if args.seed is None:
        args.seed = 7
    out = cfg.ACTIVE_DATA_DIR / "experiments" / "return_path" / "forward_pair.json" if args.save_result else None
    try:
        if out is not None:
            _require_dev_path(out)
            if not cfg.ACTIVE_DATA_DIR.is_dir() or out.exists():
                raise ValueError(f"现役数据根不存在或结果已存在，不覆盖：{out}")
        report = run_forward() if args.forward else run(args)
        payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
        if out is not None:
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("x", encoding="utf-8") as stream:
                stream.write(payload + "\n")
    except (ValueError, FileExistsError) as exc:
        ap.error(str(exc))
    print(payload)


if __name__ == "__main__":
    main()
