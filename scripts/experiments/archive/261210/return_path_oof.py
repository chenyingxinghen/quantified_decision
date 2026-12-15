"""开发期收益路径研究：按时点重训因果 GBDT，输出逐股折外底分。"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import pipeline as cfg
from core.data.calendar import calendar_range
from core.data.panels import RANK_EXTRA_COLS, WHITELIST, rank_pool_columns
from core.models.norm import NormStats

KEY = ["date", "code"]
EVENTS = [*KEY, "entry_date", "exit_date", "event_observed", "is_censored",
          "hold_days", "event_return_resid", "path_eff"]
SEEDS = (7, 27)
ROUNDS, PILOT_ROUNDS, THREADS = 300, 20, 4
MAX_INPUT, MAX_TRAIN = 650_000, 260_000
MAX_TRAIN_TOTAL, MAX_SCORE_TOTAL, MAX_SECONDS = 1_800_000, 3_400_000, 600
OUT = cfg.ACTIVE_DATA_DIR / "experiments" / "return_path"
SCORE_SCHEMA = pa.schema([("date", pa.string()), ("code", pa.string()),
                          ("seed", pa.int16()), ("rank", pa.float64())])
PARAMS = {"objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [5],
          "lambdarank_truncation_level": 30, "learning_rate": 0.03,
          "num_leaves": 15, "min_data_in_leaf": 200, "feature_fraction": 0.6,
          "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
          "verbose": -1, "num_threads": THREADS, "deterministic": True, "force_col_wise": True}


@dataclass(frozen=True)
class Wave:
    train_from: str
    fit_through: str
    windows: tuple[tuple[str, str], ...]


WAVES = (
    Wave("2021-10-01", "2022-03-31", (("2022-04-01", "2022-06-30"),)),
    Wave("2022-01-01", "2022-06-30", (("2022-07-01", "2022-09-30"), ("2023-07-01", "2023-09-30"))),
    Wave("2022-04-01", "2022-09-30", (("2022-10-01", "2022-12-31"),)),
    Wave("2022-07-01", "2022-12-31", (("2024-10-01", "2024-12-31"),)),
)


def require_dev_path(path: Path) -> None:
    if cfg.DATA_DIR != cfg.ACTIVE_DATA_DIR or not path.resolve().is_relative_to(cfg.ACTIVE_DATA_DIR):
        raise ValueError("仅允许使用现役 data/ 开发快照，不允许隔离 OOS 或重解析到其它目录")


def validate_waves(waves: tuple[Wave, ...]) -> None:
    windows = []
    for w in waves:
        if not "2021-10-01" <= w.train_from <= w.fit_through <= cfg.SPLIT["train_end"]:
            raise ValueError("训练超出预登记的开发范围")
        for lo, hi in w.windows:
            if not w.fit_through < lo <= hi <= cfg.SPLIT["val_end"]:
                raise ValueError("折外评分必须严格晚于拟合截点，且只在开发期内")
            windows.append((lo, hi))
    windows.sort()
    if any(a[1] >= b[0] for a, b in zip(windows, windows[1:])):
        raise ValueError("折外评分窗口重叠")


def read_window(folder: Path, prefix: str, columns: list[str], start: str, end: str) -> pd.DataFrame:
    if not "2021-10-01" <= start <= end <= cfg.SPLIT["val_end"]:
        raise ValueError("读取范围越过开发快照边界")
    parts = []
    for year in range(int(start[:4]), int(end[:4]) + 1):
        p = folder / f"{prefix}_{year}.parquet"
        require_dev_path(p)
        parts.append(pd.read_parquet(p, columns=columns,
                                     filters=[("date", ">=", start), ("date", "<=", end)]))
    frame = parts[0] if len(parts) == 1 else pd.concat(parts, ignore_index=True)
    if len(frame) > MAX_INPUT or frame[KEY].isna().any().any() or not frame["date"].between(start, end).all():
        raise ValueError(f"{prefix} 读入超预算或键无效：{len(frame):,} 行")
    return frame


def mature_events(frame: pd.DataFrame, start: str, fit_through: str) -> tuple[pd.DataFrame, dict]:
    event = frame.loc[frame["date"].between(start, fit_through)
                      & frame["event_observed"].eq(1) & frame["is_censored"].eq(0)].copy()
    chrono = (event["entry_date"].notna() & event["exit_date"].notna()
              & event["date"].lt(event["entry_date"]) & event["entry_date"].lt(event["exit_date"]))
    if not chrono.fillna(False).all():
        raise ValueError("已观测的事件必须满足 date < entry_date < exit_date")
    late = event["exit_date"].gt(fit_through)
    # 折尾未终结的事件先移除，既不参与特征归一化，也不影响同日标签分位。
    event = event.loc[~late].copy()
    h, r, p = (event[c].to_numpy(dtype=float) for c in ("hold_days", "event_return_resid", "path_eff"))
    ok = (h > 0) & np.isfinite(h) & np.isfinite(r) & np.isfinite(p)
    event = event.loc[ok, [*KEY, "exit_date"]].copy()
    event["energy_raw"] = (r[ok] / h[ok]) * p[ok]
    event = event.loc[np.isfinite(event["energy_raw"])].reset_index(drop=True)
    if event.duplicated(KEY).any():
        raise ValueError("成熟事件键重复")
    return event, {"late_exits_excluded": int(late.sum()), "mature_events_before_join": len(event)}


def load_panel(start: str, end: str, base: list[str], extra: list[str],
               *, events: pd.DataFrame | None = None) -> tuple[pd.DataFrame, int]:
    snap = read_window(cfg.FEATURES_DIR, "features", KEY + base, start, end)
    if events is None:
        # 使用清洗层的 T 日状态；不从事件标签取候选，也不把未来行情接到本表。
        bars = read_window(cfg.CLEAN_DIR, "daily", KEY + ["is_tradable"], start, end)
        anchor = bars.loc[bars["is_tradable"].eq(1), KEY]
    else:
        anchor = events
    panel = anchor.merge(snap, on=KEY, validate="one_to_one")
    del snap
    factors = read_window(cfg.FEATURES_DIR, "factors", KEY + extra, start, end)
    panel = panel.merge(factors, on=KEY, how="left", validate="one_to_one", indicator=True)
    missing_extra = int(panel.pop("_merge").ne("both").sum())
    return panel.sort_values(KEY, kind="stable", ignore_index=True), missing_extra


def relevance(panel: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    if not panel["date"].is_monotonic_increasing:
        raise ValueError("LambdaRank 输入必须按日期成组")
    by_day = panel.groupby("date", sort=False)["energy_raw"]
    # 与现役 GBDT 一致：先同日平均并列百分位，再映射到 0–4。
    labels = np.minimum((by_day.rank(pct=True).to_numpy() * 5).astype(np.int32), 4)
    return labels, by_day.size().to_numpy(dtype=np.int32)


def run_waves(base: list[str], extra: list[str], *, pilot: bool,
              writer: pq.ParquetWriter | None) -> dict:
    t0 = time.perf_counter()
    seeds, rounds = ((SEEDS[0],), PILOT_ROUNDS) if pilot else (SEEDS, ROUNDS)
    waves = WAVES[:1] if pilot else WAVES
    report = {"protocol": "return_path_development_oof", "features": base + extra,
              "seeds": list(seeds), "rounds": rounds, "params": PARAMS,
              "lightgbm": lgb.__version__, "pilot": pilot, "waves": []}
    train_total = score_total = 0

    def check_deadline(env=None):
        if time.perf_counter() - t0 > (90 if pilot else MAX_SECONDS):
            raise TimeoutError("折外底分超出本轮墙钟预算")

    for wave in waves:
        w0 = time.perf_counter()
        start, cut = wave.train_from, wave.fit_through
        labels = read_window(cfg.LABELS_CAUSAL_DIR, "labels_causal", EVENTS, start, cut)
        events, stats = mature_events(labels, start, cut)
        del labels
        tr, missing = load_panel(start, cut, base, extra, events=events)
        train_total += len(tr) * len(seeds)
        if not 0 < len(tr) <= MAX_TRAIN or train_total > MAX_TRAIN_TOTAL:
            raise ValueError("成熟训练行为空或超出登记预算")
        y, groups = relevance(tr)
        stats.update(train_from=start, fit_through=cut, max_train_exit=str(tr["exit_date"].max()),
                     train_rows=len(tr), train_dates=len(groups), missing_extra_keys=missing,
                     unmatched_mature_events=len(events) - len(tr), seeds={}, score_windows=[])
        x = tr[base + extra].to_numpy(dtype=np.float32)
        del tr, events
        norm = NormStats.fit(x)
        ds = lgb.Dataset(norm.transform(x, block=64_000), label=y, group=groups)
        del x
        stats["prepare_seconds"] = round(time.perf_counter() - w0, 3)
        print(f"[fit {cut}] train={stats['train_rows']:,} groups={len(groups)} "
              f"late={stats['late_exits_excluded']:,} max_exit={stats['max_train_exit']} "
              f"prepare={stats['prepare_seconds']:.2f}s", file=sys.stderr, flush=True)
        models = {}
        for seed in seeds:
            check_deadline()
            t1 = time.perf_counter()
            p = dict(PARAMS, seed=seed, bagging_seed=seed + 1, feature_fraction_seed=seed + 2)
            booster = lgb.train(p, ds, num_boost_round=rounds, callbacks=[check_deadline])
            if booster.num_trees() != rounds:
                raise ValueError("拟合树数与登记轮数不符")
            models[seed] = booster
            seconds = round(time.perf_counter() - t1, 3)
            stats["seeds"][str(seed)] = {"fit_seconds": seconds, "trees": booster.num_trees()}
            print(f"  seed {seed} fit={seconds:.3f}s", file=sys.stderr, flush=True)
        del ds
        for lo, hi in wave.windows:
            t1 = time.perf_counter()
            panel, missing = load_panel(lo, hi, base, extra)
            days = list(map(str, calendar_range(lo, hi)))
            if not days or panel["date"].unique().tolist() != days:
                raise ValueError(f"评分候选未覆盖全部市场日：{lo}..{hi}")
            score_total += len(panel) * len(seeds)
            if score_total > MAX_SCORE_TOTAL or not panel["code"].str.fullmatch(r"[0-9]{6}").all():
                raise ValueError("评分行超预算或代码非六位字符串")
            keys = panel[KEY].copy()
            xv = norm.transform(panel[base + extra].to_numpy(dtype=np.float32), block=64_000)
            del panel
            pred_seconds = {}
            first_len = int(keys["date"].eq(days[0]).sum())
            for seed, booster in models.items():
                t2 = time.perf_counter()
                pred = booster.predict(xv, num_threads=THREADS)
                alone = booster.predict(xv[:first_len], num_threads=THREADS)
                if not np.isfinite(pred).all() or not np.array_equal(alone, pred[:first_len]):
                    raise ValueError("底分非有限或追加未来评分行改变了首日分数")
                if writer is not None:
                    out = keys.assign(seed=seed, rank=pred)
                    writer.write_table(pa.Table.from_pandas(out, schema=SCORE_SCHEMA, preserve_index=False),
                                       row_group_size=65_536)
                pred_seconds[str(seed)] = round(time.perf_counter() - t2, 3)
            del xv
            stats["score_windows"].append({"start": lo, "end": hi, "rows_per_seed": len(keys),
                                           "dates": len(days), "missing_extra_keys": missing,
                                           "prefix_exact": True, "predict_write_seconds": pred_seconds,
                                           "seconds": round(time.perf_counter() - t1, 3)})
            print(f"[score {lo}..{hi}] {len(keys):,} rows/seed, {len(days)} dates, "
                  f"{stats['score_windows'][-1]['seconds']:.2f}s", file=sys.stderr, flush=True)
            check_deadline()
        report["waves"].append(stats)
    return dict(report, train_rows_over_seeds=train_total, scored_rows=score_total,
                elapsed_seconds=round(time.perf_counter() - t0, 3))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pilot", action="store_true", help="仅第一波次、单 seed 20 轮；不落盘")
    ap.add_argument("--save-result", action="store_true", help="写折外底分和训练清单；拒绝覆盖")
    args = ap.parse_args(argv)
    if args.pilot and args.save_result:
        ap.error("pilot 不保存实验产物")
    validate_waves(WAVES)
    for path in (WHITELIST, cfg.CLEAN_DIR / "market_daily.parquet", OUT):
        require_dev_path(path)
    base, extra = rank_pool_columns(), list(RANK_EXTRA_COLS)
    if (len(base), len(extra), len(set(base + extra))) != (49, 24, 73):
        raise ValueError("现役特征与登记的 49+24 列规格不符")
    pa.set_cpu_count(THREADS)
    if not args.save_result:
        print(json.dumps(run_waves(base, extra, pilot=args.pilot, writer=None), ensure_ascii=False, indent=2))
        return 0

    scores, manifest = OUT / "oof_scores.parquet", OUT / "oof_manifest.json"
    if scores.exists() or manifest.exists():
        raise FileExistsError("结果已存在；复跑请不带 --save-result")
    OUT.mkdir(parents=True, exist_ok=True)
    staged = None
    try:
        with tempfile.NamedTemporaryFile(dir=OUT, prefix="oof_scores_", suffix=".tmp", delete=False) as sink:
            staged = Path(sink.name)
            with pq.ParquetWriter(sink, SCORE_SCHEMA, compression="zstd") as writer:
                report = run_waves(base, extra, pilot=False, writer=writer)
        if pq.ParquetFile(staged).metadata.num_rows != report["scored_rows"]:
            raise ValueError("写入底分行数与清单不一致")
        with staged.open("rb") as stream:
            report["score_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        if scores.exists() or manifest.exists():
            raise FileExistsError("另一轮已保存结果，拒绝覆盖")
        staged.rename(scores)
        with manifest.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
