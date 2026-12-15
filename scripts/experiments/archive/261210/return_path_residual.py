"""固定开发期协议：冻结折外 GBDT，训练同容量 rank 快照残差。"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import tempfile
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "experiments" / "return_path"
OOF_SCORE, OOF_MANIFEST = "oof_scores.parquet", "oof_manifest.json"
SCORE_FILE, FIT_FILE = "rank_residual_scores.parquet", "rank_residual_fit.json"
PROTOCOL = "return_path_rank_residual_development"
# 绑定已经过零残差验收的输入，不接受不同底分的同名替代品。
OOF_SHA = "a1b67c4120dc0957222e1a4d0dcab53d31f8a3325deb4f1e482167fc8e86ee04"
KEY = ["date", "code"]
SEEDS = (7, 27)
WIDTHS, PARAM_COUNT = (50, 96, 60, 16, 1), 11_709
EPOCHS, THREADS, TOP_K = 5, 2, 5
LR, WEIGHT_DECAY, GRAD_NORM = 0.001, 0.0001, 1.0
TARGET_SCALE = 10.0
MAX_TRAIN_DAYS, MAX_TRAIN_ROWS, MAX_TRAIN_ROW_PASSES = 190, 900_000, 9_000_000
MAX_VAL_DAYS, MAX_VAL_ROWS, MAX_SECONDS = 70, 330_000, 180
SCORE_SCHEMA = pa.schema([("date", pa.string()), ("code", pa.string()),
                          ("seed", pa.int16()), ("score", pa.float64())])


@dataclass(frozen=True)
class Window:
    name: str
    start: str
    end: str
    days: int
    rows: int


TRAIN_WINDOWS = (
    Window("2022-Q2", "2022-04-01", "2022-06-30", 59, 270_668),
    Window("2022-Q3", "2022-07-01", "2022-09-30", 65, 303_707),
    Window("2022-Q4", "2022-10-01", "2022-12-31", 60, 285_500),
)
DEV_WINDOWS = (
    Window("2023-Q3", "2023-07-01", "2023-09-30", 64, 316_696),
    Window("2024-Q4", "2024-10-01", "2024-12-31", 61, 308_711),
)


def checked_path(name: str) -> Path:
    path = OUT / name
    if path.parent != OUT or path.resolve() != path:
        raise ValueError("实验文件必须位于本项目开发实验目录，不允许重解析")
    return path


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_oof() -> dict:
    manifest = json.loads(checked_path(OOF_MANIFEST).read_text(encoding="utf-8"))
    if (manifest["protocol"] != "return_path_development_oof" or manifest["pilot"]
            or manifest["rounds"] != 300 or manifest["seeds"] != list(SEEDS)
            or manifest["score_sha256"] != OOF_SHA or sha256(checked_path(OOF_SCORE)) != OOF_SHA):
        raise ValueError("折外底分与已验收清单不符")
    waves = manifest["waves"]
    entries = [(r["start"], r["end"], r["dates"], r["rows_per_seed"])
               for w in waves for r in w["score_windows"]]
    if (len(waves) != 4 or sorted(entries) != [(w.start, w.end, w.days, w.rows) for w in (*TRAIN_WINDOWS, *DEV_WINDOWS)]
            or any(not w["train_from"] <= w["max_train_exit"] <= w["fit_through"] <= TRAIN_WINDOWS[-1].end
                   or any(w["fit_through"] >= r["start"] for r in w["score_windows"]) for w in waves)):
        raise ValueError("折外训练时点、覆盖或评分日不符")
    return manifest


def read_score_pair(path: Path, column: str, window: Window) -> tuple[pd.DataFrame, dict[int, np.ndarray]]:
    frame = pd.read_parquet(path, columns=[*KEY, "seed", column],
                            filters=[("date", ">=", window.start), ("date", "<=", window.end)])
    if len(frame) != window.rows * len(SEEDS) or set(frame["seed"]) != set(SEEDS):
        raise ValueError(f"{window.name} 分数行数或种子不符")
    keys, values = None, {}
    for seed in SEEDS:
        arm = frame.loc[frame["seed"].eq(seed)].sort_values(KEY, kind="stable", ignore_index=True)
        k = arm[KEY]
        v = arm[column].to_numpy(dtype=np.float64, copy=True)
        if (len(k) != window.rows or not np.isfinite(v).all() or k.duplicated().any()
                or not k["code"].str.fullmatch(r"[0-9]{6}").fillna(False).all()
                or not k["date"].between(window.start, window.end).fillna(False).all()
                or k["date"].nunique() != window.days or (keys is not None and not keys.equals(k))):
            raise ValueError(f"{window.name} 候选键集、日数或分数不符：seed={seed}")
        keys = k
        values[seed] = v
    return keys, values


def check_deadline(deadline: float) -> None:
    if time.perf_counter() >= deadline:
        raise TimeoutError(f"rank 残差超出 {MAX_SECONDS} 秒预算，停止保存")


def slices_by_day(days: np.ndarray) -> list[slice]:
    if not len(days) or np.any(days[1:] < days[:-1]):
        raise ValueError("日组必须非空并按日期排列")
    edges = np.r_[0, np.flatnonzero(days[1:] != days[:-1]) + 1, len(days)]
    return [slice(a, b) for a, b in zip(edges[:-1], edges[1:], strict=True)]


def day_percentile(values: np.ndarray, days: np.ndarray) -> np.ndarray:
    return pd.Series(values).groupby(days, sort=False).rank(pct=True, method="average").to_numpy()


def list_targets(truth: np.ndarray, days: np.ndarray, parts: list[slice]) -> np.ndarray:
    if not np.isfinite(truth).all() or any(s.stop - s.start < TOP_K for s in parts):
        raise ValueError("ListNet 只接受有限成熟标签；每训练日须至少有五只股票")
    # 减最大值的等价写法，不依赖该日样本之外的任何收益。
    q = np.exp(TARGET_SCALE * (day_percentile(truth, days) - 1.0))
    for part in parts:
        q[part] /= q[part].sum()
    return q


def with_percentile(x: np.ndarray, pct: np.ndarray) -> np.ndarray:
    out = np.empty((len(x), WIDTHS[0]), dtype=np.float32)
    out[:, :-1] = x
    out[:, -1] = 2 * pct - 1
    return out


def new_model(seed: int) -> nn.Sequential:
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(50, 96), nn.GELU(), nn.Linear(96, 60), nn.GELU(),
                          nn.Linear(60, 16), nn.GELU(), nn.Linear(16, 1), nn.Tanh())
    nn.init.zeros_(model[-2].weight)
    nn.init.zeros_(model[-2].bias)
    if sum(p.numel() for p in model.parameters()) != PARAM_COUNT:
        raise AssertionError("实际 rank 残差参数量与设计不一致")
    return model


def fit_model(x: np.ndarray, base: np.ndarray, q: np.ndarray, parts: list[slice], *,
              seed: int, deadline: float) -> tuple[nn.Module, nn.Module, list[float]]:
    model = new_model(seed)
    zero = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    rng = np.random.default_rng(seed)
    x_t, base_t, q_t = map(torch.from_numpy, (x, base, q))
    losses = []
    for _ in range(EPOCHS):
        total = 0.0
        for i in rng.permutation(len(parts)):
            check_deadline(deadline)
            part = parts[i]
            score = base_t[part] + model(x_t[part])[:, 0].to(torch.float64)
            loss = -(q_t[part] * F.log_softmax(score, dim=0)).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_NORM, error_if_nonfinite=True)
            opt.step()
            total += loss.item()
        losses.append(total / len(parts))
    return model.eval(), zero.eval(), losses


@torch.inference_mode()
def predict_delta(model: nn.Module, x: np.ndarray, parts: list[slice]) -> np.ndarray:
    # 推理也以一整天为 batch：不让加入未来日期改变张量形状或首日结果。
    x_t = torch.from_numpy(x)
    out = np.concatenate([model(x_t[s])[:, 0].numpy() for s in parts]).astype(np.float64)
    if not np.isfinite(out).all() or np.abs(out).max() > 1.0:
        raise ValueError("残差非有限或超出上界")
    return out


def prepare_training(calendar, features, read_bars, read_features, build_labels, horizon, deadline):
    from core.models.norm import NormStats

    lo, hi = TRAIN_WINDOWS[0].start, TRAIN_WINDOWS[-1].end
    market_days = calendar[(calendar >= lo) & (calendar <= hi)]
    total_rows = sum(w.rows for w in TRAIN_WINDOWS)
    if not horizon + 1 < len(market_days) <= MAX_TRAIN_DAYS or not 0 < total_rows <= MAX_TRAIN_ROWS:
        raise ValueError("训练候选超出预算")
    check_deadline(deadline)
    bars = pd.concat([read_bars(w) for w in TRAIN_WINDOWS], ignore_index=True)
    labels = build_labels(bars, calendar, start=lo, end=hi, label_end=hi, terminal_only=True)
    del bars
    chunks, dates, truth, windows = [], [], [], []
    raw, pct = {s: [] for s in SEEDS}, {s: [] for s in SEEDS}
    target = f"r_{horizon}"
    signal_days = market_days[:-(horizon + 1)]
    for w in TRAIN_WINDOWS:
        check_deadline(deadline)
        keys, base = read_score_pair(checked_path(OOF_SCORE), "rank", w)
        days = dates_of(keys, calendar, w)
        y = align_values(keys, labels.loc[labels["date"].between(w.start, w.end)], [target])[:, 0]
        mask = np.isfinite(y)
        if (mask & (days > signal_days[-1])).any():
            raise ValueError("训练使用了成熟上界后的 R_7")
        chunks.append(read_features(w, keys, features, mask))
        dates.append(days[mask])
        truth.append(y[mask])
        for seed in SEEDS:
            raw[seed].append(base[seed][mask])
            pct[seed].append(day_percentile(base[seed], days)[mask])
        windows.append({"window": w.name, "candidate_rows": len(keys), "fit_rows": int(mask.sum()),
                        "fit_signal_days": int(pd.Index(days[mask]).nunique())})
    del labels
    x = np.concatenate(chunks)
    del chunks
    days = np.concatenate(dates)
    if not np.array_equal(np.unique(days), signal_days) or len(x) * len(SEEDS) * EPOCHS > MAX_TRAIN_ROW_PASSES:
        raise ValueError("成熟训练日不完整或训练行次超预算")
    groups = slices_by_day(days)
    q = list_targets(np.concatenate(truth), days, groups)
    normalize = NormStats.fit(x)
    ready = normalize.transform(x, block=64_000)
    meta = {"from": lo, "label_through": hi, "last_fit_signal": str(signal_days[-1]),
            "last_quote_session": str(market_days[-1]), "candidate_rows_per_seed": total_rows,
            "market_days": len(market_days), "fit_rows_per_seed": len(x), "fit_days": len(groups),
            "row_passes": len(x) * len(SEEDS) * EPOCHS, "windows": windows,
            "missing_features_by_column": dict(zip(features, (~np.isfinite(x)).sum(axis=0).tolist(), strict=True))}
    return ready, normalize, q, groups, raw, pct, meta


def dates_of(keys: pd.DataFrame, calendar: np.ndarray, window: Window) -> np.ndarray:
    days = keys["date"].to_numpy(dtype=str)
    if not np.array_equal(pd.unique(days), calendar[(calendar >= window.start) & (calendar <= window.end)]):
        raise ValueError(f"{window.name} 底分不覆盖完全相同的市场日历")
    return days


def align_values(keys: pd.DataFrame, rows: pd.DataFrame, columns: list[str], *, mask=None, dtype=float):
    joined = keys.merge(rows[[*KEY, *columns]], on=KEY, how="left", validate="one_to_one", indicator=True)
    if not joined["_merge"].eq("both").all() or not joined[KEY].equals(keys):
        raise ValueError("折外候选与快照或标签主键错位；不允许静默删除")
    return joined.loc[mask if mask is not None else slice(None), columns].to_numpy(dtype=dtype, na_value=np.nan)


def run(writer, deadline: float) -> dict:
    # 此模块的协议与分数读入可在原引擎进程复用；仅训练进程加载研究侧 config/core。
    from config import pipeline as cfg
    from scripts.experiments.return_path_labels import BAR_COLUMNS, HORIZON, build_return_paths
    from scripts.experiments.return_path_oof import WAVES, read_window, validate_waves
    from scripts.experiments.return_path_probe import _paired_topk_trace, _read_dev_inputs, _report_pairs

    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    pa.set_cpu_count(THREADS)
    validate_waves(WAVES)
    if not TRAIN_WINDOWS[-1].end <= cfg.SPLIT["train_end"] < DEV_WINDOWS[0].start <= DEV_WINDOWS[-1].end <= cfg.SPLIT["val_end"]:
        raise ValueError("rank 残差超出开发期协议")
    manifest = verify_oof()
    calendar, features = _read_dev_inputs()
    if len(features) != WIDTHS[0] - 1 or manifest["features"][:len(features)] != features:
        raise ValueError("POOL 特征顺序与已验收底分不符")

    def read_bars(w):
        return read_window(cfg.CLEAN_DIR, "daily", list(BAR_COLUMNS), w.start, w.end)

    def read_features(w, keys, cols, mask=None):
        rows = read_window(cfg.FEATURES_DIR, "features", [*KEY, *cols], w.start, w.end)
        return align_values(keys, rows, cols, mask=mask, dtype=np.float32)

    start = time.perf_counter()
    x, norm, q, parts, raw, pct, train = prepare_training(
        calendar, features, read_bars, read_features, build_return_paths, HORIZON, deadline)
    print(f"[train data] {train['fit_rows_per_seed']:,} rows / {len(parts)} dates; "
          f"prepare={time.perf_counter() - start:.2f}s", file=sys.stderr, flush=True)
    models, fit = {}, {}
    for seed in SEEDS:
        s = str(seed)
        t0 = time.perf_counter()
        model, zero, losses = fit_model(with_percentile(x, np.concatenate(pct.pop(seed))),
                                        np.concatenate(raw.pop(seed)), q, parts, seed=seed, deadline=deadline)
        models[seed] = (model, zero)
        fit[s] = {"epoch_mean_listnet_loss": losses, "fit_seconds": round(time.perf_counter() - t0, 3)}
        print(f"[fit {seed}] {fit[s]['fit_seconds']:.2f}s", file=sys.stderr, flush=True)
    del x, q, parts

    windows, paired = {}, {str(seed): [] for seed in SEEDS}
    for w in DEV_WINDOWS:
        t0 = time.perf_counter()
        check_deadline(deadline)
        if not 0 < w.days <= MAX_VAL_DAYS or not 0 < w.rows <= MAX_VAL_ROWS:
            raise ValueError("开发段超出候选预算")
        keys, base = read_score_pair(checked_path(OOF_SCORE), "rank", w)
        days = dates_of(keys, calendar, w)
        parts = slices_by_day(days)
        xv = norm.transform(read_features(w, keys, features), block=64_000)
        scores, per_seed = {}, {}
        for seed, (net, zero) in models.items():
            b = base[seed]
            v = with_percentile(xv, day_percentile(b, days))
            zero_delta = predict_delta(zero, v, parts)
            delta = predict_delta(net, v, parts)
            prefix = predict_delta(net, v[parts[0]], [parts[0]])
            s = b + delta
            if np.any(zero_delta != 0) or not np.array_equal(b + zero_delta, b):
                raise AssertionError("实际 MLP 零头未精确复现冻结底分")
            if not np.array_equal(prefix, delta[parts[0]]) or not np.isfinite(s).all():
                raise AssertionError("孤立首日与整段评分不一致或分数无效")
            scores[seed] = s
            per_seed[str(seed)] = {"zero_exact": True, "first_day_prefix_exact": True,
                                   "abs_delta_p50_p95_p99_max": np.quantile(np.abs(delta), [0.5, 0.95, 0.99, 1]).tolist(),
                                   "abs_delta_at_least_0_99": int((np.abs(delta) >= 0.99).sum())}
            if writer is not None:
                writer.write_table(pa.Table.from_pandas(keys.assign(seed=seed, score=s), schema=SCORE_SCHEMA,
                                                       preserve_index=False), row_group_size=65_536)
        # 只有全部分数确定后才读取开发标签；末 8 日分数仍保存给引擎。
        eval_days = pd.unique(days)[:-(HORIZON + 1)]
        select = days <= eval_days[-1]
        labels = build_return_paths(read_bars(w), calendar, start=w.start, end=str(eval_days[-1]),
                                    label_end=w.end, terminal_only=True)
        outcome = keys.loc[select].reset_index(drop=True).copy()
        col = f"r_{HORIZON}"
        outcome[col] = align_values(outcome, labels, [col])[:, 0]
        for seed in SEEDS:
            pair = _paired_topk_trace(outcome, base[seed][select], scores[seed][select], k=TOP_K, market_days=eval_days)
            paired[str(seed)].append(pair)
            per_seed[str(seed)]["top5"] = _report_pairs([pair])
        windows[w.name] = {"start": w.start, "end": w.end, "label_through": w.end,
                           "days": w.days, "rows_per_seed": w.rows, "proxy_days": len(eval_days),
                           "mature_r7_rows": int(outcome[col].notna().sum()), "seeds": per_seed,
                           "seconds": round(time.perf_counter() - t0, 3)}
        print(f"[score {w.name}] {w.rows:,} rows/seed / {w.days} dates", file=sys.stderr, flush=True)
    return {"protocol": PROTOCOL, "oof_score_sha256": OOF_SHA, "features": features, "seeds": list(SEEDS),
            "widths": list(WIDTHS), "parameters": PARAM_COUNT, "epochs": EPOCHS, "threads": THREADS,
            "lr": LR, "weight_decay": WEIGHT_DECAY, "grad_norm_clip": GRAD_NORM, "target_scale": TARGET_SCALE,
            "delta_limit": 1.0, "horizon": HORIZON, "torch": str(torch.__version__), "train": train,
            "fit": fit, "windows": windows, "combined_proxy_by_seed": {s: _report_pairs(p) for s, p in paired.items()},
            "score_rows": len(SEEDS) * sum(w.rows for w in DEV_WINDOWS),
            "code_sha256": sha256(Path(__file__).resolve())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--save-result", action="store_true", help="保存开发期分数与清单，拒绝覆盖")
    args = ap.parse_args(argv)
    out_score, out_fit = checked_path(SCORE_FILE), checked_path(FIT_FILE)
    if args.save_result and (out_score.exists() or out_fit.exists()):
        raise FileExistsError("rank 残差结果已存在；复跑请不带 --save-result")
    t0 = time.perf_counter()
    deadline = t0 + MAX_SECONDS
    with (tempfile.TemporaryDirectory(dir=OUT, prefix=".rank_residual_") if args.save_result else nullcontext()) as tmp:
        staged = Path(tmp) / SCORE_FILE if tmp else None
        with (pq.ParquetWriter(staged, SCORE_SCHEMA, compression="zstd") if staged else nullcontext()) as writer:
            report = run(writer, deadline)
        if staged is not None:
            if pq.ParquetFile(staged).metadata.num_rows != report["score_rows"]:
                raise ValueError("残差分数落盘行数与协议不符")
            for w in DEV_WINDOWS:
                raw_keys, base = read_score_pair(checked_path(OOF_SCORE), "rank", w)
                saved_keys, saved = read_score_pair(staged, "score", w)
                if not raw_keys.equals(saved_keys) or any(np.abs(saved[s] - base[s]).max() > 1.0 + 1e-12 for s in SEEDS):
                    raise ValueError("落盘残差候选或幅度与协议不符")
            report["score_sha256"] = sha256(staged)
        report["elapsed_seconds"] = round(time.perf_counter() - t0, 3)
        payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        check_deadline(deadline)
        if staged is not None:
            manifest = Path(tmp) / FIT_FILE
            manifest.write_text(payload + "\n", encoding="utf-8")
            if out_score.exists() or out_fit.exists():
                raise FileExistsError("rank 残差结果已存在，拒绝覆盖")
            check_deadline(deadline)
            staged.rename(out_score)
            manifest.rename(out_fit)
    print(payload)
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    raise SystemExit(main())
