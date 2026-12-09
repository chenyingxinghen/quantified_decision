from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from config import labels as lb
from config import models as mcfg
from config import pipeline as cfg
from core.data.calendar import trading_calendar
from core.eval.execution import simulate_trades
from core.eval.metrics import rank_ic
from core.models import NormStats, TrainSpec, build_group_model, build_model
from core.models.losses import huber_ndcg, lambda_ndcg, relevance
from core.models.trainer import batch_indices, fit_model, predict
from scripts.models import train_stage_keypoint_causal as keypoint
from scripts.models.common import SMOKE_WINDOW, date_masks, make_walkforward, sample_days


def batches() -> dict:
    dates = np.array(["01", "02", "01", "03", "02", "01", "01"])
    groups = list(batch_indices(len(dates), 2, dates))
    # 新口径：整天打包（target=batch_size×DAY_PACK=16 > 7），但天与天之间仍不切分
    assert [g.tolist() for g in groups] == [[0, 2, 5, 6, 1, 4, 3]]
    big = np.repeat(np.arange(20), 600)
    packed = list(batch_indices(len(big), 512, big))
    assert len(packed) > 1
    total = np.bincount(big)
    for g in packed:                                   # rank 任一天不得跨两个 batch
        day_counts = np.unique(big[g], return_counts=True)
        assert all(c == total[d] for d, c in zip(*day_counts))
    np.testing.assert_array_equal(np.concatenate(packed), np.arange(len(big)))
    d = pd.DataFrame({"date": dates, "row": np.arange(len(dates))})
    s = sample_days(d, 4)
    assert s["row"].tolist() == d[d["date"].isin(s["date"])]["row"].tolist()
    rows = list(batch_indices(7, 2))
    assert np.concatenate([np.arange(7)[r] for r in rows]).tolist() == list(range(7))
    return {"rank_whole_day_sizes": [len(g) for g in packed], "row_batches_cover_all_rows": True}


def normalization() -> dict:
    train = np.array([[1.0, np.nan], [2.0, 4.0], [3.0, 4.0]])
    val = np.array([[1000.0, 10.0], [np.nan, 4.0]])
    stats = NormStats.fit(train)
    stored = stats.to_dict()
    assert stored["median"] == [2.0, 4.0]
    reloaded = NormStats.from_dict(json.loads(json.dumps(stored)))
    for x in (train, val, val * -10):
        np.testing.assert_array_equal(stats.transform(x), reloaded.transform(x))
    assert stored == stats.to_dict() and np.isfinite(stats.transform(val)).all()
    return {"train_median": stored["median"], "reloaded_inference_exact": True}


def loss() -> dict:
    target = torch.tensor([-.1, 0., .01, .01, .06, .1])
    rel = relevance(target)
    assert rel.tolist() == [0, 0, 2, 2, 3, 4]
    reversed_scores = (-target).requires_grad_()
    perfect_scores = target.clone().requires_grad_()
    rank_loss = lambda_ndcg(reversed_scores, rel)
    assert rank_loss > lambda_ndcg(perfect_scores, rel)
    grad = torch.autograd.grad(rank_loss, reversed_scores)[0]
    assert torch.isfinite(grad).all() and grad[0] > 0 and grad[-1] < 0
    empty = lambda_ndcg(perfect_scores, torch.zeros_like(rel))
    assert torch.count_nonzero(torch.autograd.grad(empty, perfect_scores)[0]) == 0
    assert torch.isfinite(huber_ndcg(perfect_scores[:, None], target[:, None]))
    return {"relevance": rel.tolist(), "wrong_order_gradient": grad.tolist()}


def synthetic() -> dict:
    torch.set_num_threads(min(4, torch.get_num_threads()))
    rng = np.random.default_rng(7)
    raw = rng.uniform(-1, 1, (1152, 3)).astype(np.float32)
    norm = NormStats.fit(raw[:960])
    x = norm.transform(raw)
    xtr, xva = x[:960], x[960:]
    results = {}
    groups, classes = len(lb.KEYPOINT_SCALES), len(lb.KEYPOINT_CLASSES)
    codes = np.where(raw > 1 / 3, 1, np.where(raw < -1 / 3, 2, 0))
    # 三个独立的信号、软目标；用最差尺度作判据，避免一个好组掩盖坏组。
    soft = (.9 * np.eye(classes, dtype=np.float32)[codes] + .1 / classes).reshape(-1, groups * classes)
    cases = {
        "linear": (raw[:, 0] - .3 * raw[:, 1], None, F.mse_loss, False),
        "interaction": (raw[:, 0] * raw[:, 1], None, F.mse_loss, False),
        "monotone_rank": (.04 * raw[:, 0], np.arange(len(x)) // 32, huber_ndcg, False),
        keypoint.MODEL: (soft, None, keypoint.group_soft_ce, True),
    }
    for name, (y, dates, loss_fn, grouped) in cases.items():
        seed_results = {}
        for seed in mcfg.SEEDS:
            params = dict(seed=seed, d_model=24, n_layers=1, dim_feedforward=48, dropout=0.0)
            model = (build_group_model(x.shape[1], groups, classes, **params) if grouped
                     else build_model(x.shape[1], **params))
            train_dates, val_dates = (None, None) if dates is None else (dates[:960], dates[960:])
            grads = []
            history = fit_model(model, xtr, y[:960], TrainSpec(epochs=mcfg.TRANSFORMER["epochs"], batch_size=64,
                                                              lr=.003, patience=8, pack_days=1, shuffle=grouped),
                                loss_fn, xva, y[960:], dates=train_dates, val_dates=val_dates, grad_norms=grads)
            p = predict(model, xva)
            scores = {}
            if grouped:
                correct = p.reshape(-1, groups, classes).argmax(axis=2) == codes[960:]
                scores = dict(zip(lb.KEYPOINT_SCALES, correct.mean(axis=0).tolist()))
            score = min(scores.values()) if grouped else rank_ic(p, y[960:])
            seed_results[str(seed)] = {"score": score, "threshold": .65 if grouped else .85,
                                       "grad_steps": len(grads), "grad_min": min(grads), "grad_max": max(grads),
                                       "initial_loss": history[0], "last_loss": history[-1]}
            if grouped:
                seed_results[str(seed)]["per_scale_accuracy"] = scores
        results[name] = seed_results
    return results


def gradients(results: dict) -> dict:
    ok = all(r["grad_steps"] == 100 and 1e-8 < r["grad_min"] <= r["grad_max"] < 100
             and 0 <= r["last_loss"] < 0.95 * r["initial_loss"]
             for seeds in results.values() for r in seeds.values())
    return {"ok": ok, "synthetic_cases": results}


def recovery(results: dict) -> dict:
    return {"ok": all(r["score"] >= r["threshold"] for seeds in results.values() for r in seeds.values()),
            "synthetic_cases": results}


def _finite_range(value, lower: float, upper: float) -> bool:
    return type(value) in (int, float) and np.isfinite(value) and lower <= value <= upper


def _keypoint_smoke_evidence(report: dict) -> dict:
    expected_cols = [f"y{s}_{c}" for s in lb.KEYPOINT_SCALES for c in lb.KEYPOINT_CLASSES]
    if (report["model"] != keypoint.MODEL or report["stage"] != "stage-v2-train_smoke"
            or report["features"] != keypoint.FEATS + keypoint.BASE_FEATURE_COLS
            or report["soft_cols"] != expected_cols or tuple(report["window"]) != SMOKE_WINDOW
            or report["spec"]["epochs"] != 1 or report["spec"]["shuffle"] is not True):
        raise ValueError("因果关键点 smoke 的入口、训练规格或 S/M/L × N/U/D 列不匹配")
    splits = report["splits"]
    if set(splits) != {"train", "val"}:
        raise ValueError("因果关键点报告缺少 Train/Val 样本证据")
    for split, side in splits.items():
        lo, hi, rows = side["start"], side["end"], side["rows"]
        if (not SMOKE_WINDOW[0] <= lo <= hi <= SMOKE_WINDOW[1]
                or type(rows) is not int or not 0 < rows <= keypoint.SMOKE_ROWS[split]
                or (hi > cfg.SPLIT["train_end"] if split == "train"
                    else not cfg.SPLIT["train_end"] < lo <= hi <= cfg.SPLIT["val_end"])):
            raise ValueError(f"因果关键点 {split} 样本跨界、为空或超出预算")
    n_val = splits["val"]["rows"]
    max_sum_error, null_auc = {}, {}
    for seed, row in report["seeds"].items():
        losses, output, scale_rows = row["loss_history"], row["output"], row["per_scale"]
        error = output["max_group_sum_error"]
        if (len(losses) != 1 or not _finite_range(losses[0], 0, np.inf)
                or output["shape"] != [n_val, len(expected_cols)]
                or not _finite_range(error, 0, keypoint.PROB_SUM_ATOL)
                or set(scale_rows) != set(lb.KEYPOINT_SCALES)):
            raise ValueError(f"seed {seed} 的单 epoch 损失、输出形状或逐组概率和不合法")
        max_sum_error[seed], null_auc[seed] = error, []
        for scale, metrics in scale_rows.items():
            tol = max(5, report["r_by_scale"][scale])
            for side in ("U", "D"):
                count = metrics[f"n_true_{side}"]
                auc = metrics[f"auc_{side}_vs_rest"]
                needed = (f"ap_{side}", f"recall_{side}_topk_tol{tol}",
                          f"precision_{side}_topk_tol{tol}", f"recall_{side}_random")
                if (type(count) is not int or not 0 < count < n_val
                        or not all(_finite_range(metrics[f], 0, 1) for f in needed)):
                    raise ValueError(f"seed {seed} {scale}/{side} 的类别覆盖或评估字段不合法")
                if min(count, n_val - count) < keypoint.AUC_MIN_CLASS_COUNT:
                    if auc is not None:
                        raise ValueError(f"seed {seed} {scale}/{side} 样本不足时 AUC 应为 null")
                    null_auc[seed].append(f"{scale}/{side}")
                elif not _finite_range(auc, 0, 1):
                    raise ValueError(f"seed {seed} {scale}/{side} 缺少可计算的 AUC")
    return {"splits": splits, "output_columns": expected_cols, "max_group_sum_error": max_sum_error,
            "auc_skipped_low_support": null_auc}


def _validate_smoke_report(name: str, report: dict, fields: tuple[str, ...]) -> dict:
    seeds, features = report["seeds"], report["features"]
    norm = NormStats.from_dict(report["norm"])
    if (set(seeds) != set(map(str, mcfg.SEEDS)) or not features or len(set(features)) != len(features)
            or not all(a.shape == (len(features),) and np.isfinite(a).all()
                       for a in (norm.median, norm.iqr, norm.mean, norm.std))
            or not (np.all(norm.iqr > 0) and np.all(norm.std > 0))):
        raise ValueError("seed、特征或归一化统计量不合法")
    evidence = {"feature_count": len(features), "seeds": sorted(seeds, key=int)}
    if name == keypoint.MODEL:
        return evidence | _keypoint_smoke_evidence(report)
    if (report["stage"] != "B-smoke"
            or not all(np.isfinite(row[f]) for row in seeds.values() for f in (*fields, "loss_last"))):
        raise ValueError(f"{name} 的 B-smoke 标记或指标不合法")
    return evidence


def smoke() -> dict:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    reports = {}
    metrics = {"market": ("ic",), "industry": ("ic",), "rank": ("ndcg@5", "rank_ic"),
               keypoint.MODEL: ()}
    for name, fields in metrics.items():
        args = [sys.executable, "-u", f"scripts/models/train_{name}.py", "--smoke", "--device", "cpu",
                "--seeds", *map(str, mcfg.SEEDS)]
        if name in ("market", "industry"):
            args += ["--mode", "train"]
        if name == keypoint.MODEL:
            args += ["--amp", "off"]
        path = cfg.META_DIR / f"{name}_train_smoke.json"
        before = path.stat().st_mtime_ns if path.exists() else None
        start = perf_counter()
        try:
            proc = subprocess.run(args, cwd=cfg.ROOT, env=env, capture_output=True, text=True,
                                  encoding="utf-8", errors="replace", timeout=120, check=False)
        except subprocess.TimeoutExpired:
            reports[name] = {"ok": False, "seconds": round(perf_counter() - start, 2), "error": "smoke 超时"}
            continue
        elapsed = round(perf_counter() - start, 2)
        if proc.returncode or not path.exists() or path.stat().st_mtime_ns == before:
            reports[name] = {"ok": False, "seconds": elapsed, "exit_code": proc.returncode,
                             "error": "训练失败或未产生新报告", "output": (proc.stdout + proc.stderr)[-3000:]}
            continue
        try:
            evidence = _validate_smoke_report(name, json.loads(path.read_text(encoding="utf-8")), fields)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            reports[name] = {"ok": False, "seconds": elapsed, "report": path.name, "error": str(exc)}
            continue
        reports[name] = {"ok": True, "seconds": elapsed, "report": path.name, **evidence}
    return {"ok": all(r["ok"] for r in reports.values()), "window": SMOKE_WINDOW,
            "epochs_per_seed": 1, "models": reports}


def costs() -> dict:
    config = inspect.signature(simulate_trades).parameters
    assert all(config[key].default is inspect.Parameter.empty for key in ("buy_cost", "sell_cost"))
    shape = (3, 1)
    yes = np.ones(shape, dtype=bool)
    board = SimpleNamespace(nav=np.array([[.9], [1.], [1.1]]), buyable=yes, sellable=yes, tradable=yes,
                            in_topk=np.array([[True], [False], [False]]), exit_rank=lambda *_: 2)
    args = {"k": 1, "mode": "C", "h_protect": 0, "score": np.ones(shape), "score_order": True}
    got = simulate_trades(board, buy_cost=.0008, sell_cost=.0013, **args)["trades"]
    zero = simulate_trades(board, buy_cost=0., sell_cost=0., **args)["trades"]
    assert len(got) == len(zero) == 1
    np.testing.assert_allclose([got[0]["ret_net"], zero[0]["ret_net"]], [1.1 * (1 - .0013) / (1 + .0008) - 1, .1])
    return {"buy_cost": .0008, "sell_cost": .0013, "net_return": got[0]["ret_net"],
            "scope": "existing execution simulation; combination layer is not run"}


def windows() -> dict:
    cal = pd.Series(trading_calendar())
    cal = cal[cal <= cfg.SPLIT["val_end"]].reset_index(drop=True)
    mask = date_masks(cal)
    assert not (mask["train"] & mask["val"]).any() and cal[mask["val"]].min() >= "2023-01-01"
    result = {}
    for name in mcfg.TASKS:
        expanding = name in ("market", "industry")
        walk = make_walkforward(cal, name, train_window_days=None if expanding else 252)
        folds = list(walk.splits())
        assert len(folds) == 2
        lengths = []
        for year, train, test, cutoff in folds:
            assert cal.iloc[train[-1]] == cutoff and cal.iloc[test[0]].startswith(str(year))
            assert test[0] - train[-1] - 1 == walk.spec.purge_days
            lengths.append(len(train))
        assert (lengths[1] > lengths[0]) if expanding else (lengths == [252, 252])
        result[name] = {"kind": "expanding" if expanding else "rolling", "training_days": lengths}
    return {"folds": result, "rolling_days_fixture": 252}
