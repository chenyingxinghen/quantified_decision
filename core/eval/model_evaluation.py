"""统一评估入口：分数输入与三个估计量的编排；生产执行在独立进程。

三层尺共用一份分数契约（`date/code/score`，全截面或 TopK 显式声明）：
`evaluate_tilt` 选型主尺、`evaluate_ruler` 旧事件尺、`evaluate_account` 原引擎闸门。
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from config import pipeline as cfg
from core.eval.ruler import COST_RT, TOP_K, eval_causal_candidates, load_ruler
from core.eval.tilt import evaluate_tilt

KEYS = ["date", "code"]
RANK_MODEL = "rank_gbdt_causal"
RANK_SEEDS = (7, 27)


@dataclass(frozen=True)
class EvaluationWindow:
    start: str
    end: str

    def __post_init__(self):
        for value in (self.start, self.end):
            if date.fromisoformat(value).isoformat() != value:
                raise ValueError("日期必须为 YYYY-MM-DD")
        if not self.start <= self.end <= cfg.SPLIT["val_end"]:
            raise ValueError(f"窗口须按起止日期排列，并在开发期结束日 {cfg.SPLIT['val_end']} 以内；OOS 不可重跑")

    @property
    def years(self) -> tuple[int, ...]:
        return tuple(range(int(self.start[:4]), int(self.end[:4]) + 1))


def development_path(path: str | Path) -> Path:
    source = Path(path)
    resolved = source.resolve()
    if any(re.search(r"(?:^|[_.-])oos(?:$|[_.-])", p, re.IGNORECASE)
           for p in (*source.parts, *resolved.parts)):
        raise ValueError(f"禁止读取或写入 OOS 隔离目录或具名产物：{resolved}")
    return resolved


@dataclass
class ScoredModel:
    name: str
    scores: pd.DataFrame
    source: dict
    coverage: str = "full"

    def __post_init__(self):
        if self.coverage not in {"full", "top-k"}:
            raise ValueError("分数覆盖只能为 full 或 top-k")
        d = self.scores
        if list(d.columns) != [*KEYS, "score"] or d.empty:
            raise ValueError(f"{self.name} 必须提供非空 date/code/score")
        if d.duplicated(KEYS).any():
            raise ValueError(f"{self.name} 存在重复的 (date, code)")
        if not d["code"].str.fullmatch(r"[0-9]{6}").fillna(False).all():
            raise ValueError(f"{self.name} 的 code 必须保留 A 股六位代码和前导零")
        dates = d["date"].drop_duplicates()
        if dates.isna().any() or any(date.fromisoformat(dt).isoformat() != dt for dt in dates):
            raise ValueError(f"{self.name} 的 date 必须为 YYYY-MM-DD")
        if not np.isfinite(d["score"].to_numpy(dtype=np.float64)).all():
            raise ValueError(f"{self.name} 存在非有限模型分数")

    def describe(self) -> dict:
        sizes = self.scores.groupby("date", sort=False).size()
        return {"source": self.source, "coverage": self.coverage, "score_rows": len(self.scores),
                "score_days": len(sizes), "min_daily_candidates": int(sizes.min()),
                "max_daily_candidates": int(sizes.max())}


def read_score_table(path: str | Path, window: EvaluationWindow, *, score_column: str | None = None,
                     seed: int | None = None, coverage: str | None = None) -> ScoredModel:
    """Read only requested keys, score and seed. Preserve row order for legacy score ties."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    src = development_path(path)
    if src.suffix.lower() != ".parquet":
        raise ValueError("分数文件必须是 Parquet")
    schema = pq.read_schema(src)
    cols = set(schema.names)
    production_topk = {"prob", "rank"} <= cols
    field = score_column or ("prob" if production_topk else "score")
    if field in {"date", "code", "seed"} or not {*KEYS, field} <= cols:
        raise ValueError(f"分数文件缺少 date/code/{field}，或分数字段无效")
    if production_topk and (field == "rank" or coverage == "full"):
        raise ValueError("生产 TopK 的 rank 是名次，必须用 prob 打分且不可声明为全截面")
    scope = coverage or ("top-k" if production_topk else "full")
    dtype = schema.field("date").type
    lo, hi = window.start, window.end
    if pa.types.is_date(dtype):
        lo, hi = date.fromisoformat(lo), date.fromisoformat(hi)
    elif not (pa.types.is_string(dtype) or pa.types.is_large_string(dtype)):
        raise ValueError("分数表日期必须为 ISO 日期字符串或 Parquet date")
    filters = [("date", ">=", lo), ("date", "<=", hi)]
    columns = [*KEYS, field]
    if "seed" in cols:
        columns.append("seed")
        if seed is not None:
            filters.append(("seed", "=", seed))
    elif seed is not None:
        raise ValueError("指定 seed 但分数文件没有 seed 列")
    d = pd.read_parquet(src, columns=columns, filters=filters)
    if "seed" in d and not d.empty:
        if d["seed"].isna().any() or d["seed"].nunique() != 1:
            raise ValueError("分数表包含多个或缺失的 seed，请明确指定单个 seed")
        seed = int(d["seed"].iloc[0])
    source = {"kind": "parquet", "path": str(src), "score_column": field, "seed": seed}
    scores = d[[*KEYS, field]].rename(columns={field: "score"}).copy()
    scores["date"] = scores["date"].astype(str)
    scores["code"] = scores["code"].astype(str)
    scores["score"] = pd.to_numeric(scores["score"], errors="raise").astype(float)
    return ScoredModel(src.stem, scores, source, scope)


def score_rank_bundles(paths: list[Path], window: EvaluationWindow) -> list[ScoredModel]:
    """Use the old 62 panel/normalization, sharing each annual panel across model bundles."""
    from core.data.panels import RANK_EXTRA_COLS, load_rank_panel, rank_pool_columns
    from core.models.artifact import load_bundle

    development_path(cfg.META_DIR / "feature_whitelist.csv")
    bundles = []
    for path in paths:
        path = development_path(path)
        if (path / "model.pt").exists() or not development_path(path / "model.txt").is_file():
            raise ValueError("直接读取仅支持研究 Rank LightGBM 包；其他模型请提供已导出分数")
        for file in ("manifest.json", "norm.json", "metrics.json"):
            development_path(path / file)
        bundle = load_bundle(path)
        if not bundle["manifest"]["model"].startswith("rank_"):
            raise ValueError(f"不是研究 Rank 模型包：{path}")
        bundles.append(bundle)
    if not bundles:
        return []
    pool_columns = rank_pool_columns()
    parts: list[list[pd.DataFrame]] = [[] for _ in bundles]
    for year in window.years:
        for folder, prefix in ((cfg.FEATURES_DIR, "features"), (cfg.FEATURES_DIR, "factors"),
                               (cfg.SAMPLES_DIR, "rank_index")):
            development_path(folder / f"{prefix}_{year}.parquet")
        print(f"[rank panel] {year}，复用给 {len(bundles)} 个模型", file=sys.stderr, flush=True)
        panel = load_rank_panel((year,), feature_cols=pool_columns, only_events=False, extra_cols=RANK_EXTRA_COLS)
        panel = panel.loc[panel["date"].between(window.start, window.end)]
        if panel.empty:
            continue
        keys = panel[KEYS].astype(str)
        for b, chunks in zip(bundles, parts, strict=True):
            x = b["norm"].transform(panel[b["features"]].to_numpy(float))
            chunks.append(keys.assign(score=b["booster"].predict(x)))
            del x
        del panel, keys
    if not parts[0]:
        raise ValueError("窗口内无研究模型候选")
    return [ScoredModel(f"{b['manifest']['model']}_s{b['manifest']['seed']}", pd.concat(chunks, ignore_index=True),
                        {"kind": "research_lightgbm", "path": b["dir"], "seed": b["manifest"]["seed"]})
            for b, chunks in zip(bundles, parts, strict=True)]


def _check_models(models: list[ScoredModel], window: EvaluationWindow) -> None:
    if len({m.name for m in models}) != len(models):
        raise ValueError("模型名称重复")
    for m in models:
        if not m.scores["date"].between(window.start, window.end).all():
            raise ValueError(f"{m.name} 含窗口外分数")


def evaluate_ruler(window: EvaluationWindow, models: list[ScoredModel], *,
                   full_pool: bool = False, reps: int = 1000) -> dict:
    if not models or reps < 1:
        raise ValueError("因果尺需要模型分数和正的随机重复次数")
    _check_models(models, window)
    if not full_pool and any(m.coverage != "full" for m in models):
        raise ValueError("TopK 截断分数请用 --pool eligible，不得作为完整已评分池")
    for year in window.years:
        development_path(cfg.LABELS_CAUSAL_DIR / f"labels_causal_{year}.parquet")
    labels = load_ruler("causal", years=window.years)
    labels = labels.loc[labels["date"].between(window.start, window.end)]
    results = {}
    for m in models:
        metrics = eval_causal_candidates(labels, m.scores.rename(columns={"score": "rank"}), reps,
                                         full_pool=full_pool)
        if not metrics["days"]:
            raise ValueError(f"{m.name} 无可评估的因果事件")
        results[m.name] = {**m.describe(), "metrics": metrics}
    return {"protocol": "causal_ruler_full_eligible" if full_pool else "causal_ruler_scored",
            "spec": {**asdict(window), "data_dir": str(cfg.DATA_DIR), "cost_round_trip": COST_RT,
                     "top_k": TOP_K, "random_reps": reps, "random_seed": 7, "return_unit": "fraction"},
            "models": results}


def evaluate_account(window: EvaluationWindow, models: list[ScoredModel], *, production_root: Path,
                     production_model: Path | None = None, cache_dir: Path | None = None,
                     max_positions: int, buy_cost: float, sell_cost: float, min_confidence: float | None = None,
                     benchmark: bool = True, max_quote_rows: int = 4_000_000, timeout: int = 600) -> dict:
    _check_models(models, window)
    if not models and production_model is None:
        raise ValueError("账户回放需要模型包或分数表")
    if any(m.coverage != "full" for m in models):
        raise ValueError("账户回放需要完整当日候选，不接受 TopK 截断导出")
    if max_positions < 1 or max_quote_rows < 1 or timeout < 1 or not all(0 <= x < 1 for x in (buy_cost, sell_cost)):
        raise ValueError("仓位/行数/超时必须为正；单边费率须在 [0,1) 内")
    if min_confidence is not None and (production_model is None or not 0 <= min_confidence <= 100):
        raise ValueError("min-confidence 仅适用原生生产策略，范围 0–100")
    if cache_dir is not None and production_model is None:
        raise ValueError("cache-dir 仅适用原生生产策略")
    root = development_path(production_root)
    if not (root / "core" / "backtest" / "engine.py").is_file():
        raise FileNotFoundError(f"未找到原项目回测引擎：{root}")
    model = development_path(root / production_model) if production_model is not None else None
    cache = development_path(root / cache_dir) if cache_dir is not None else None
    if model is not None and (not model.exists() or (model.is_file() and model.suffix.lower() != ".pkl")):
        raise ValueError(f"生产模型必须是已有的可信 .pkl 或模型目录：{model}")
    if model is not None and f"production:{model.name}" in {m.name for m in models}:
        raise ValueError("生产模型和分数表名称重复")
    worker = Path(__file__).with_name("_production_worker.py")
    # Temporary IPC tables only; the native worker never imports the research core/config packages.
    with TemporaryDirectory(prefix="quant_eval_") as tmp:
        sources = []
        for i, m in enumerate(models):
            path = Path(tmp) / f"scores_{i}.parquet"
            m.scores.to_parquet(path, index=False)
            sources.append({"name": m.name, "table": str(path), **m.describe()})
        request = {**asdict(window), "root": str(root), "scores": sources, "model": str(model) if model else None,
                   "cache_dir": str(cache) if cache else None, "max_positions": max_positions,
                   "buy_cost": buy_cost, "sell_cost": sell_cost, "min_confidence": min_confidence,
                   "benchmark": benchmark, "max_quote_rows": max_quote_rows}
        env = {k: v for k, v in os.environ.items() if k not in {"MLFS_DEBUG_RANK", "MLFS_DEBUG_TOPN"}}
        try:
            proc = subprocess.run([sys.executable, "-I", "-X", "utf8", "-B", str(worker)], cwd=root,
                                  input=json.dumps(request), stdout=subprocess.PIPE, encoding="utf-8",
                                  env=env, timeout=timeout, check=False)
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f"原引擎回放超过 {timeout} 秒预算") from exc
        if proc.returncode:
            raise RuntimeError(f"原引擎回放失败（退出码 {proc.returncode}，详见上方诊断）")
        return json.loads(proc.stdout)


def json_result(value) -> str:
    """Keep engine field names/units; undefined legacy infinities/NaNs become JSON null."""
    def clean(v):
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [clean(x) for x in v]
        if isinstance(v, float) and not math.isfinite(v):
            return None
        return v

    return json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False)
