"""在 T 日可交易全池上复用封存四目标分数，不依赖未来标签或执行结果。"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from config import pipeline as cfg
from core.eval.fold_archive import file_sha, read_json
from core.eval.model_evaluation import development_path
from core.models import artifact
from core.models.trainer import predict

_KEYS = ["date", "code"]
_RANK_BLOCK = 100_000
_RANK_TREES = 300
_SCALES = ("S", "M", "L")
_CLASSES = ("N", "U", "D")
_STAGE_COLUMNS = [f"stage_{s}{c}" for s in _SCALES for c in _CLASSES[1:]]

# 固定开发试验使用的原权重，不能随 latest() 或后续训练漂移。
_SEALED = {
    "rank": ("rank_gbdt_causal", {7: "20261207_193406", 27: "20261207_193542"}),
    "market": ("market", {7: "20261206_123559", 27: "20261206_123603"}),
    "industry": ("industry", {7: "20261206_131350", 27: "20261206_131421"}),
    "stage": ("stage_keypoint", {7: "20261207_003917", 27: "20261207_010406"}),
}


def _check_manifest(path: Path, manifest: dict, seed: int, **expected) -> None:
    for field, value in {"model": path.parent.name, "seed": seed, **expected}.items():
        if manifest.get(field) != value:
            raise ValueError(f"{path}: manifest {field}={manifest.get(field)!r}, expected {value!r}")


def _load_bundle(path: Path, seed: int, backend: str, **expected) -> dict:
    bundle = artifact.load_bundle(path)
    _check_manifest(path, bundle["manifest"], seed, backend=backend, **expected)
    features = bundle["features"]
    n = len(features)
    if (bundle["backend"] != backend or not n or len(set(features)) != n
            or set(_KEYS) & set(features) or bundle["manifest"]["features"] != n):
        raise ValueError(f"{path}: incompatible backend or norm feature order")
    norm = bundle["norm"]
    if any(a.shape != (n,) for a in (norm.median, norm.iqr, norm.mean, norm.std)):
        raise ValueError(f"{path}: norm feature dimensions do not match")
    return bundle


def _unique_index(frame: pd.DataFrame, columns: list[str], path: Path) -> pd.Index:
    keys = frame[columns]
    if keys.isna().any().any():
        raise ValueError(f"{path}: null key in {columns}")
    index = pd.Index(keys.iloc[:, 0]) if len(columns) == 1 else pd.MultiIndex.from_frame(keys)
    if not index.is_unique:
        raise ValueError(f"{path}: duplicate key in {columns}")
    return index


def _finite_scores(values: np.ndarray, n: int, path: Path) -> np.ndarray:
    if values.shape != (n,) or not np.isfinite(values).all():
        raise ValueError(f"{path}: expected {n} finite scalar scores")
    return values


def _rank_scores(keys: pd.MultiIndex, paths: tuple[Path, Path], bundle: dict) -> np.ndarray:
    booster, features = bundle["booster"], bundle["features"]
    if booster.num_trees() != _RANK_TREES or booster.num_feature() != len(features):
        raise ValueError("rank: sealed booster does not match the 300-tree norm contract")
    schemas = [set(pq.read_schema(path).names) for path in paths]
    selected = set(features)
    ambiguous = selected & schemas[0] & schemas[1]
    missing = selected - (schemas[0] | schemas[1])
    if ambiguous or missing:
        raise ValueError(f"rank feature schema: ambiguous={sorted(ambiguous)}, missing={sorted(missing)}")

    # 逐键索引两张窄表，只为当前预测块组装 norm 的完整特征顺序。
    panels = []
    for path, schema in zip(paths, schemas, strict=True):
        slots = [i for i, name in enumerate(features) if name in schema]
        if not slots:
            continue
        columns = [features[i] for i in slots]
        raw = pd.read_parquet(path, columns=_KEYS + columns)
        rows = _unique_index(raw, _KEYS, path).get_indexer(keys)
        if (rows == -1).any():
            raise ValueError(f"{path}: missing {int((rows == -1).sum())} tradable keys for rank")
        panels.append((raw[columns], rows, slots))

    scores = np.empty(len(keys), dtype=np.float64)
    for start in range(0, len(keys), _RANK_BLOCK):
        end = min(start + _RANK_BLOCK, len(keys))
        x = np.empty((end - start, len(features)), dtype=np.float32)
        for raw, rows, slots in panels:
            x[:, slots] = raw.iloc[rows[start:end]].to_numpy(dtype=np.float32, na_value=np.nan)
        z = bundle["norm"].transform(x)
        scores[start:end] = _finite_scores(booster.predict(z, num_threads=4), end - start, paths[0])
    return scores


def _year_panel(path: Path, year: int, columns: list[str]) -> pd.DataFrame:
    return pd.read_parquet(path, columns=columns, filters=[("date", ">=", f"{year}-01-01"),
                                                         ("date", "<", f"{year + 1}-01-01")])


def _transformer_scores(raw: pd.DataFrame, bundle: dict, path: Path, device: str) -> np.ndarray:
    x = bundle["norm"].transform(raw.to_numpy(dtype=np.float32, na_value=np.nan))
    model = artifact.build_transformer_from_bundle(bundle)
    return _finite_scores(predict(model, x, device=device), len(raw), path)


def _market_scores(path: Path, year: int, dates: pd.Series, days: pd.Index,
                   bundle: dict, device: str) -> np.ndarray:
    features = bundle["features"]
    panel = _year_panel(path, year, ["date", *features])
    index = _unique_index(panel, ["date"], path)
    missing, extra = days.difference(index), index.difference(days)
    if len(missing) or len(extra):
        raise ValueError(f"{path}: market dates do not match clean T dates; "
                         f"missing={missing[:5].tolist()}, extra={extra[:5].tolist()}")
    scores = _transformer_scores(panel[features], bundle, path, device)
    return pd.Series(scores, index=index).reindex(dates).to_numpy()


def _stock_sectors(base: pd.DataFrame) -> pd.Series:
    dates = pd.to_datetime(base["date"], format="%Y-%m-%d")
    asof = pd.to_datetime(base["ind_asof_date"], format="%Y-%m-%d")
    future = asof.gt(dates)
    if future.any():
        raise ValueError(f"clean: ind_asof_date > T for {int(future.sum())} tradable rows")
    return base["industry_name"].astype("string").str.extract(r"^([A-Z][0-9]{2})", expand=False).where(asof.notna())


def _industry_scores(path: Path, year: int, dates: pd.Series, sectors: pd.Series,
                     bundle: dict, device: str) -> tuple[np.ndarray, int]:
    features = bundle["features"]
    panel = _year_panel(path, year, ["date", "industry", *features])
    index = _unique_index(panel, ["date", "industry"], path)
    if panel.empty:
        return np.full(len(dates), np.nan), 0

    # 两次截面操作都在完整行业面板上，不能按入池个股或其行业频数加权。
    raw = panel[features]
    raw = raw - raw.groupby(panel["date"], sort=False).transform("mean")
    pred = _transformer_scores(raw, bundle, path, device)
    group = pd.Series(pred, index=panel.index).groupby(panel["date"], sort=False)
    centered = 2 * (group.rank(method="average") - 0.5) / group.transform("size") - 1
    scores = pd.Series(centered.to_numpy(), index=index)
    stock_keys = pd.MultiIndex.from_arrays([dates, sectors], names=index.names)
    return scores.reindex(stock_keys).to_numpy(), len(panel)


def _stage_scores(keys: pd.MultiIndex, bundle: Path, seed: int, index_path: Path,
                  logp_path: Path) -> np.ndarray:
    manifest = read_json(bundle / "manifest.json")
    _check_manifest(bundle, manifest, seed, backend="torch", label="keypoint_v2",
                    classes=list(_CLASSES), scales=list(_SCALES))
    # val_index 与数组严格按物理行号配对；绝不先按年过滤、排序或重排索引表。
    index = _unique_index(pd.read_parquet(index_path, columns=_KEYS), _KEYS, index_path)
    logp = np.load(logp_path, mmap_mode="r", allow_pickle=False)
    width = len(_SCALES) * len(_CLASSES)
    if (len(index) != manifest["rows"]["val"] or logp.shape != (len(index), width)
            or not np.issubdtype(logp.dtype, np.floating)):
        raise ValueError(f"{bundle}: stage val_index, val_logp and manifest do not align")
    rows = index.get_indexer(keys)
    matched = rows >= 0
    lp = logp[rows[matched]].astype(np.float32).reshape(-1, len(_SCALES), len(_CLASSES))
    delta = lp[:, :, 1:] - lp[:, :, :1]
    if not np.isfinite(delta).all():
        raise ValueError(f"{logp_path}: non-finite stage log odds for matched tradable keys")
    out = np.full((len(keys), len(_STAGE_COLUMNS)), np.nan, dtype=np.float32)
    out[matched] = delta.reshape(-1, len(_STAGE_COLUMNS))
    return out


@lru_cache(maxsize=64)
def _cached_sha(path: Path, size: int, mtime_ns: int, ctime_ns: int, inode: int) -> str:
    # 年表跨 seed 共享，只缓存文件指纹，不保留面板或分数。
    return file_sha(path)


def _file_binding(path: Path) -> dict:
    path = development_path(path)
    stat = path.stat()
    return {"path": path.as_posix(), "sha256": _cached_sha(path, stat.st_size, stat.st_mtime_ns,
                                                         stat.st_ctime_ns, stat.st_ino)}


def build_signals(year: int, seed: int, device: str = "cpu") -> tuple[pd.DataFrame, dict]:
    """Return sorted date/code, native rank, industry percentile, market, and six stage log odds.

    Only industry/stage may be missing. Metadata is JSON-safe: coverage counts, bundle
    directories and SHA-256 bindings for weights, norms, manifests and score inputs.
    """
    if not isinstance(year, (int, np.integer)) or year not in (2023, 2024):
        raise ValueError("year must be 2023 or 2024")
    if not isinstance(seed, (int, np.integer)) or seed not in (7, 27):
        raise ValueError("seed must be 7 or 27")
    if not isinstance(device, str) or device not in ("cpu", "cuda"):
        raise ValueError("device must be 'cpu' or 'cuda'")
    year, seed = int(year), int(seed)
    bundles = {role: development_path(artifact.ROOT / model / f"{model}_{seed}_{stamps[seed]}")
               for role, (model, stamps) in _SEALED.items()}
    inputs = {name: development_path(path) for name, path in {
        "clean": cfg.CLEAN_DIR / f"daily_{year}.parquet",
        "features": cfg.FEATURES_DIR / f"features_{year}.parquet",
        "factors": cfg.FEATURES_DIR / f"factors_{year}.parquet",
        "market_panel": cfg.MARKET_FEATURE_PANEL,
        "industry_panel": cfg.INDUSTRY_FEATURE_PANEL,
        "stage_val_index": bundles["stage"] / "val_index.parquet",
        "stage_val_logp": bundles["stage"] / "val_logp.npy",
    }.items()}

    base = pd.read_parquet(inputs["clean"], columns=[*_KEYS, "industry_name", "ind_asof_date"],
                           filters=[("is_tradable", "==", 1)]).sort_values(_KEYS, ignore_index=True)
    keys = _unique_index(base, _KEYS, inputs["clean"])
    days = pd.Index(base["date"].unique())
    if days.empty or not days.str.startswith(f"{year}-").all():
        raise ValueError(f"{inputs['clean']}: expected nonempty tradable keys from {year} only")
    sectors = _stock_sectors(base)

    market = _market_scores(inputs["market_panel"], year, base["date"], days,
                            _load_bundle(bundles["market"], seed, "torch"), device)
    industry, industry_panel_rows = _industry_scores(inputs["industry_panel"], year, base["date"], sectors,
                                                    _load_bundle(bundles["industry"], seed, "torch", scheme="coarse"), device)
    rank = _rank_scores(keys, (inputs["features"], inputs["factors"]),
                        _load_bundle(bundles["rank"], seed, "lightgbm", ruler="causal", label="energy_raw",
                                     rounds=_RANK_TREES, n_trees=_RANK_TREES))
    stage = _stage_scores(keys, bundles["stage"], seed, inputs["stage_val_index"], inputs["stage_val_logp"])
    frame = base[_KEYS].assign(rank=rank, industry=industry, market=market)
    frame[_STAGE_COLUMNS] = stage
    industry_rows, stage_rows = int(frame["industry"].count()), int(frame[_STAGE_COLUMNS[0]].count())
    coverage = {"rows": len(frame), "days": len(days), "rank_rows": len(rank),
                "market_days": len(days), "market_rows": len(market), "industry_panel_rows": industry_panel_rows,
                "industry_rows": industry_rows, "industry_missing_rows": len(frame) - industry_rows,
                "stage_rows": stage_rows, "stage_missing_rows": len(frame) - stage_rows}
    binding = {
        "weights": {role: _file_binding(path / ("model.txt" if role == "rank" else "model.pt"))
                    for role, path in bundles.items()},
        "norms": {role: _file_binding(path / "norm.json") for role, path in bundles.items()},
        "manifests": {role: _file_binding(path / "manifest.json") for role, path in bundles.items()},
        "score_inputs": {name: _file_binding(path) for name, path in inputs.items()},
    }
    return frame, {"year": year, "seed": seed, "device": device, "coverage": coverage,
                   "bundles": {role: path.as_posix() for role, path in bundles.items()}, "binding": binding}
