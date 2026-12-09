"""四模型入口的公共 CLI 与 Helpers。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import labels as lb
from config import pipeline as cfg
from config import models as mcfg
from core.data.io import db_fingerprint, save_fingerprint
from core.data.calendar import purge_cutoff
from core.eval.walkforward import WalkForward, SplitSpec
from core.models import SEEDS, TrainSpec

DEV_YEARS = tuple(range(2009, int(cfg.SPLIT["val_end"][:4]) + 1))
STAGE_B_REPORT = "stage_b_gate"
STAGE_B_ITEMS = frozenset(str(i) for i in range(1, 23))


def base_parser(model_name: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=f"{model_name} 训练与检验")
    ap.add_argument("--smoke", action="store_true", help="小样本自检（少量年份、1 epoch）")
    ap.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    ap.add_argument("--epochs", type=int, default=mcfg.TRANSFORMER["epochs"])
    ap.add_argument("--years", nargs="+", type=int, choices=DEV_YEARS, help="只读这些开发期年份的面板")
    ap.add_argument("--amp", choices=["off", "bf16"], default="off",
                    help="混合精度；bf16 实测 2.0x（日志 41 §4.5），数值复核后再设默认")
    return ap


def keypoint_causal_batches(split: str) -> list[Path]:
    if split not in ("train", "val"):
        raise ValueError(f"不支持的因果关键点集合：{split}")
    return sorted((cfg.LABELS_DIR / "keypoint_causal").glob(f"keypoint_{split}_batch*.parquet"))


def stage_b_inputs() -> dict:
    files = [cfg.META_DIR / "manifest_clean.json", cfg.META_DIR / "manifest_labels_v2.json",
             cfg.META_DIR / "feature_whitelist.csv",
             cfg.DATA_DIR / "industry_map.csv", cfg.CLEAN_DIR / "market_daily.parquet",
             cfg.BLOCKS_DIR / "industry_block.parquet", cfg.META_DIR / "features_manifest.json",
             *(cfg.META_DIR / f"manifest_features{tag}.json" for tag in ("", "_b", "_ij", "_k", "_rest")),
             cfg.MARKET_FEATURE_PANEL, cfg.INDUSTRY_FEATURE_PANEL]
    files.append(cfg.ROOT / "data" / "supplement" / "forecast_eastmoney.parquet")
    result = {}
    for split in ("train", "val"):
        batches = keypoint_causal_batches(split)
        if batches:
            files.extend(batches)
        else:
            result[f"labels/keypoint_causal/keypoint_{split}_batch*.parquet"] = None
    for year in DEV_YEARS:
        files.extend((cfg.CLEAN_DIR / f"daily_{year}.parquet",
                      cfg.FEATURES_DIR / f"features_{year}.parquet",
                      cfg.FEATURES_DIR / f"factors_{year}.parquet",
                      cfg.LABELS_DIR / f"labels_{year}.parquet",
                      cfg.SAMPLES_DIR / f"rank_index_{year}.parquet", cfg.SAMPLES_DIR / f"stage_panel_{year}.parquet"))
    for path in files:
        try:
            key = path.relative_to(cfg.DATA_DIR).as_posix()
        except ValueError:                     # 项目级补充源在 DATA_DIR 之外
            key = path.relative_to(cfg.ROOT).as_posix()
        try:
            stat = path.stat()
            result[key] = [stat.st_size, stat.st_mtime_ns]
        except FileNotFoundError:
            result[key] = None
    return result


def stage_b_code_hash() -> str:
    files = [p for directory in ("config", "core", "scripts/models", "scripts/panels")
             for p in (cfg.ROOT / directory).rglob("*.py")]
    files.extend(cfg.ROOT / name for name in ("scripts/common.py", "tests/test_causality.py"))
    files.extend(p for p in (cfg.ROOT / "scripts" / "pipeline").glob("*.py")
                 if any(tag in p.name for tag in ("build_", "align_clean", "exec_order_diag", "add_reused_cs")))
    fingerprint = hashlib.sha256()
    for path in sorted(files):
        fingerprint.update(path.relative_to(cfg.ROOT).as_posix().encode("utf-8"))
        fingerprint.update(hashlib.sha256(path.read_bytes()).digest())
    return fingerprint.hexdigest()


def require_stage_b(fingerprint: str) -> None:
    path = cfg.META_DIR / f"{STAGE_B_REPORT}.json"
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        items = report["checks"]
        valid = (report["stage"] == "B" and report["verdict"] == "PASS" and report["fingerprint"] == fingerprint
                 and report["code_hash"] == stage_b_code_hash()
                 and report["inputs"] == stage_b_inputs() and None not in report["inputs"].values()
                 and set(items) == STAGE_B_ITEMS
                 and all(item["status"] == "PASS" for item in items.values()))
        if valid:
            return
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    raise SystemExit("阶段 B 未通过或报告与当前数据不符；请运行 scripts/models/check_stage_b.py。")


def preflight(args, logger) -> dict | None:
    if args.smoke:
        import torch
        torch.set_num_threads(min(4, torch.get_num_threads()))
        return None
    if getattr(args, "label_check", False):
        return None
    fp = db_fingerprint()
    require_stage_b(fp["fingerprint_sha256"])
    save_fingerprint(args.model_name, fp)
    logger.info("阶段 B 通过，数据指纹 %s", fp["fingerprint_sha256"])
    return fp


def stage_c_binding(fp: dict) -> dict:
    return {"fingerprint": fp["fingerprint_sha256"], "code_hash": stage_b_code_hash(), "inputs": stage_b_inputs()}


def require_stage_c(model_name: str, fp: dict) -> None:
    path = cfg.META_DIR / f"{model_name}_predictability.json"
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        if (report["stage"] == "C" and report["verdict"] == "PASS"
                and report["binding"] == stage_c_binding(fp)):
            return
    except (OSError, ValueError, KeyError, TypeError):
        pass
    raise SystemExit(f"{model_name} 尚未通过本快照的阶段 C 检验，不启动训练。")


def date_masks(dates: pd.Series, purge_days: int = lb.OBS_MAX) -> dict:
    d = dates.astype(str).to_numpy()
    train_end, val_end = cfg.SPLIT["train_end"], cfg.SPLIT["val_end"]
    train_cut = purge_cutoff(train_end, purge_days)
    val_cut = purge_cutoff(val_end, purge_days)
    return {
        "train": d <= train_cut,
        "val": (d > train_end) & (d <= val_cut),
        "oos": d > val_end,
        "train_cut": train_cut,
        "val_cut": val_cut,
    }


def train_spec(args) -> TrainSpec:
    t = mcfg.TRANSFORMER
    return TrainSpec(epochs=1 if args.smoke else args.epochs,
                     lr=t["lr"], weight_decay=t["weight_decay"],
                     grad_clip=t["grad_clip"], batch_size=t["batch_size"],
                     amp=getattr(args, "amp", "off"))


def prepare(df: pd.DataFrame, feat_cols: list[str], label_col: str,
            require: list[str] | None = None) -> tuple[pd.DataFrame, dict]:
    """丢掉标签缺失行，返回 (df, 统计)。特征 NaN 交给 NormStats 填训练集 median。"""
    need = [label_col] + (require or [])
    before = len(df)
    out = df.dropna(subset=need).reset_index(drop=True)
    nan_rate = {c: round(float(out[c].isna().mean()), 4) for c in feat_cols}
    return out, {"rows_before": before, "rows_after": int(len(out)), "nan_rate": nan_rate}


SMOKE_WINDOW = ("2022-07-01", "2023-06-30")
SMOKE_YEARS = (2022, 2023)


def smoke_window(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """smoke 用的固定时间窗：保证 train 与 val 都非空且样本小。"""
    d = df[date_col].astype(str)
    return df[(d >= SMOKE_WINDOW[0]) & (d <= SMOKE_WINDOW[1])].reset_index(drop=True)


def sample_days(df: pd.DataFrame, max_rows: int) -> pd.DataFrame:
    if not max_rows or len(df) <= max_rows:
        return df.reset_index(drop=True)
    counts = df.groupby("date", sort=True).size()
    n_days = max(1, max_rows // int(counts.max()))
    chosen = counts.index[np.linspace(0, len(counts) - 1, n_days, dtype=int)]
    return df[df["date"].isin(chosen)].reset_index(drop=True)


def feature_selection(task: str) -> dict:
    """读取特征筛选实验的定案（日志 41 §3）；无报告时返回空。"""
    path = cfg.META_DIR / f"feature_screening_{task}.json"
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("chosen", {}) or {}
    except (OSError, ValueError):
        return {}


def resolve_features(args, task: str, base: list[str], extra: list[str]) -> list[str]:
    """--feature-set：base=原清单 / extra=加补充因子 / chosen=筛选实验定案（缺省 extra）。"""
    mode = getattr(args, "feature_set", "chosen")
    if mode == "base":
        return list(base)
    if mode == "extra":
        return list(base) + [c for c in extra if c not in base]
    chosen = feature_selection(task).get("features") or []
    if chosen:
        return chosen
    return list(base) + [c for c in extra if c not in base]


def add_feature_set_arg(ap) -> None:
    ap.add_argument("--feature-set", choices=["base", "extra", "chosen"], default="chosen",
                    help="特征集：原清单 / 原清单+补充因子 / 筛选实验定案（缺省回退 extra）")


def write_report(name: str, payload: dict):
    cfg.META_DIR.mkdir(parents=True, exist_ok=True)
    out = cfg.META_DIR / f"{name}.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                   encoding="utf-8")
    return out


def make_walkforward(dates, model_name: str, *, train_window_days: int | None = None):
    spec = SplitSpec(train_start="2009-03-30", purge_days=lb.OBS_MAX,
                     expanding=model_name in ("market", "industry"), train_window_days=train_window_days)
    return WalkForward(dates, spec, [2023, 2024])
