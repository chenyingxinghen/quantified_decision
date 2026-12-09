"""模型产物落盘与载入（阶段 D 的必需件，阶段 E/实盘推理直接复用）。

为什么要落盘：此前四个训练入口只写 `_meta/*.json`（指标 + norm 统计），**不保存权重**，
导致阶段 E 组合回测与实盘推理无法复用训练结果，也无法复现单 seed 预测。

产物布局（不进 git，`artifacts/` 已在 .gitignore 中）：
    artifacts/models/{model}/{model}_{seed}_{stamp}/
        model.pt        torch state_dict + 重建配置（TransformerConfig）
        model.txt       LightGBM booster（仅 lgbm）
        norm.json       NormStats（median/IQR/mean/std/clip）+ 特征顺序
        metrics.json    该 seed 的检验指标
        manifest.json   数据指纹/代码指纹/切分/行数/阶段，便于回滚与审计

载入：
    bundle = load_bundle(path)
    model = build_model_from_bundle(bundle)   # 或 lgb.Booster(model_file=...)
    X = bundle["norm"].transform(raw[feature_order])
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from config import pipeline as cfg

ROOT = cfg.ROOT / "artifacts" / "models"


def _bundle_dir(model: str, seed: int) -> Path:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    d = ROOT / model / f"{model}_{seed}_{stamp}"
    d.mkdir(parents=True, exist_ok=False)
    return d


def _write_common(d: Path, features: list[str], norm, metrics: dict, extra: dict) -> None:
    (d / "norm.json").write_text(json.dumps({
        "stats": norm.to_dict(), "features": list(features)}, ensure_ascii=False),
        encoding="utf-8")
    (d / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
    manifest = {"features": len(features), "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                **{k: v for k, v in extra.items()}}
    (d / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                    encoding="utf-8")


def save_transformer(model, model_name: str, seed: int, features: list[str], norm,
                     metrics: dict, extra: dict | None = None) -> Path:
    import torch
    d = _bundle_dir(model_name, seed)
    n_params = int(sum(p.numel() for p in model.parameters()))
    torch.save({"state_dict": model.state_dict(), "config": asdict(model.cfg),
                "n_params": n_params}, d / "model.pt")
    _write_common(d, features, norm, metrics,
                  {"model": model_name, "seed": seed, "backend": "torch",
                   "n_params": n_params, **(extra or {})})
    return d


def save_lgbm(booster, model_name: str, seed: int, features: list[str], norm,
              metrics: dict, extra: dict | None = None) -> Path:
    d = _bundle_dir(model_name, seed)
    booster.save_model(str(d / "model.txt"))
    _write_common(d, features, norm, metrics,
                  {"model": model_name, "seed": seed, "backend": "lightgbm",
                   "n_trees": int(booster.num_trees()), **(extra or {})})
    return d


def load_bundle(path: str | Path) -> dict:
    from core.models.norm import NormStats
    d = Path(path)
    norm = json.loads((d / "norm.json").read_text(encoding="utf-8"))
    out = {"dir": str(d), "features": norm["features"],
           "norm": NormStats.from_dict(norm["stats"]),
           "metrics": json.loads((d / "metrics.json").read_text(encoding="utf-8")),
           "manifest": json.loads((d / "manifest.json").read_text(encoding="utf-8"))}
    if (d / "model.pt").exists():
        import torch
        blob = torch.load(d / "model.pt", map_location="cpu", weights_only=False)
        out.update(backend="torch", config=blob["config"], state_dict=blob["state_dict"])
    elif (d / "model.txt").exists():
        import lightgbm as lgb
        out.update(backend="lightgbm", booster=lgb.Booster(model_file=str(d / "model.txt")))
    else:
        raise FileNotFoundError(f"{d} 下没有 model.pt / model.txt")
    return out


def build_transformer_from_bundle(bundle: dict):
    """按 state_dict + config 重建 Transformer（推理用）。"""
    import torch
    from core.models.transformer import TabularTransformer, TransformerConfig
    cfg_dict = dict(bundle["config"])
    model = TabularTransformer(TransformerConfig(**cfg_dict))
    model.load_state_dict(bundle["state_dict"])
    model.eval()
    return model


def latest(model_name: str, seed: int | None = None) -> Path | None:
    base = ROOT / model_name
    if not base.exists():
        return None
    cands = sorted([p for p in base.iterdir()
                    if p.is_dir() and (seed is None or f"_{seed}_" in p.name)],
                   key=lambda p: p.name)
    return cands[-1] if cands else None
