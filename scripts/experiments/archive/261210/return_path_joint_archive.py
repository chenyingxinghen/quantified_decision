"""四路研究模型的推理档案；不写生产模型包，不重新拟合归一化。"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import torch

from core.models.norm import NormStats
from scripts.experiments.return_path_joint_data import INDUSTRY, MARKET, STAGE
from scripts.experiments.return_path_joint_model import JointRank, RankOnly
from scripts.experiments.return_path_joint_protocol import HISTORY, PATH_UNIT, sha256

FORMAT = "return_path_joint_checkpoint_v1"
_ARCHITECTURES = {"joint": "JointRank", "rank": "RankOnly"}
_MODELS = {"JointRank": JointRank, "RankOnly": RankOnly}


def features(rank_columns):
    return {"rank": list(rank_columns), "stage": list(STAGE), "industry": list(INDUSTRY), "market": list(MARKET)}


def save_best(path: Path, state, *, rank_columns, norms, arm, seed, epoch, val_ic, fit, architecture="joint"):
    tag = _ARCHITECTURES.get(architecture)
    if tag is None:
        raise ValueError(f"未知模型结构：{architecture}")
    columns = features(rank_columns)
    if architecture == "rank" and norms.keys() != columns.keys():
        raise ValueError("rank checkpoint 必须保存本折四路归一化统计")
    artifact = {"format": FORMAT, "architecture": tag, "history": HISTORY, "path_unit": PATH_UNIT,
                "arm": arm, "seed": seed, "best_epoch": epoch, "best_val_r7_ic": float(val_ic), "fit": fit,
                "columns": columns, "norms": {k: v.to_dict() for k, v in norms.items()},
                "state_dict": {k: v.detach().cpu() for k, v in state.items()}}
    # Publish a complete file without ever replacing an existing checkpoint.
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".checkpoint-") as tmp:
        staged = Path(tmp) / "best.pt"
        torch.save(artifact, staged)
        os.link(staged, path)
    return sha256(path)


def load_best(path: Path, *, rank_columns, expected_sha256, device="cpu", architecture=None):
    """按档案类型实例化；指定 architecture 时另核对调用方要求。"""
    if sha256(path) != expected_sha256:
        raise ValueError(f"checkpoint SHA-256 不匹配：{path}")
    data = torch.load(path, map_location="cpu", weights_only=True)
    tag = data['architecture']
    model_type = _MODELS.get(tag)
    columns = features(rank_columns)
    if (data['format'] != FORMAT or model_type is None or data['history'] != HISTORY
            or data['path_unit'] != PATH_UNIT or data['columns'] != columns
            or (architecture is not None and _ARCHITECTURES.get(architecture) != tag)):
        raise ValueError("模型结构或输入特征顺序与归档不匹配")
    if model_type is RankOnly and data['norms'].keys() != columns.keys():
        raise ValueError("rank checkpoint 缺少本折四路归一化统计")
    model = model_type()
    model.load_state_dict(data['state_dict'], strict=True)
    norms = {k: NormStats.from_dict(v) for k, v in data['norms'].items()}
    return model.to(device).eval(), norms
