"""模型层：四个独立模型的 Transformer 骨架、训练工具与归一化统计量。

四模型输入单位/标签不同，不共享表示、不联合训练。
2 seed（7 / 27），数据切分与检验见 core.eval。
"""
from .transformer import (TransformerConfig, TabularTransformer,
                          build_model, build_group_model, SEEDS)
from .trainer import train_step, fit_model, predict, TrainSpec
from .norm import NormStats

__all__ = [
    "TransformerConfig", "TabularTransformer", "build_model", "build_group_model",
    "SEEDS", "train_step", "fit_model", "predict", "TrainSpec", "NormStats",
]
