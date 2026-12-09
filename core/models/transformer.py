"""Tabular Transformer：四模型共享的骨架（非共享权重）。

输入是特征向量（已按各模型口径构造），输出按任务头决定：
market 回归、industry 回归/排序、rank 回归、stage 分类。
不引入跨模型共享 trunk——四个模型独立实例化、独立训练。
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

SEEDS = (7, 27)


@dataclass(frozen=True)
class TransformerConfig:
    n_features: int
    d_model: int = 64
    nhead: int = 4
    n_layers: int = 2
    dim_feedforward: int = 128
    dropout: float = 0.1
    out_dim: int = 1
    task: str = "regression"  # regression | classification | multi_classification
    n_groups: int = 1          # multi_classification：几组独立 softmax（stage v2 = 3）
    n_classes: int = 1         # multi_classification：每组几类（stage v2 = 3: N/U/D）


class TabularTransformer(nn.Module):
    """特征当 token 序列：[CLS] + 每特征一个 token。"""

    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg
        self.feature_embed = nn.Linear(1, cfg.d_model)
        self.feature_id = nn.Parameter(torch.empty(1, cfg.n_features, cfg.d_model))
        nn.init.normal_(self.feature_id, std=0.1)
        self.cls = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model, nhead=cfg.nhead,
            dim_feedforward=cfg.dim_feedforward, dropout=cfg.dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.n_layers)
        self.norm = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.out_dim)
        if cfg.task == "multi_classification":
            self.activation = _GroupLogSoftmax(cfg.n_groups, cfg.n_classes)
        elif cfg.task == "classification":
            self.activation = nn.LogSoftmax(dim=-1)
        else:
            self.activation = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, F)
        tok = self.feature_embed(x.unsqueeze(-1)) + self.feature_id
        cls = self.cls.expand(x.size(0), -1, -1)           # (B, 1, D)
        seq = torch.cat([cls, tok], dim=1)
        out = self.norm(self.encoder(seq))
        return self.activation(self.head(out[:, 0, :]))


class _GroupLogSoftmax(nn.Module):
    """把 (B, G*C) 视为 G 组互斥 C 类，逐组做 log_softmax（stage v2，03 §5.1）。

    三组共享同一个 Linear 头：`out_dim = n_groups*n_classes`。选共享而非三个独立
    Linear，是因为差异只有一个矩阵乘，独立头带来的表达增量可忽略，而共享能保证
    三组输出在同一特征空间里可比（§5.2 的「三份同构副本」）。
    """

    def __init__(self, n_groups: int, n_classes: int):
        super().__init__()
        self.g, self.c = int(n_groups), int(n_classes)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        z = logits.view(-1, self.g, self.c)
        return torch.log_softmax(z, dim=-1).view(logits.size(0), -1)


def build_model(n_features: int, out_dim: int = 1, task: str = "regression",
                seed: int = 7, **kwargs) -> TabularTransformer:
    torch.manual_seed(seed)
    cfg = TransformerConfig(n_features=n_features, out_dim=out_dim, task=task, **kwargs)
    return TabularTransformer(cfg)


def build_group_model(n_features: int, n_groups: int, n_classes: int,
                      seed: int = 7, **kwargs) -> TabularTransformer:
    """三组 softmax 的分类模型（stage v2）。输出 (B, n_groups*n_classes) 的对数概率。"""
    return build_model(n_features, out_dim=n_groups * n_classes,
                       task="multi_classification", seed=seed,
                       n_groups=n_groups, n_classes=n_classes, **kwargs)
