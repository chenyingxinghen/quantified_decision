"""评估层：排序指标、统计检验、多重校正、零假设、walk-forward。"""
from .metrics import ndcg_at_k, rank_ic, daily_ic, topk_hit_rate
from .stats import holm, paired_t, spearman, t_stat
from .null import random_null, block_null, noise_null
from .walkforward import WalkForward, SplitSpec

__all__ = [
    "ndcg_at_k", "rank_ic", "daily_ic", "topk_hit_rate",
    "holm", "paired_t", "spearman", "t_stat",
    "random_null", "block_null", "noise_null", "WalkForward", "SplitSpec",
]
