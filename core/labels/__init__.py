"""标签层：能量标签、阶段标签、关键点标签、市场赚钱效应、行业超额收益。"""
from .energy import (energy_label, resid_return, path_efficiency,
                     monotonicity_check)
from .keypoints import (keypoint_labels, zigzag_pivots, merge_small_segments,
                        classify_pivots, soft_labels, scale_threshold,
                        scale_radius)
from .market import market_playability, market_playability_stats
from .industry import industry_excess_return

__all__ = [
    "energy_label", "resid_return", "path_efficiency", "monotonicity_check",
    "keypoint_labels", "zigzag_pivots", "merge_small_segments",
    "classify_pivots", "soft_labels", "scale_threshold", "scale_radius",
    "market_playability", "market_playability_stats",
    "industry_excess_return",
]
