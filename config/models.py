"""市场、行业、Rank 与关键点的训练配置；OOS 不用于定阈值。"""
from __future__ import annotations

from config.labels import KEYPOINT_CLASSES, KEYPOINT_SCALES

SEEDS = (7, 27)

# rank 生产模型：现役组合层为因果尺重训的 rank_gbdt_causal（设计 02 §4 / 日志 49-50-65）。
# rank_gbdt 保留为生产权重前身的研究臂，不再作为组合层默认。
RANK_PRODUCTION = "rank_gbdt_causal"

# 现役 stage 标签：v2 起点中心（关键点趋势标签，设计 03）。causal 版仅作归档对照。
STAGE_ACTIVE = "stage_keypoint"

# 各模型标签与任务
TASKS = {
    "market": {
        "input_unit": "day",
        "label": "market_playability（upper_tail：全池事件 energy_label 上尾均值）",
        "label_mode": "upper_tail",       # positive_share | upper_tail，Val 定死（日志 39）
        "task": "regression",
        "out_dim": 1,
        "gate": None,
    },
    "industry": {
        "input_unit": "industry_day",
        "label": "industry_excess_return（未来 h 日超额）",
        "horizon": 5,
        "top_k": 5,
        "task": "regression",
        "out_dim": 1,
        "gate": None,
    },
    "rank_gbdt": {                     # rank 生产模型（日志 41 §4.7：lambdarank 最优）
        "input_unit": "stock_day",
        "label": "energy_raw（(r/hold_days)·path_eff，去 clip）",
        "task": "lambdarank",
        "out_dim": 1,
        "top_k": 5,
        "ruler": "event_return",
    },
    "rank": {                          # 研究臂：TabularTransformer，保留做架构对照
        "input_unit": "stock_day",
        "label": "energy_raw（(r/hold_days)·path_eff，去 clip；旧口径 energy_label 可回退）",
        "task": "regression",
        "out_dim": 1,
        "loss": "huber_ndcg_mix",
        "top_k": 5,
        "role": "research",
    },
    "stage_keypoint": {
        "input_unit": "stock_day",
        "label": "keypoint_v2",
        "task": "multi_classification",
        "out_dim": len(KEYPOINT_SCALES) * len(KEYPOINT_CLASSES),
        "role": "diagnostic",
    },
    "stage_keypoint_causal": {          # 已归档对照：确认日中心，不作为现役 stage 标签
        "input_unit": "stock_day",
        "label": "keypoint_v2_causal",
        "task": "multi_classification",
        "out_dim": len(KEYPOINT_SCALES) * len(KEYPOINT_CLASSES),
        "role": "archived",
    },
}

# 新增因子清单（日志 41）：market / industry 的补充列名集中在这里，builder 与训练共用
MARKET_BASE_FEATURES = [
    "breadth_ma20", "up_ratio_ma20", "strong_minus_down",
    "limit_net", "limitup_premium", "mom20", "mom60", "vol20", "down_share",
]
MARKET_EXTRA_FEATURES = [
    "disp_cs", "above_ma20_share", "new_high250_share", "limit_open_share",
    "amt_hhi", "up_amt_ratio20", "turnover_z20", "size_spread20",
]
INDUSTRY_EXTRA_FEATURES = [
    "ind_breadth_ma20", "ind_high250_share", "ind_forecast_pos",
    "ind_roe_disp", "ind_disp_chg20", "ind_amt_share_chg20",
    "ind_turn_z250", "ind_value_pct",
]

# Transformer 超参（Val 上定死；当前为初值）
TRANSFORMER = {
    "d_model": 64,
    "nhead": 4,
    "n_layers": 2,
    "dim_feedforward": 128,
    "dropout": 0.1,
    "epochs": 32,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "grad_clip": 5.0,
    "batch_size": 512,
}

# 检验门槛（阶段 C/D）
GATES = {
    "market_predictability_p": 0.05,
    "industry_predictability_p": 0.05,
    "null_reps": 10000,
}
