r"""特征分组与入池状态的**定案配置**（语义层）。

与 `scripts/pipeline/24_select_feature_set.py` 的区别：
- 本文件是**人工定案的语义**：族归属哪个维度组、哪个族优先保留、各族的单因子诊断标签。
- 脚本负责**数据驱动的部分**：列级相关性去冗余（阈值由本文件给定）、输出分组表。

两层状态（最终由脚本合并输出到 data/_meta/feature_groups.json，2026-12-03 规则修订）：

| 状态 | 含义 | 模型可用 |
|---|---|---|
| `POOL` | 入池组：按语义归入维度组 G1–G5 | 是 |
| `REDUNDANT` | 与其他列结构性重复（\|ρ\| ≥ 阈值），信息量为零 | 否，但列入**冗余度补充组 RG** 保留可复算 |

**唯一剔除依据 = 列级结构性重复**。族级证据卡标签（`FAMILY_GATE`，取值 ACTIVE/EXCLUDED）自 2026-12-03 起仅为**诊断标签**：描述单因子方向，不表示入池与否，也不得作为剔除依据——单因子无效但参与交互是设计 §0.1 的核心工作假设。

维度组（消融单位，见 `02` §1.4b）：G1–G5。冗余度补充组：RG。
"""
from __future__ import annotations

# ---- 族 → 维度组 ----
FAMILY_TO_GROUP = {
    "A": "G1",          # 动量/趋势
    "I": "G1",          # 趋势质量（路径形态）
    "K": "G1",          # 时序相对位置（价格位置类）
    "E": "G1",          # 相对位置：价格方向侧（被列级去冗余剔掉的列另入 RG）
    "A_prime": "G2",    # 残差
    "D": "G2",          # 波动/尾部
    "J": "G2",          # 拥挤度
    "C": "G2",          # 量能
    "F": "G4",          # 市场敏感度
    "B": "G5",          # 趋势年龄
    "G": "G3",          # 估值/规模
    "H": "G3",          # 基本面
    "L": "G2",          # 流动性/风险状态（停牌天数、ST）→ 状态门控侧
}

# ---- 列级组覆盖（族内列归属不同组的例外）----
COLUMN_GROUP_OVERRIDE = {
    "ts_pos_turn_250": "G2",   # 换手率的位置 → 量/波动侧
    "ts_pos_vol_250": "G2",    # 波动率的位置 → 量/波动侧
}

# ---- 保留优先级（数字小者优先保留，被挤掉的进冗余组）----
FAMILY_PRIORITY = {
    "F": 0,        # 唯一通过证据卡 + 混杂检验
    "I": 1,        # 定案入池（趋势质量）
    "J": 2,        # 定案入池（拥挤度）
    "A_prime": 3,  # 门控定位（resid_vol20 是最强负 IC 之一）
    "D": 4,
    "C": 5,
    "A": 6,
    "K": 7,
    "B": 8,
    "G": 9,
    "H": 10,
    "E": 11,       # 优先级最低：既是已证伪，又是 ret_20 的重复表达
    "L": 12,       # 状态标志列，不参与主信号竞争
}

# ---- 族级单因子诊断标签（2026-12-03；仅为标签，无门禁效力）----
# 取值 ACTIVE / EXCLUDED 保留以兼容已产出的证据卡与日志，但语义已变更：
#   ACTIVE   = 该族单因子方向为正 或 经定案确认入池
#   EXCLUDED = 该族单因子方向为负/弱（MECHANISM_CONTRADICTED / NOT_QUALIFIED）
# 两者都**不决定入池**；入池只由列级结构性重复判定，交互价值由 Δ(k) 判定。
FAMILY_GATE = {
    "F": ("ACTIVE", "证据卡 QUALIFIED（5/5）+ 混杂检验 ROBUST_TO_CONTROLS"),
    "I": ("ACTIVE", "2026-12-03 04:35 定案入池"),
    "J": ("ACTIVE", "2026-12-03 04:35 定案入池"),
    "A": ("EXCLUDED", "证据卡 MECHANISM_CONTRADICTED（动量系统性反转）"),
    "A_prime": ("EXCLUDED", "证据卡 MECHANISM_CONTRADICTED（BigQuant 结论未复现）"),
    "B": ("EXCLUDED", "证据卡 NOT_QUALIFIED（驼峰形，线性无效）"),
    "C": ("EXCLUDED", "证据卡 MECHANISM_CONTRADICTED"),
    "D": ("EXCLUDED", "证据卡 MECHANISM_CONTRADICTED"),
    "E": ("EXCLUDED", "证据卡 MECHANISM_CONTRADICTED；且为 ret_20 的重复表达"),
    "G": ("EXCLUDED", "证据卡 MECHANISM_CONTRADICTED"),
    "H": ("EXCLUDED", "证据卡 NOT_QUALIFIED（IC 过弱）"),
    "K": ("EXCLUDED", "证据卡 MECHANISM_CONTRADICTED（分位形式未改变符号）"),
    "L": ("ACTIVE", "设计要求的模型输入（停牌/ST 状态），非收益预测源"),
}

# ---- 列级去冗余阈值 ----
# |ρ| ≥ 该阈值的列被视为"与已保留列结构性重复"，剔除并列入冗余度补充组。
# 0.95 的依据：E 族 mkt_excess_20 与 ret_20 为 1.000000（精确重复），
# ind_excess_20 / ind_ret_rank 为 0.9586 / 0.9552（同族同源）。
# 阈值取 0.95 以覆盖同源重复，不误伤 ρ≈0.8 的非线性变体（如 K 族价格位置类）。
REDUNDANCY_RHO = 0.95

# ---- 维度组元信息（消融时按此顺序）----
GROUPS = {
    "G1": {"name": "动量/趋势/相对位置", "desc": "价格水平的方向信息（已证伪为 alpha）"},
    "G2": {"name": "波动/拥挤/量能", "desc": "参与强度与脆弱性（门控/剔除维度）"},
    "G3": {"name": "估值/基本面", "desc": "风格与质量暴露"},
    "G4": {"name": "市场敏感度", "desc": "个股对市场状态的弹性（唯一单因子诊断为正的族）"},
    "G5": {"name": "趋势年龄", "desc": "趋势已持续多久"},
    "RG": {"name": "冗余度补充组", "desc": "与其他列结构性重复，保留供复算与消融对照"},
}
GROUP_ORDER = ["G1", "G2", "G3", "G4", "G5", "RG"]
