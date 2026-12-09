"""新标签体系常量（01 §2.2/§2.3 代码化定案）。

旧口径：全截面 / T+1 / 7 日删失。
当前口径：趋势阶段 + 事件段 + 高能目标 + 右删失 + 可执行性。
"""
from __future__ import annotations

# 观察上限：从信号日 T 起最多向后观察 60 个交易日；不是持有期，也不是到期强平。
OBS_MAX = 60

MA_WIN = 20
ATR_WIN = 20
ZIGZAG_ATR_MULT = 2.0
ZIGZAG_THR_MIN = 0.01
ZIGZAG_THR_MAX = 0.20
STAGE_MIN_AMP = 0.03

BETA_WIN = 60
BETA_MIN_OBS = 40
BLOCK_NEG_DAYS = 3

# T 日趋势强度定义：nav/MA20 - 1 > TREND_STRENGTH_MIN。
TREND_STRENGTH_MIN = 0.0

ENERGY_CLIP = 0.05
SURVIVAL_H = 5  # survival head 的离散风险窗口：5 日内退出风险
EPS = 1e-12

STAGES = [
    "FLAT",
    "UP_START", "UP_CONT", "UP_LATE",
    "DOWN_START", "DOWN_CONT", "DOWN_LATE",
]
VALID_ENTRY_STAGES = ("UP_START", "UP_CONT")
EXIT_STAGES = ("UP_LATE", "DOWN_START", "DOWN_CONT", "DOWN_LATE", "FLAT")

# ---------------------------------------------------------------------------
# 关键点趋势标签 v2（docs/design/03_关键点趋势标签设计.md）
# 与上面 7 类 stage_label 并存，不改旧键；v2 走独立常量名。
# ---------------------------------------------------------------------------

# 尺度档位与名义周期锚点（交易日）。
KEYPOINT_SCALES = ("S", "M", "L")
SCALE_T = {"S": 10, "M": 20, "L": 40}

# 每槽位 3 类：N 无事件 / U 上升起点 / D 下降起点。
KEYPOINT_CLASSES = ("N", "U", "D")
KEYPOINT_CLASS_CODE = {"N": 0, "U": 1, "D": 2}

# 枢轴阈值 θ_k = k_k · ATR20 / close，k_k 由标定脚本产出（§2.2）。
# 范围给得宽：实际标定值预期在 0.6~4 之间，越界即标定失败。
KEYPOINT_SCALE_K_MIN = 0.2
KEYPOINT_SCALE_K_MAX = 8.0
KEYPOINT_DEFAULT_K = {"S": 0.0, "M": 0.0, "L": 0.0}  # 0 = 未标定，禁止训练

# 阈值上下界，与旧 ZIGZAG_THR_MIN/MAX 同界（§2.2）。
KEYPOINT_THR_MIN = ZIGZAG_THR_MIN
KEYPOINT_THR_MAX = ZIGZAG_THR_MAX

# 有效段最小幅度：低于此值的枢轴在合并步被删除，不产生标签（§3.2）。
KEYPOINT_MIN_AMP = STAGE_MIN_AMP

# 同尺度相邻枢轴最小间隔（交易日），用于过滤末端补点造成的伪短段。
KEYPOINT_MIN_GAP = 2

# 各尺度最短有效段：T/4。缺失这条约束时 L 尺度会出现 1 天的"枢轴"——
# 阈值在 40 日周期下饱和（新股上市初期 ATR/close > 20%），zigzag 退化成噪声检测。
KEYPOINT_MIN_SPAN = {"S": 3, "M": 5, "L": 10}

# 阈值饱和判定：θ_k 被 clip 到上限即为饱和日，该日不得产出枢轴（§12.4）。
KEYPOINT_SAT_RATIO = 0.001  # 与 THR_MAX 相差小于 0.1% 视为饱和

# 软扩散：r = clip(round(T_k/10), 1, 5)，三角核，α 为邻域最大权重。
KEYPOINT_SOFT_ALPHA = 0.3
KEYPOINT_R_MIN = 1
KEYPOINT_R_MAX = 5

# 特征侧：nav 归一化分母守卫，避免 close/nav 为 0 时爆炸。
KEYPOINT_FEATURE_EPS = 1e-9
