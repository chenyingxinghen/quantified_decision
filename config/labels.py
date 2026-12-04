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
STAGE_HEAD_MAX_ROWS = 200_000  # stage 辅助头训练行数上限（辅助头不需要全量）
EPS = 1e-12

STAGES = [
    "FLAT",
    "UP_START", "UP_CONT", "UP_LATE",
    "DOWN_START", "DOWN_CONT", "DOWN_LATE",
]
VALID_ENTRY_STAGES = ("UP_START", "UP_CONT")
EXIT_STAGES = ("UP_LATE", "DOWN_START", "DOWN_CONT", "DOWN_LATE", "FLAT")
