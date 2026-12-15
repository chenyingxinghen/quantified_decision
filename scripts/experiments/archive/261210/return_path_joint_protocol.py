"""收益路径 §6 固定协议；训练与原引擎隔离进程共用，不导入任一项目的 config/core。"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "experiments" / "return_path"
PROTOCOL = "return_path_joint_development"
FIT_FILE, SCORE_FILE, MODEL_FILE = "joint_fit.json", "joint_scores.parquet", "joint_models.pt"
REPLAY_FILE, TRACE_FILE = "joint_replay.json", "joint_trace.json"
KEY = ["date", "code"]
SEEDS, ARMS = (7, 27), ("rank", "joint")
PARAMETERS = {"rank": 10_457, "joint": 10_456}
FEATURE_SHA = "8ed64d3b5a188167e1906495264d539256f54d8817fd3eda60ab13f86950c5aa"
HISTORY, EPOCHS, TOP_K, THREADS = 60, 5, 5, 2
LR, WEIGHT_DECAY, GRAD_NORM = 0.001, 0.0001, 1.0
TARGET_SCALE, PATH_UNIT, PATH_WEIGHT = 10.0, 0.05, 0.2
NORM_ROWS, NORM_BLOCK = 200_000, 64_000
MAX_BARS, MAX_DAILY, MAX_PASSES = 1_250_000, 5_200, 18_000_000
MAX_SECONDS, MAX_RESERVED_GIB = 480, 3


@dataclass(frozen=True)
class Window:
    name: str
    start: str
    end: str
    days: int
    rows: int
    warm: str
    bars: int


TRAIN = Window("train", "2022-04-01", "2022-12-31", 184, 859_875, "2021-12-31", 1_154_108)
DEV = (
    Window("2023-Q3", "2023-07-01", "2023-09-30", 64, 316_696, "2023-04-03", 616_900),
    Window("2024-Q4", "2024-10-01", "2024-12-31", 61, 308_711, "2024-07-08", 612_992),
)


def checked_output(name: str) -> Path:
    path = OUT / name
    if path.parent != OUT or path.resolve() != path:
        raise ValueError("联合网络的产物必须位于现役实验目录，不接受重解析路径")
    return path


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
