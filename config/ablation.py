"""Stage 1 维度组消融协议（预注册，2026-12-03 定案，执行后不得修改）。

本文件是**代码化的预注册**：任何字段在首次执行 Δ(k) 前置定，执行中不得改动。
历史设计依据：旧版 `01` §7.4 C1、`02` §1.4c/§1.6；原引用的
`docs/工作日志/11_Stage1准入与消融预注册.md` 是历史路径，不作为现役入口。

当前执行口径：**只做 k=4 的完整留一（LOFO）**
------------------------------------------------
    Δ(LOFO) = Perf(M(全部 5 组)) − Perf(M(全部 − Gj))
即"模型用全部特征时，拿掉这一组损失多少"，5 组各一次，共 5 个比较。

放弃的是 Δ(k) 曲线的形状（随 k 上升=协同、平坦=主效应、下降=冗余）。形状不能直接
读出，改由「LOFO Δ × 单因子 IC」二维定性判读替代（见 `QUALITATIVE_MAP`）：
单因子 IC 反映"单独是否有效"，LOFO Δ 反映"共存时是否承重"，两者交叉即可分辨
主效应 / 交互门控 / 冗余 / 无信息四种状态，且 IC 侧复用已有产物、不需重跑模型。
"""
from __future__ import annotations

# ---- 消融单位：5 个维度组（RG 不参与消融，只作冗余对照）----
GROUPS = ["G1", "G2", "G3", "G4", "G5"]

# ---- 嵌套删除路径 ----
# 仅在 LOFO_ONLY = False（跑完整曲线）时决定细胞集合与比较顺序。
# 顺序依据经济机制优先级：先删最外围/信息最弱的组，最后删唯一单因子为正的 G4。
DELETION_PATH = ["G3", "G5", "G2", "G1", "G4"]

# ---- 标签版本（v2：趋势阶段 + 事件段 + 高能目标 + 右删失）----
LABEL_VERSION = "v2"
TRAIN_TARGET = "energy_label"
EVAL_TARGET = "eval_energy"
TRAIN_FILTER = "event_observed=1"
EVAL_POOL = "all_tradable"
PURGE_DAYS = 60  # 与 config.labels.OBS_MAX 对齐；只截断信号日
STAGE_TARGET = "stage_label"
SURVIVAL_TARGET = "event_observed"
DURATION_TARGET = "duration"

# ---- 主判据（K=5 时全局 IC 不能代理组合收益，01 §4）----
PRIMARY_METRIC = "ndcg@5"
# K=5 时无二值相关，传统 precision@5 不成立；用 Top5 平均收益（top5_mean）替代
SECONDARY_METRICS = ["top5_mean", "top5_excess", "rank_ic"]
MIN_GROUP_FOR_TOPK = 5

# ---- 模型臂（同信息集、同调参预算）----
MODEL_ARMS = ["ridge", "lightgbm", "mlp3"]
# 轻量骨架默认只跑 ridge（其它臂依赖调参预算，需在正式执行时开启）
DEFAULT_ARMS = ["ridge"]

# ---- 时间切分（D1，禁止 shuffle）----
SPLIT = {"train_end": "2022-12-31", "val_end": "2024-12-31", "oos_end": "2026-12-31"}

# ---- 训练集抽样（内存控制）----
# 按**每日固定比例**抽样，不按每日固定条数：各年可交易股票数从 1,291（2015）
# 增长到 2,767（2022），固定 300 条会让早期保留 23%、近年只保留 11%，等于把
# 早期市场结构加权约两倍。固定比例消除这一漂移。
SAMPLE_FRAC = 0.12

# ---- 消融范围 ----
# True：只做 k=4 的完整留一（LOFO），5 组各一次，共 5 个比较。
#   回答"模型用全部特征时，拿掉哪一组最疼"，是各组对整体的边际贡献。
#   代价：放弃 Δ(k) 曲线，不能由形状直接区分"主效应 / 协同 / 冗余"；
#   改由「LOFO Δ × 单因子 IC」二维定性判读替代（见 29b 与预注册 §4.4）。
# False：跑 k=0..3 的删除路径 + k=4 LOFO，共 19 个比较（曲线形状可用）。
LOFO_ONLY = True

# ---- 统计检验 ----
SEEDS = [7, 17, 27, 37, 47]        # 配对多种子（同种子只换处理）
HOLM_ALPHA = 0.05
# 比较数 = 实际执行的细胞数（LOFO_ONLY 下为 5，完整曲线下为 19）。
# 必须与 ablation_cells() 的长度一致，准入脚本会校验。
N_COMPARISONS = 5 if LOFO_ONLY else 19
LOFO_AT_FULL = True
MIN_SEEDS_FOR_CLAIM = 5            # 少于 5 个种子不得下结论
T_ABS_MIN = 3.0                    # 配对 t 绝对值下限（预注册护栏）

# ---- 容量红利零假设（Δ 专用）----
# Δ = with − without 天然包含"多几列就多几分散度"的容量红利，即使那些列是噪声。
# 构造方式：用与目标组**列数相同**的均匀噪声列替换真实特征，同模型、同种子、
# 同评估池，测 Δ_noise。它的分位数就是"纯容量能换来的 Δ"上界。
# 只在空背景（k=0）测：背景为空时容量红利最大，故对 k>0 的细胞构成**严格上界**。
NOISE_REPLICATES = 20              # 每个列数的重复次数（固定种子序列，不调）
NOISE_PERCENTILE = 95.0            # 判定阈值取噪声 Δ 的 95 分位
NOISE_FEATURE_DIST = "uniform"     # 均匀噪声，量纲贴近 `_cs` 的 [0,1]

# ---- OOS 纪律 ----
OOS_POLICY = "report_once"         # OOS 只报一次，禁止在 OOS 上扫组/k/超参
TUNE_ON = "val"                    # 所有阈值与超参在 Val 定死

# ---- 定性判读（只做 k=4 时替代曲线形状）----
# 行 = LOFO Δ 是否显著为正；列 = 该组单因子的平均 IC 状态。
# IC 侧复用 data/_meta/active_column_verification.json，不重跑模型。
IC_WEAK = 0.01                     # 组内平均 |IC| 低于此视为"单独无效"
QUALITATIVE_MAP = {
    ("high_delta", "weak_ic"): "交互/门控为主：单独无效，共存承重",
    ("high_delta", "pos_ic"): "主效应为主",
    ("high_delta", "neg_ic"): "共存承重但单独反向：机制需复核（不得翻符号直接用）",
    ("low_delta", "weak_ic"): "无信息",
    ("low_delta", "pos_ic"): "冗余：信息已被其他组覆盖",
    ("low_delta", "neg_ic"): "单独反向且共存无贡献：最弱的一组",
}

# ---- Δ 形状判据（仅 LOFO_ONLY = False 时使用）----
# 同一组的 Δ 在 k=0..3 上的走势决定"主效应 / 交互 / 冗余"三选一。
# 跨度小于同列数噪声 95 分位时判为平坦：k 之间的差异落在噪声内，不解释为趋势。
SHAPE_FLAT_TOL = "noise_p95"
SHAPE_EPS = 1e-6                   # 斜率符号判定容差

# ---- 判读表（预注册，不得事后改）----
INTERPRETATION = {
    "increasing": "协同交互：该组需要背景配合，单因子门禁会漏掉",
    "flat": "纯主效应",
    "decreasing": "冗余：信息已被背景组覆盖",
}

# ---- 预注册预期（写死，结果出来不得修改）----
EXPECTATIONS = {
    "G1": "信息已证伪为 alpha；预期 Δ≈0 或为负，若显著正贡献需检查是否只是反转的线性重述",
    "G2": "预期以门控/交互形式出现，Δ 可能随 k 增大（协同）",
    "G3": "预期贡献最弱",
    "G4": "唯一单因子为正，预期独立正贡献且 Δ 平坦",
    "G5": "驼峰形，预期线性模型下 Δ≈0；若树模型有贡献，说明是非线性而非交互",
}


def background_sets() -> dict[int, list[str]]:
    """按 DELETION_PATH 生成 k=0..4 的背景组集合（k=5 补充为全集）。

    k = 背景组数：B_k = DELETION_PATH[k:]（保留尾部 k 个）。
    """
    rev = list(reversed(DELETION_PATH))
    return {k: rev[:k] for k in range(len(GROUPS) + 1)}


def ablation_cells() -> list[tuple[str, int, list[str]]]:
    """枚举全部可执行细胞 (待测组, k, 背景组)。

    - `LOFO_ONLY = True`（当前定案）：只保留 k=4 的完整留一，5 组各一次，
      背景 = 其余 4 组。这是"全背景留一"，回答"模型用全部特征时，拿掉哪一组最疼"。
    - `LOFO_ONLY = False`：k=0..3 走 DELETION_PATH 的背景集合，k=4 用 LOFO，共 19 个。
      此时 DELETION_PATH 才是决定性的（结果主要由删除顺序决定）。
    """
    bg = background_sets()
    last = len(GROUPS) - 1
    cells: list[tuple[str, int, list[str]]] = []
    for g in GROUPS:
        if LOFO_ONLY:
            cells.append((g, last, [x for x in GROUPS if x != g]))
            continue
        for k in range(len(GROUPS)):
            if k == last and LOFO_AT_FULL:
                cells.append((g, k, [x for x in GROUPS if x != g]))
                continue
            if g in bg[k]:
                continue
            cells.append((g, k, list(bg[k])))
    return cells
