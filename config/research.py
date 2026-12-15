"""研究骨干默认值；日期窗口和实验判定不写进模型实现。"""
HISTORY = 60
HORIZON = 7
KEY = ["date", "code"]
TOP_K = 5
NORM_ROWS = 200_000
NORM_BLOCK = 64_000
PATH_UNIT = 0.05
PATH_WEIGHT = 0.2
TARGET_SCALE = 10.0
GRAD_NORM = 1.0
PARAMETERS = {"rank": 10_457, "joint": 10_456}
FEATURE_SHA = "8ed64d3b5a188167e1906495264d539256f54d8817fd3eda60ab13f86950c5aa"

# I 臂新增的 T 日已知基本面列；均为 clean 中 as-of fin_pub_date 之后的值。
# 只用于独立冻结的新实验，不改变现役 49 列哈希与既有档案。
FUNDAMENTAL_COLUMNS = (
    "pe_ttm", "pb_mrq", "ps_ttm", "log_mktcap",
    "roe_avg", "yoy_ni", "np_margin", "liab_to_asset",
)

DIAGNOSTIC_ID = "annual_r1_joint_v2"
DIAGNOSTIC_YEARS = tuple(range(2012, 2025))
DIAGNOSTIC_TRAIN_START = 2010
DIAGNOSTIC_PURGE = 7
DIAGNOSTIC_SEEDS = (7, 27)
DIAGNOSTIC_ARMS = ("mlp", "gbdt", "joint_static", "joint")
DIAGNOSTIC_WIDTHS = (5, 20, 50, 100)
DIAGNOSTIC_COST = (0.005, 0.005)
DIAGNOSTIC_REUSED_YEARS = (2021, 2022)
DIAGNOSTIC_BATCH_DAYS = 8
DIAGNOSTIC_EPOCHS = 8
DIAGNOSTIC_TREE_ROUNDS = 160
DIAGNOSTIC_CPU_THREADS = 4
DIAGNOSTIC_COMPARISONS = (("mlp", "joint_static"), ("gbdt", "mlp"), ("gbdt", "joint_static"),
                          ("joint", "joint_static"), ("mlp", "joint"), ("gbdt", "joint"))
