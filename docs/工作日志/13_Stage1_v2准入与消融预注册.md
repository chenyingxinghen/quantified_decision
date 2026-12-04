# Stage 1 v2 准入与留一消融预注册（2026-12-03）

> **性质**：新标签体系下的预注册。本文在首次执行 v2 LOFO **之前**写定；执行中不得修改判据、路径、阈值与预期。
> 配套代码：`config/ablation.py`、`config/labels.py`、`scripts/pipeline/32_build_labels_v2.py`、`33_stage1_v2.py`、`33b_stage1_v2_stats.py`。
> 旧 `11_Stage1准入与消融预注册.md` 与 `12_Stage1留一消融结果.md` 只保留历史诊断，不参与本轮结论。

---

## 1. Stage 1 v2 三项准入

| # | 准入项 | 判据 | 入口 |
|---|---|---|---|
| A | 特征构造完整性 | `test_clean` / `test_features` / `test_features_ijb` / `test_features_rest` / `test_causality` 全过 | `scripts/pipeline/30_stage1_readiness.py` |
| B | 新标签层正确 | `test_labels_v2` 全过；`manifest_labels_v2.json` 版本 v2、18 年、行数完整 | `tests/test_labels_v2.py` |
| C | v2 消融协议预注册 | 本文 + `config/ablation.py` 关键字段完整、细胞数与 Holm 分母一致 | `scripts/pipeline/30_stage1_readiness.py` |

Stage 0 规则基线仍只作风控诊断，不参与准入。

---

## 2. 标签口径

| 项 | 定案 |
|---|---|
| 趋势阶段 | zigzag 2×ATR(20)，7 类；有效入场阶段 = 上升启动/延续 |
| 趋势强度 | `nav/MA20 − 1 > 0` |
| 入场 | T 日收盘信号，T+1 收盘买入；要求 T+1 可交易且可买 |
| 出场 | R1 / R2 / STAGE_EXIT 取最早者；不可卖顺延；无固定持有期、无到期强平 |
| 观察上限 | `OBS_MAX=60` 交易日，只定义右删失边界，不定义出场 |
| 残差基准 | 全市场 + 所属交易块；窗口 T+2..exit；β 固定用 T 日 |
| 训练目标 | `energy_label = sign(resid)·|resid|/hold_days·path_eff`，clip ±0.05 |
| 评估目标 | 完成事件=`energy_label`；右删失=已观测区间下界；非事件=0 |
| 删失 | 不进 Huber/NDCG 训练主项；进 survival 辅助头与评估下界 |
| 卡死 | `is_stuck=1` 不进正收益主项，只进风险诊断 |

---

## 3. 三头与三臂

### 3.1 模型头

- rank head：预测 `energy_label`，随三臂变化，是本轮交互能力比较的主头；
- stage head：7 类阶段分类的辅助头，Stage 1 v2 固定用线性概率模型；
- survival head：5 日内退出风险的辅助头，Stage 1 v2 固定用线性概率模型。

辅助头固定，是为了避免把辅助头调参自由度混入三臂交互对照。三臂差异只在 rank head：

| 臂 | rank head | 含义 |
|---|---|---|
| Ridge | α=1 线性 | 无交互基线 |
| LightGBM | 300 trees / lr 0.05 / leaves 31 | 有交互与非线性 |
| MLP | in→64→32→1，8 epoch，固定预算 | 连续非线性，无早停 |

推理合成：

```text
score = rank_score × p_valid_entry × (1 − p_exit_within_5d)
```

其中 `p_valid_entry = P(上升启动或上升延续)`。

### 3.2 消融单位

消融单位 = 维度组 G1–G5，不做族级消融。  
当前定案 `LOFO_ONLY=True`，只做 k=4 的完整留一：

```text
Δ(LOFO) = Perf(全部 5 组) − Perf(全部 − Gj)
```

5 组各一次，共 5 个比较；三臂共 15 个细胞。

---

## 4. 数据与统计

- 训练：2009–2022 完成事件，按日固定比例 `SAMPLE_FRAC=0.12` 抽样；
- stage/survival 辅助头：同期 T 日全池按 12% 抽样；
- 评估：2023–2024 T 日全可交易池，不抽样；
- purge：按信号日截断到 `split_end` 前 `OBS_MAX=60` 个交易日；
- 主判据：`NDCG@5`；
- 种子：`[7,17,27,37,47]`，同种子 with/without 配对；
- OOS：2025–2026 锁定，仍为 `report_once`。

判定三条同时满足：

```text
p_holm < 0.05 且 |t| > 3 且 Δ > 同列数噪声 p95
```

- Holm 分母固定 `N_COMPARISONS=5`；
- 噪声零假设用列数匹配的均匀噪声，20 次重复；
- 空背景随机排序，不用全零预测。

---

## 5. 预期（写死，结果出来不得改）

| 组 | 预期 |
|---|---|
| G1 | 新标签下可能从 alpha 变为阶段性条件；若 Ridge 显著正、树模型不显著，按模型属性解释 |
| G2 | 预计承担风险调整/门控，Δ × IC 判读优先 |
| G3 | 预计贡献最弱 |
| G4 | 唯一单因子为正，预计仍有独立贡献 |
| G5 | 驼峰形，预计线性模型贡献弱、树模型可能有非线性贡献 |

判读只用二维表，`QUALITATIVE_MAP` 见 `config/ablation.py`；LOFO 本身不区分真协同与非线性主效应。

---

## 6. 结果产物

- `data/_meta/ablation_v2.json`：LOFO Δ 结果；
- `data/_meta/ablation_stats_v2.json`：统计判定；
- `logs/ablation_stats_v2.md`：统计报告；
- `data/_meta/stage1_readiness.json`：三项准入状态；

OOS 不在本轮结果文档中报告。
