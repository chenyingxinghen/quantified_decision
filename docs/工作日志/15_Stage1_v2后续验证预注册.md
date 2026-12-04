# Stage 1 v2 后续验证预注册：A1 三层口径 + A2 列数匹配对照（2026-12-04）

> **性质**：预注册。在首次执行 A1/A2 **之前**写定；执行中不得修改指标、判据与口径。
> 前置：`docs/工作日志/14_Stage1_v2完整结果.md`（Stage 1 v2 正式结果）。
> 配套代码：`scripts/pipeline/34_stage1_v2_metrics.py`（A1）、`35_stage1_v2_colcount_control.py`（A2）。

---

## 1. 为什么做这两件事

Stage 1 v2 只报了主判据 `NDCG@5` 一层，且 LOFO 的 Δ 与组列数存在显著相关（15 点 Spearman ρ=+0.588, p=0.021）。因此必须补两件事：

- **A1**：三层口径补全，回答「排序分高是否等于能赚钱、市值风格是否在撑收益」；
- **A2**：列数匹配替换对照，回答「G1/G2 的 Δ 是真信息还是维度效应」。

这两项都**不动标签、不改训练口径、不开 OOS**。

---

## 2. A1 三层口径

### 2.1 对象与口径

- 对象：**49 列全集模型**，三臂（Ridge / LightGBM / MLP3），种子 `[7,17,27,37,47]`；
- 训练与评估完全复用 Stage 1 v2 口径：训练 2009–2022 完成事件（12% 日抽样），评估 2023–2024 全池（purge 60 日）；
- 指标实现与 Stage 1 v2 相同（同一套 `fit_predict`），只增加诊断层，不改模型；
- 成本：买 0.0008 / 卖 0.0013，往返 0.0021。

### 2.2 第一层：全局诊断

| 指标 | 定义 |
|---|---|
| `rank_ic` | 每日 Spearman(score, eval_energy)，取均值 |
| `icir` | 日 IC 均值 / 标准差 |
| `ic_pos_ratio` | 日 IC > 0 的比例 |
| `rank_ic_mkt_neutral` | 每日把 score 与 eval_energy 对 `log_mktcap_cs` 做截面线性去均值后再算 Spearman，取均值 |
| `cap_only_ndcg@5` | 仅按 `log_mktcap_cs` 排序的 NDCG@5（风格对照基线） |

### 2.3 第二层：头部精度

| 指标 | 定义 |
|---|---|
| `ndcg@5` | 主判据 |
| `random_ndcg@5` | 每日随机排序的 NDCG@5 均值（同 seed） |
| `top5_excess` | Top5 的 eval_energy 均值 − 当日池均值 |
| `top5_topq_excess` | 分数前 5% 分位组的 eval_energy 均值 − 当日池均值 |
| `bucket_ic` | 按分数切 5 档，各档 eval_energy 均值（单调性） |

### 2.4 第三层：可执行性

| 指标 | 定义 |
|---|---|
| `trade_net_excess_mean` | Top5 中可完成事件的 `event_return − 0.0021` 均值 |
| `trade_net_excess_median` | 同上中位数 |
| `trade_net_positive_ratio` | 净超额为正的比例 |
| `pool_baseline` | **无选择基准**：事件池（`can_enter=1 & event_observed=1`）内随便选一只的 `event_return − 0.0021` 均值/中位/正比例/月度胜率 |
| `trade_net_edge_vs_pool` | `trade_net_excess_mean − pool_baseline.mean`，即**选择带来的增量** |
| `top5_event_coverage` | Top5 中 `can_enter=1` 的比例（其余为非事件，无终点收益） |
| `top5_censored_ratio` | Top5 中 `can_enter=1 & event_observed=0` 的比例（终点未确认） |
| `monthly_net_excess` | 按信号月分组的净超额均值序列 |
| `monthly_positive_ratio` | 月度净超额为正的比例（与池基线对比） |
| `month_max_share` | 最大单月对全部月份合计的贡献占比（集中度） |
| `top5_cap_percentile` | Top5 的 `log_mktcap_cs` 均值（越大越偏大盘） |

> **为什么必须有无选择基准**：事件标签按趋势阶段构造，样本天然偏正（出场规则会截取趋势），
> 且入场时无法知道趋势会形成。因此 Top5 的**绝对**净超额不能直接当作可交易收益，
> 必须减去池基线，剩下的才是模型选择带来的增量。

### 2.5 分层诊断

- 按 `can_enter / event_observed` 分层：`完成事件域`、`删失域`、`非事件域`，各自计算 NDCG@5 与 Top5 超额；
- 删失域样本若过少（< 1000 行）只报计数，不报结论。

### 2.6 A1 判读

不设通过/不否决门槛，只做描述性判读。三条预注册问题：

1. `ndcg@5` 是否显著高于 `random_ndcg@5`？
2. `trade_net_edge_vs_pool`（选择增量）是否为正？绝对值 `trade_net_excess_mean` 只作参考，不作结论依据。
3. 模型是否只是市值代理？判据：`cap_only_ndcg@5` 与 `ndcg@5` 的差、`top5_cap_percentile`、`rank_ic_mkt_neutral` 与 `rank_ic` 的差。

若第 2 条为负 → 结论只能是「有排序技能但无可交易边际」。

---

## 3. A2 列数匹配替换对照

### 3.1 问题

LOFO 的 Δ 同时包含「信息损失」与「模型维度收缩」。现有噪声零假设（空背景加 n 列噪声 vs 随机）不是同一操作，未覆盖 LOFO 的维度效应。

### 3.2 设计

对 **G1（17 列）与 G2（20 列）**（G1 是三臂一致承重组，G2 列数最多最易受维度效应污染）：

```text
Δ_real    = Perf(49 真实列) − Perf(49 − n 列，拿掉 Gj 的真实列)
Δ_replace = Perf(49 真实列) − Perf(49 列，Gj 的 n 列换成「逐列独立置乱」版本)
```

- **置乱控制**：把 Gj 的每列按 code 内行随机打乱（保留每列的分布、列数与整体方差，破坏其与目标的关系）；
- 均匀噪声控制沿用 `ablation_stats_v2.json` 已有 p95，不重复计算；
- 三臂、五种子、同一训练/评估口径、同一 `fit_predict` 实现。

### 3.3 判读（含口径补充）

> **口径补充（2026-12-04 07:30，A2 运行中补充）**：三个模型满足恒等式
> `B(49 列，Gj=置乱列) = C(29 列真) + n 列惰性列`，因此
>
> ```text
> Δ_inject = Δ_replace − Δ_real = 惰性列注入惩罚
> ```
>
> 该惩罚是纯维度/噪声效应的度量：把 n 列惰性列塞进 29 列真列模型里，
> 若模型只因维度收缩或方差惩罚而掉分，Δ_inject 就会与 Δ_real 同量级。
> 早先版本只比较 Δ_real 与 Δ_replace，无法区分两种解释，现按分解判读。

| 情形 | 结论 |
|---|---|
| `\|Δ_inject\| ≪ \|Δ_real\|` | 惰性列注入无害 → Δ_real 来自 Gj 真列的信息，**真承重** |
| `Δ_inject ≈ Δ_real` | 损失主要来自维度/噪声效应，G1/G2 的 Δ 不是信息贡献 |
| `Δ_inject > Δ_real` | 反常：惰性列优于真列，需复核机制 |

判定阈值预注册：`|Δ_inject| < 0.25·|Δ_real|` 记为「真信息」。

### 3.4 产物

- `data/_meta/colcount_control_v2.json`：每格的 with / real_without / replace 三组性能与 Δ；
- `logs/colcount_control_v2.md`：对照表。

---

## 4. 不做的事

- 不开 OOS（2025–2026 继续锁定）；
- 不改标签层与训练口径；
- 不做完整 Δ(k) 曲线；
- 不做 G1/G2 列级拆解（等 A2 判定后再决定是否值得）。
