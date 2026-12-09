# quantified_research

量化研究分支：数据地基 + 四模型架构（market / industry / rank / stage）。
[设计规格](docs/design/)与[工作日志](docs/work_log/)分别维护。[历史归档](docs/archive/2026-12-05/)和工作日志保留原文：其中的旧路径、命令及实测结果只作历史证据，不可直接执行，也不代表本轮验证通过。

> `scripts/exp/` 是旧路径副本，已整体归档至 `docs/archive/2026-12-09/scripts/exp/`；现役探索实验统一在 `scripts/experiments/`。历史日志里的 `scripts/exp/` 按归档位置理解；日志 65/67 中的同名入口属于原项目 `quantified_decision`。

> 下列目录与命令以本工作树为准。只有归档可独立恢复、管线与阶段 B 门禁通过、独立复核通过后，才切换现役树；在此之前原树保持不变。

## 目录结构

```text
core/                       可复用的数据、特征、标签、评估和模型逻辑
scripts/
├── data/                   外部补充数据
├── pipeline/               数据构建、校验及保留的研究脚本
├── panels/                 四模型面板与样本索引构建
├── models/                 阶段 B、模型训练与单模型检验
├── eval/                   组合层评估
├── diagnostics/            专项诊断
├── experiments/            探索实验（隔离于默认训练入口）
└── common.py               现役构建脚本仍共用的工具
config/                     路径、标签、消融和模型配置

data/                       默认派生数据根（不进 git）
├── clean/                  清洗后的日频输入
├── blocks/                 板块构造产物
├── features/               market_panel_dev、industry_panel_dev、features_{year}、factors_{year}
├── labels/                 labels_{year} 和关键点标签
├── labels_causal/          因果事件标签
├── samples/                rank_index_{year}、stage_panel_{year}
├── experiments/            实验派生数据
├── supplement/             外部补充源（如东财业绩预告）
└── _meta/                  清单、特征白名单与检验报告
artifacts/models/           模型产物（不改默认选择）
database/                   原始库，只读（不进 git）
docs/design/                设计规格
docs/work_log/              历史过程与证据
docs/archive/2026-12-05/    旧文档归档
```

`scripts/pipeline/` 不是历史归档：开发样本的 clean、特征和标签仍复用这里的构建器。
例如 `scripts/pipeline/32_build_labels_v2.py` 仍被因果标签构建和阶段 B 调用。

## 补充因子（2026-12-06）

`core/features/anomalies.py` 从 baostock 源重建 34 列个股层因子（彩票/流动性/隔夜-日内/
52 周高点/基本面动量/趋势位置），落在 `data/features/factors_{year}.parquet`；
market / industry 面板各扩 8 列。调研依据与筛选实验见
[工作日志 41](docs/work_log/41_因子调研与筛选强度实验.md)。业绩预告若 baostock 同步滞后，
补充入口为 `scripts/data/fetch_forecast_supplement.py`。

## 外部源准入与特征层扩展门禁（2026-12-08）

`zzshare` 与 `easy-tdx-plus` 实测无数据增量、不满足准入，已写入[设计 04 §7](docs/design/04_特征层数据源扩展.md) 的淘汰侧。
库内候选源的扩展按[工作日志 55](docs/work_log/55_外部源准入与特征层扩展门禁.md) 跑到终判：
`scripts/data/build_market_source_features.py` 写实验派生与清单，`scripts/diagnostics/72_market_source_gate.py` 跑 §5 门禁；
交互感知修订后的结果为 `NO_PROMOTION_INCREMENT_FAILED`（旧单因子 IC / Ridge 版判定已证伪，留 `_meta/market_source_gate_linear_refuted.json` 作对照），权威面板与配置未改。

## OOS 一次性对比（2026-12-09）

按 `report_once` 解锁 2025–2026，派生数据隔离在 `oos/`，现役 `data/` 未改。研究侧 `rank_gbdt_causal` 与原项目 T147 NAM 的原生回测及同尺对比见[工作日志 65](docs/work_log/65_OOS双项目生产模型回测对比.md)：同尺选股无显著差异，原生执行口径不可直接比较。不改权重、阈值或现役数据；仅修正未使用的 `RANK_PRODUCTION` 名称常量。

## 关键约束

1. 原始库只读：`file:...?mode=ro`；派生数据写 `data/`。
2. 行业与财务 as-of；行业映射在 `data/industry_map.csv`。
3. 标签不下沉特征；`energy_label` 须与未来收益单调。
4. 市场级列不进截面模型（F 族红线）。
5. 交易成本显式传参：买 0.0008 / 卖 0.0013。
6. `--development` 是按 Train/Val 截断的有界样本模式，不是目录开关。OOS 2025–2026 锁定（`report_once`），不参与这里的构建或验证，不得为旧诊断回填。

## 环境

- 训练及阶段 B 使用已有解释器 `G:/ai_proj/quantified_decision/.venv/Scripts/python.exe`，其余入口按脚本依赖使用项目 Python。
- 本分支只复用该解释器与第三方库，不导入原项目代码、不读取其缓存、模型或结论。

## 从项目根目录运行

默认使用本项目的 `data/`，不需要设置 `QUANTIFIED_DATA_DIR` 或预建开发期镜像。以下是入口与执行顺序，不表示已验收；只在输入库和派生目录都经授权且仅含允许样本时运行，输入库仅以只读方式打开。已有匹配的派生数据时不必重建。

1. **阶段 A：构建。** clean、基础市场输入、标签和 rank 索引用各自的 `--development`：
   ```bash
   python scripts/pipeline/01_build_clean.py --development
   python scripts/pipeline/03_align_clean_schema.py --no-report
   python scripts/pipeline/04_build_market_panel.py --development
   python scripts/pipeline/19_build_blocks.py
   python scripts/pipeline/05_build_features.py
   python scripts/pipeline/12_build_features_a_prime.py
   python scripts/pipeline/16_build_features_ij.py
   python scripts/pipeline/17_build_features_b.py
   python scripts/pipeline/20_build_features_rest.py
   python scripts/pipeline/23_build_features_k.py
   python scripts/pipeline/18_add_reused_cs.py
   python scripts/pipeline/32_build_labels_v2.py --development --workers 2
   python scripts/panels/build_factor_panel.py
   python scripts/panels/build_market_panel.py
   python scripts/panels/build_industry_panel.py
   python scripts/panels/build_rank_index.py --development
   python scripts/panels/build_stage_panel.py
   ```
   市场、行业面板的默认输出与训练读取共用同一套 `data/features/*_panel_dev.parquet`；文件名中的 `_dev` 表示样本截止于 Val，不代表另一套目录。按年抽样或使用非默认行业口径时必须指定实验 `--out`（项目内用 `data/experiments/`，或指向独立输出目录），不得覆盖现役面板；另存面板不刷新现役侧车报告。
   因果事件标签构建入口是 `scripts/pipeline/58_build_labels_causal.py`；现役关键点标签为 v2 起点中心，标定与面板见[关键点趋势标签设计](docs/design/03_关键点趋势标签设计.md)；因果化版本已归档至 `docs/archive/2026-12-08/05_关键点标签因果化.md`。
2. **检查完整性、再过阶段 B。** 入口为 `python scripts/pipeline/00_pipeline_integrity.py` 和 `python scripts/models/check_stage_b.py`。报告分别写入 `data/_meta/integrity_report.json` 和 `data/_meta/stage_b_gate.json`；后者核对 22 项及当前数据和代码指纹。#20 分别调用 market、industry、Rank Transformer 及因果关键点真实入口，各做 seed 7/27、1 epoch。因果关键点使用固定的一年 Train/Val 烟测窗口，并检查三组 N/U/D 软目标、预测形状、逐组概率和及 Train 归一化；其 Train/Val 批次也纳入指纹。独立 smoke 不保存权重，不代替阶段 B 或模型准入；旧七分类训练入口已退役。
3. **阶段 C/D：检验与训练。** `scripts/models/train_market.py --mode check`、`scripts/models/train_industry.py --mode check` 分别做可预测性检验，不通过则不建对应模型。Rank 入口为 `scripts/models/train_rank_gbdt.py` 和 Transformer 对照 `scripts/models/train_rank.py`；因果 Rank 入口 `scripts/models/train_rank_gbdt_causal.py` 维持独立产物名，不改变默认模型。`scripts/models/train_stage_keypoint.py` 为现役 v2 诊断入口，`scripts/models/train_stage_keypoint_causal.py` 仅保留为归档对照。stage 的主判据是位置/事件口径（`scripts/diagnostics/49_event_accuracy.py`），不以 fwd20 收益定门禁；两份研究报告都不能当默认组合门控。在用的 `stage_panel_{year}` 基座和共享 `stage_label` 字段不因七分类训练器退役而移除。
4. **阶段 E/F：评估。** **现役组合层入口是 `scripts/eval/62_rank_combo_eval.py`**（因果尺上 rank_gbdt_causal Top5 核验，双 seed，default `--reps 1000`；核验产物另存 `data/experiments/combo_verify/`，不覆盖历史 `_meta/rank_retrain_eval.json`）；评价尺原语在 `core/eval/ruler.py`，`scripts/diagnostics/59_causal_vs_legacy.py` 同口径对照 legacy vs causal 两尺。专项诊断位于 `scripts/diagnostics/`。`scripts/eval/60_combo_backtest.py` 的三级联口径（market+industry+非因果 rank）结论已作废，**不可重跑**；仅其 builder 函数仍被 `56_exec_alignment.py`/`57_level_mismatch.py` 作取证诊断复用，不得当作现役组合结果。历史 `56_exec_alignment.py` 已从候选入口退役：Q0 的全表滚动可能跨证券，Q3b 固定尝试读 2025；历史源码与工作日志保留取证，不作为现役验收。阶段 F OOS 无限期搁置，不打开 2025–2026；见[实现计划与检验标准](docs/design/02_实现计划与检验标准.md) §4。
