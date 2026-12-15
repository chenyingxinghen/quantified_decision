# quantified_research

本分支研究模型，不改变生产绑定。原始数据库只读；开发样本截止 2024-12-31。`oos/` 延续一次性报告隔离，不参与训练、选型或本轮复评。

## 现役结构

- `config/`：时间边界、模型配置、白名单和登记的诊断协议。
- `core/data/`、`core/features/`、`core/labels/`：清洗、点时特征与标签，包括统一的年度 R1 样本。
- `core/models/`、`core/eval/`：可复用模型、训练与评价。年度诊断固定持有尺在 `core/eval/fixed_holding.py`；旧事件尺、倾斜尺与账户回放仍可作诊断，不能替代年度主尺。
- `scripts/pipeline/`、`scripts/panels/`：基础数据、标签和面板入口；`scripts/models/`、`scripts/experiments/`、`scripts/eval/`：训练、登记研究和只读验分。现役入口不从归档导入。
- 当前模型迭代见[四目标交互收益路线](docs/当前工作计划/四目标交互收益路线.md)：复用市场、行业、阶段、个股四路预测，只训练融合读出并按开发账户扣费净收益调参，不改生产绑定。
- 新检验的[点时基本面增量](docs/当前工作日志/基本面增量_I结果.md)未过预登记门，已关闭该输入臂；C 的 R10＋MLP 仍是开发研究参照，不作生产晋级。
- 当前模型优化按[双 alpha 收益路线](docs/当前工作计划/双alpha收益路线.md)。**职责边界（用户明确）：只让模型排序排准，判据为 Rank IC / Top-K 费前超额；执行侧复刻自 quantified_decision，其诊断用原项目回测交易可视化，账户净收益不作模型胜负判据。** [排序质量对照](docs/当前工作日志/排序质量对照_监督目标与模型族.md)：energy_raw 监督全面优于 R10（IC 差 −0.0642、0/13 反超，保持现役监督）；同监督 energy_raw 下四路联合 joint 排序最优（IC +0.1100 > MLP 单路 +0.1032 > GBDT +0.1016，均同 annual 边界；Top5 超额 +0.682 vs +0.495 vs +0.398pp），用户的四支路设计在"排序排准"目标下成立；单路内部 MLP 优于 GBDT。[输入消融](docs/当前工作日志/排序质量对照_监督目标与模型族.md)对照五进一步定位贡献：遮 stage 的 IC −0.0046（11/13 年）、遮 industry −0.0020（10/13）、遮 market +0.0004（4/13），即 stage/industry 是正的协同贡献者、market 对截面排序几乎无贡献。[早期实测记录](docs/当前工作日志/双alpha收益_前视修正与WF实测.md)含两处已更正的口径错误（industry 行业级分数被当个股分数、stage 检测器被用收益尺子量，结论已撤回）。行业面板 2009–2012 经旧版行业名映射补齐，旧版归档于 `docs/archive/2026-12-12/industry_panel_v1/`。
- `docs/当前分析结果/`：本轮[研究计划](docs/当前分析结果/模型系统性审视优化计划_261211.md)、[年度冻结协议](docs/当前分析结果/model_diagnostic_protocol.md)、[年度审计结果](docs/当前分析结果/stage0_diagnostic_report.md)和[趋势执行 A/B 协议](docs/当前分析结果/趋势执行对齐_AB冻结协议.md)。下一阶段的[趋势延续与执行对齐优化计划](docs/当前工作计划/趋势延续与执行对齐优化计划_261211.md)放在 `docs/当前工作计划/`。旧源码、报告与结果按日期放在相应的 `archive/` 下，不是现役入口。

## 当前损失轴与边界复核

2026-12-12 开始执行 [joint 损失轴](docs/当前工作计划/joint损失轴_冻结协议.md)：MSE、Huber、MSE＋同日 pairwise 三臂，2012–2024 双 seed。训练前审计发现旧 `joint_energy` / `joint_ablation` 的 energy 标签仅按信号日隔离，部分事件实际在预测年结束；因此上文对照四/五的“严格无前视”前提不成立，绝对表现及结构/消融结论需在成熟边界修正后复核。本轮按真实 `exit_date` 隔离，并重训 MSE 对照；不覆盖旧档案，不读 OOS、不改生产。入口 `scripts/experiments/train_joint_loss.py`、`scripts/eval/evaluate_joint_loss.py`。

损失轴已完成：[结果](docs/当前工作日志/joint损失轴_结果.md)。78 个模型全部封存；混合损失相对修正后的 MSE：IC +0.001844、13/13 年正、BH q=.00460，涨跌日均正；Top5 +0.0506pp、9/13 年正、q=.0893，区间跨零。结论是整体排序增益成立于开发对照，但头部增益未过门，不宣称全面改善、不替换基线；Huber 无足够增益证据。

时间窗口轴也已完成：[结果](docs/当前工作日志/joint时间窗口轴_结果.md)。2015–2024同窗下，近1/3年IC与Top5平均均落后全历史；近5年IC几乎相同、Top5 +0.2761pp（7/10正，1年重合），但六项BH q=.1713，未过全面改善门，保留全历史基线、近5年只作头部候选。季度IC不单调衰减，未证明最优重训频率；头部指数暂不扫描。

模型设计转向[信息流与三输出](docs/当前工作计划/信息流与三输出_冻结协议.md)：年度入口此前只训练score，旧路径头未接入，market仅门控；归档旧试验曾做三输出，但未延续至年度训练。新版本保留60日有序摘要、T日状态、覆盖和池化前跨路交互，并显式训练排序/市场路径/个股路径。2015/2019/2024双seed初筛已完成：[结果](docs/当前工作日志/信息流与三输出_结果.md)。原结构补监督IC +.006413、Top5 +.4510pp；新三输出相对原三输出IC −.003720、Top5 −.3536pp，三年头部均落后；八项探索BH均未过门，路径形状MAE未胜端点直线，不晋级、不自动扩展年度。不读OOS、不改生产或执行。

退化诊断的[训练成熟度内部验证](docs/当前工作计划/训练成熟度内部验证_冻结协议.md)已完成：[结果](docs/当前工作日志/训练成熟度内部验证_结果.md)。2014/2018/2023、原/新三输出双seed固定16轮，204份逐轮权重全部验签。新结构8→16轮训练三项MSE均下降，但验证残差MSE六组全升、市场MSE五组升；验证energy IC均值−.005736、R10 IC−.002184，不支持仅靠延长训练修复。市场共享/耦合传播仍是待干预假设，未确证因果冲突；不选择epoch、不读取2024预测年、不替换基线。

[市场辅助梯度隔离](docs/当前工作计划/市场辅助梯度隔离_冻结协议.md)已完成：[结果](docs/当前工作日志/市场辅助梯度隔离_结果.md)。204份权重验签；仅detach市场头输入、保留市场前向。固定8轮验证energy/R10 IC平均+.002045/+.000905，16轮+.005916/+.009131，但2018排序未稳定改善；市场验证MSE两轮各六组全改善，支持缓解市场辅助过拟合，不证明排序全面恢复。同配置GPU重训后期轨迹存在可见差异，不以小幅均值确证增量；不选epoch、不晋级。

[市场辅助低频更新结果](docs/当前工作日志/市场辅助低频更新_结果.md)：第8轮市场验证MSE下降12.6%（6/6），energy/R10 IC差为+.000248/−.001841，排序无稳定增益。[协议](docs/当前工作计划/市场辅助低频更新_冻结协议.md)：同链路every1/every4配对重训；每4个8日块累计有效标签加权平均的市场梯度，用单一AdamW注入，排序/残差每块更新。不乘4，因此辅助累计强度及专属参数优化器时钟也改变，非纯频率因果对照；固定内部三折双seed16轮、不选epoch、不晋级。

[市场交互限制](docs/当前工作日志/市场交互限制_结果.md)、[四种梯度方向](docs/当前工作日志/市场梯度方向_结果.md)和[独立市场分支容量](docs/当前工作日志/独立市场分支容量_结果.md)已封存。只让市场监督学习市场状态并未消除过拟合；8346→1738参数使第8轮市场验证MSE降46.6%（6/6），但Energy/R10 IC差仅+.001161/+.000586，双种子方向不一致，不晋级。[性能实测](docs/当前工作日志/多日并行_性能验证.md)采用单模型2日并行，[双流测试](docs/当前工作计划/市场梯度方向与容量_冻结协议.md)吞吐仅串行的0.962倍。[路径复用诊断](docs/当前工作日志/路径复用诊断_结果.md)显示市场路径在内部验证窗没有超过零预测的技能，加回公共路径使个股路径误差放大38–88%；隔离市场梯度后Top5费前超额小幅正差，但不足以晋级。

R10 排序实验使用 `scripts/experiments/train_r10_settled.py`。到期停牌顺延到首个复牌日开盘，持有期间退市记为 −50%。[六年同名单复算、训练命令与边界](docs/当前工作日志/R10停牌顺延与退市结算复核.md)记录了新口径，原封存实验的入口保留旧口径。

## 年度模型诊断

从项目根使用 `config.pipeline.TORCH_PYTHON` 指定的解释器（联机机器为 `G:/ai_proj/quantified_decision/.venv/Scripts/python.exe`）。已具备开发面板时，不必重建数据；跑诊断时不要刷新白名单、特征或行情。

```bash
PY='G:/ai_proj/quantified_decision/.venv/Scripts/python.exe'
"$PY" -X utf8 -B -m pytest -q
"$PY" -X utf8 -B -u scripts/experiments/diagnose_models.py --preflight --years 2012 2024
"$PY" -X utf8 -B -u scripts/experiments/diagnose_models.py
"$PY" -X utf8 -B -u scripts/eval/summarize_model_diagnostics.py
```

训练入口单进程持锁；`--years` 可只补指定年度，已封存的臂不重训。结果在 `data/experiments/model_diagnostics/annual_r1_joint_v2/`，权重与归一化、候选和分数分开绑定。汇总只读封存分数，换评价尺不重训；仅有部分折时可用 `--partial` 验证档案，不做模型胜负判定。历史回归可显式运行 `-m pytest -q tests/archive/261210`。

## 重建开发数据

依次运行 `scripts/pipeline/` 中的 `build_clean.py --development`、`align_clean_schema.py`、`build_market_daily.py --development`、`build_blocks.py`；特征顺序为 `build_features.py`（A）→ `build_features_residual.py`（A′）→ `build_features_liquidity.py`（I/J）→ `build_features_age.py`（B）→ `build_features_context.py` → `build_features_position.py` → `add_reused_cs.py`。空数据根应从 `config/feature_whitelist.csv` 初始化 `data/_meta/feature_whitelist.csv`，不要复跑历史特征筛选覆盖它。

`build_event_labels.py --development` 生成 v2 标签，`build_causal_event_labels.py` 生成因果事件尺；然后从 `scripts/panels/` 运行 factor、market、industry、rank index 和 stage 面板入口（rank index 用 `--development`）。需要关键点批次时先 `calibrate_keypoint.py` / `calibrate_causal_keypoint.py`，再运行对应 `build_keypoint_panel.py` / `build_causal_keypoint_panel.py` 的 `--split train`、`--split val`。

传统模型的训练前门禁仍是 `scripts/models/check_stage_b.py`；重构会使旧代码指纹失效，应在准备重训传统模型时重新通过门禁。本轮年度 R1 对照不重建传统模型权重或改费率配置。
