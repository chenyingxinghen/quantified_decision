# I：基本面点时信息增量实测（不晋级）

2026-12-12。[冻结协议](../当前工作计划/基本面增量_冻结协议.md)；[登记簿](趋势执行对齐_实验登记簿.md)。**13 年配对主终点为 −0.0932pp/笔，6/13 年为正，年度 95% 区间 [−0.4026, +0.2162]pp，q=0.5240，未过门。这条输入增量臂关闭，不逐列定位、不扫参数。**

## 配置与判定

把 C 的 R10 MLP 输入从 49 列纯技术扩到 57 列（新增 as-of `fin_pub_date` 的 `pe_ttm, pb_mrq, ps_ttm, log_mktcap, roe_avg, yoy_ni, np_margin, liab_to_asset`）。训练样本键、折外边界、归一化抽样、8 epoch、 AdamW 超参、两个 seed、候选与执行规则全部绑定 C 的 `stage_c_v1`；唯一差别是输入列。训练前预检通过：8 列在 2012–2024 每年均存在，2012 训练池覆盖 89.6%–99.6%，2024 为 75.5%（`pe_ttm`）与 99.4%–100%（其余）。2012 单年双 seed 试跑 22 秒，完整 13 年训练 5 分 51 秒，使用 GPU。

|终点（新臂减 C R10）|年均差|95% 区间|正向年|
|---|---:|---:|---:|
|R10 Top5 同日费前超额，pp/笔|−0.0932|[−0.4026, +0.2162]|6/13；去 2021/22 为 5/11|
|五槽十日配对日净收益，pp/日|+0.0097|[−0.0173, +0.0366]|7/13|

按单 seed 的年均配对差为 seed7 −0.0659pp、seed27 −0.1207pp，各 7/13 年为正。30/20/40 日块区间均跨零。新臂绝对 R10 Top5 超额为 seed7 0.9428%、seed27 1.2467%，C 的 R10 为 1.0081% / 1.3621%；两端同向落后。每日 Top5 与 C R10 的平均重合仅 22.87%（9.67%–42.31%），说明 8 列显著改变头部名次，但没有把它变成收益。2020 年 −1.2665pp 是最大单年缺口，2024 年 +0.8927pp 是最大正向年；不据此挑年份或改配置。

## 边界与复核

全部为反复使用的开发年，不是独立样本外；未读取旧 OOS，未改生产绑定，未改费率或执行。权重、归一化、候选、全池分数、逐日/逐笔账户与两窗摘要封存于 `data/experiments/trend_execution_alignment/stage_i_fundamental_v1/`；182 个产物 SHA-256 复核通过，重跑入口只校验档案不重训。现役测试 **132 passed、9 subtests passed**。

```bash
PY='G:/ai_proj/quantified_decision/.venv/Scripts/python.exe'
"$PY" -X utf8 -B -u scripts/experiments/train_fundamental_increment.py
"$PY" -X utf8 -B -u scripts/eval/evaluate_fundamental_increment.py
```
