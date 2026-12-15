# C：R1/R10 策略尺度监督冻结协议

日期：2026-12-11。阶段 A/B 的选择与执行口径不变；本阶段无论 A/B 的 R1 结果如何均开展，不以其诊断选臂。机器档案：`data/experiments/trend_execution_alignment/stage_c_v1/`。

## 唯一变化

同一个 FlatMLP（49→128→64→1、GELU）比较 C0=R1 与 C1=R10 原始复权收益。两臂使用相同候选、同一组 R1/R10 均有限的训练行、同一归一化、配对 seed 7/27、固定八 epoch、AdamW lr=.001/weight_decay=.0001/clip=5，逐年扩窗（2010 起）。目标都除固定 0.05，不按期限调尺度；标签尺度差异是原始收益目标自身的一部分，不新增变换/排序损失轴。训练日块按年度内八日分块，批次以配对 seed 相同顺序打乱。

旧 R1 档案不能当作 C0，因为共同样本与隔离已变。归一化为共同训练行的确定性等距最多 200,000 行，NormStats 同一份。训练结束先存权重，再存完整候选分数和清单。训练停止不读取评价年表现。

## 边界与候选

- 信号 T 使用 T 日已有特征；收益 `O_adj(T+1+h)/O_adj(T+1)-1`。
- 对评价年首交易日索引 i，最后允许的训练信号日 i−17，最长诊断终点 i−1；逐条验证 `signal_idx+16 < test_first_idx`。
- 每个训练年度的标签报价只用当年，不跨年度借价（与 A/B 口径一致，比仅开发期末截断更保守）。训练 R1/R10 有共同有限遮罩；R15 不参与监督。
- 完整评价候选与旧年度封存的 `universe.parquet` 一致，不根据未来报价筛选。评分归一化只来自本折共同训练样本。
- 不读取 2025 以后报价、不写原始数据库、不改变白名单/行情/生产绑定。

## 终点与统计

主比较为 C1−C0 的 R10 Top5 费前超额（同日完整案例候选等权基准）。沿用 A/B 缺失披露、分段延续及五槽十日固定费用执行代理；R5/R15、Top20/50为诊断，不选期限。

先等权平均两个 seed，逐年配对；13 年年均差、t 区间，排除 2021/22 的 11 年单列。方向门 10/13 与 9/11，正向 95% 区间且 BH q<.05（本阶段一个主比较）。年内 30 日块 bootstrap 2,000 次，20/40 日敏感性；年等权，不跨年抽块。报告 MDE，不以不显著宣布期限等价。

C 结果不改变 D 的预指定 R10 目标。不挑赢家再换 D 标签。不生产晋级；开发年重用和跨阶段自适应选择均保留披露。

## 运行

先覆盖/吞吐 pilot（2012、2024），再全 13 年；不得减少年份宣判。

```bash
PY='G:/ai_proj/quantified_decision/.venv/Scripts/python.exe'
"$PY" -X utf8 -B -u scripts/experiments/align_supervision.py --preflight --years 2012 2024
"$PY" -X utf8 -B -u scripts/experiments/align_supervision.py --years 2012 2024
"$PY" -X utf8 -B -u scripts/experiments/align_supervision.py
```
