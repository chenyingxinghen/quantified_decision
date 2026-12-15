"""C 汇总，保持预登记主比较和 R10 任务。"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from config import pipeline as cfg
from core.eval.fold_archive import read_json

ROOT = cfg.ACTIVE_DATA_DIR/'experiments/trend_execution_alignment/stage_c_v1'
REPORT = cfg.ROOT/'docs/当前分析结果/趋势执行对齐_C结果.md'


def main():
    result = read_json(ROOT/'summary.json')
    r = result['primary']
    a, ex = r['annual'], r['without_reused']
    d = pd.read_parquet(ROOT/'annual_means.parquet')
    terminal = d.loc[d.horizon.gt(0)].groupby(['family', 'horizon']).mean(numeric_only=True)
    segments = d.loc[d.horizon.eq(-1)].groupby(['family', 'segment']).mean(numeric_only=True)
    lines = ['# C：R1/R10 策略尺度监督结果', '',
             '日期：2026-12-11。两臂×两 seed×13 年，52 份模型、归一化、候选和折外分数封存。', '',
             '仅改变监督目标，训练/评价与统计见 [C 冻结协议](趋势执行对齐_C冻结协议.md)。2012–2024 全部为开发证据，不作生产晋级；无 OOS、无成本/退出参数搜索。', '',
             '## 主结果：R10 监督 − R1 监督', '',
             f'- R10 Top5 费前超额年均配对差 **{100*a["mean"]:+.4f}pp/笔**；年度 95% 区间 **[{100*a["ci95"][0]:+.4f}, {100*a["ci95"][1]:+.4f}]pp**。',
             f'- 正向 {a["positive_years"]}/13 年；排除 2021/2022 后 {ex["positive_years"]}/11 年，差 {100*ex["mean"]:+.4f}pp，区间 [{100*ex["ci95"][0]:+.4f}, {100*ex["ci95"][1]:+.4f}]pp。',
             f'- 主比较族仅一个，BH q={r["q"]:.4f}；通过预登记正向门：**{r["passes_positive_gate"]}**。',
             '- 非显著不等于两目标等价；重叠训练历史不是独立实盘。', '']
    for block, b in r['blocks'].items():
        lines.append(f'- {block} 日块 95% 区间 [{100*b["ci95"][0]:+.4f}, {100*b["ci95"][1]:+.4f}]pp，80% MDE={100*b["mde80"]:.4f}pp。')
    lines += ['', '|年份|R10−R1 超额差（pp/笔）|', '|---|---:|']
    for year, value in r['by_year'].items():
        lines.append(f'|{year}|{100*value:+.4f}|')
    lines += ['', '## 头部持有与延续诊断', '',
              '年、seed 等权；费前与超额为百分比/笔，不是日收益。缺价保持 NaN、不重选 Top5；有完整案例选择偏差。', '',
              '|监督|R5费前 / 超额|R10费前 / 超额|R15费前 / 超额|R10报价覆盖|', '|---|---:|---:|---:|---:|']
    for family in ('r1', 'r10'):
        cells = [family]
        for h in (5, 10, 15):
            row = terminal.loc[(family, h)]
            cells.append(f'{100*row.top5_gross:+.3f} / {100*row.top5_excess:+.3f}')
        row = terminal.loc[(family, 10)]
        cells.append(f'{row.top5_observed/row.top5_selected:.2%}')
        lines.append('|'+ '|'.join(cells)+'|')
    lines += ['', '完整 15 日路径共同样本的分段对数超额（100×log 收益，可加）：', '',
              '|监督|第1日|第2–5日|第6–10日|第11–15日|', '|---|---:|---:|---:|---:|']
    for family in ('r1', 'r10'):
        lines.append('|'+family+'|'+ '|'.join(f'{100*segments.loc[(family, s), "log_excess"]:+.4f}' for s in ('1-1', '2-5', '6-10', '11-15'))+'|')
    execution = result['execution_daily_paired']
    lines += ['', '## 执行代理', '',
              '固定五槽十日、买卖各0.5%压力成本、零滑点代理；缺价/开盘限额延迟退出，失败不事后补选；年末不强平。尚无真实可核查持有/滑点契约，不能称为实盘验证。', '',
              f'- 日净收益的 R10−R1 年均配对差 {100*execution["mean"]:+.4f}pp/日，年度区间 [{100*execution["ci95"][0]:+.4f}, {100*execution["ci95"][1]:+.4f}]pp，正向 {execution["positive_years"]}/13 年。',
              '- 不用账户终值代替选股能力，也不根据账户改退出、降费或加过滤。', '',
              '## 结论与下一步', '']
    if r['passes_positive_gate']:
        lines.append('本固定 MLP 配方下，策略尺度监督提供了通过预登记门的 R10 头部增量；仍须结合执行区间和分段延续核验，不能直接生产晋级或外推到其他架构。')
    elif a['ci95'][1] < 0:
        lines.append('本固定 MLP 配方下，直接换成 R10 原始收益监督反而劣化主终点。它否定这次最小目标替换，不是否定全部策略尺度学习；不继续扫期限、损失或目标尺度来挽救该臂。')
    else:
        lines.append('没有检出跨年稳定的 R10 原始收益监督增量；不能宣布期限等价，也不能依据某一好年份晋级。保留实际区间和 MDE，不密集扫期限/尺度。')
    lines += ['', '按预先计划，D 仍固定 R10 任务，用路径/路径＋派生/派生三臂回答表达问题，而不是事后挑选更有利监督。D 前置审计发现：49 列含 6 列市场/行业关系、8 列估值/基本面/规模、2 列状态，只有 33 列个股技术派生；最长派生依赖至少 310 个股报价行，且 `_cs` 含截面参照。详见 [D 输入边界审计](趋势执行对齐_D输入边界审计.md)。', '',
              'D 尚未训练，E 上下文增量尚未启动。它们必须先解决历史与截面信息等价、共享分支和容量预算，不能以旧 60 日四路或推理遮列冒充公平消融。', '',
              '档案：`data/experiments/trend_execution_alignment/stage_c_v1/`。逐年 `complete.json` 绑定权重与归一化，`evaluation.json` 校验逐日终点/入选/执行与交易；全期 `summary.json`、`annual_means.parquet`。', '']
    REPORT.write_text('\n'.join(lines), encoding='utf-8')
    print(REPORT)


if __name__ == '__main__':
    main()
