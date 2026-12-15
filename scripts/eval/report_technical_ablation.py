"""从完整 D 归档生成研究结论，不重新评分或训练。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from config import pipeline as cfg
from config.research import DIAGNOSTIC_YEARS
from core.eval.fold_archive import file_sha, read_json
from core.models.technical_ablation import ARMS
from scripts.experiments.train_technical_ablation import OUT

REPORT = cfg.ROOT/'docs/当前分析结果/趋势执行对齐_D结果.md'


def pp(x):
    return f'{100*x:+.4f}'


def interval(stats):
    lo, hi = stats['ci95']
    return f'[{pp(lo)}, {pp(hi)}]'


def decision(primary, secondary):
    if primary['passes_positive_gate']:
        text = '保留现有手工技术派生：在共享路径之上，D1 相对 D0 的头部增量通过预登记门。'
    elif primary['passes_negative_gate']:
        text = '该实现中加入手工技术派生削弱了头部泛化；优先诊断 D0 的跨年稳定性，不改按族子集，也不推广到所有派生。'
    else:
        text = '未检出手工技术派生在基础路径之上的稳定增量；不能据此删除派生或声称两种输入等价。'
    if secondary['passes_positive_gate']:
        text += '同时，D1 相对 D2 通过正向门，说明在当前快照表达之外仍有可利用的路径信息或容量。'
    elif secondary['passes_negative_gate']:
        text += 'D1 相对 D2 通过负向门，不支持为这套技术快照再加该路径分支。'
    else:
        text += 'D1 相对 D2 未过方向门，不把额外路径当成已证实的增量。'
    return text


def render(summary, annual, execution):
    a, b = (summary['comparisons'][k] for k in ('D1_minus_D0', 'D1_minus_D2'))
    annual = annual.assign(arm=annual.model.str.split('_s').str[0])
    execution = execution.assign(arm=execution.model.str.split('_s').str[0])
    terminal = annual.loc[annual.horizon.gt(0)].groupby(['arm', 'horizon']).mean(numeric_only=True)
    segments = annual.loc[annual.horizon.eq(-1)].groupby(['arm', 'segment']).mean(numeric_only=True)
    lines = ['# D：310 行路径与手工技术派生的年度消融', '',
             '2012–2024，13 年×三臂×双 seed（7/27），78 份权重和折外分数封存。候选和训练键对齐 C；全部为开发证据，不改生产、不读取 OOS。', '',
             '比较和容量详见 [D 输入审计与冻结协议](趋势执行对齐_D输入边界审计.md)。D0=路径，D1=路径＋派生，D2=派生；R10 原始收益监督、无 `_cs`，不与 C 的 49 列模型作因果比较。', '',
             '## R10 Top5 费前超额（pp/笔）', '',
             '|比较|年均差|95% 年度区间|正向年 / 去 2021–22|剔除后差与95%区间|BH q|方向门|',
             '|---|---:|---:|---:|---:|---:|---|']
    for name, r in (('D1−D0（主）', a), ('D1−D2（次）', b)):
        full, sub = r['annual'], r['excluding_reused_years']
        verdict = '正向' if r['passes_positive_gate'] else '负向' if r['passes_negative_gate'] else '未通过'
        lines.append(f'|{name}|{pp(full["mean"])}|{interval(full)}|{full["positive_years"]}/13、{sub["positive_years"]}/11|'
                     f'{pp(sub["mean"])} {interval(sub)}|{r["q"]:.4f}|{verdict}|')
    lines += ['', '|比较|30 日块 95% 区间 / 80% MDE|20 日|40 日|', '|---|---:|---:|---:|']
    for name, r in (('D1−D0', a), ('D1−D2', b)):
        cells = [f'{interval(r["blocks"][str(n)])} / {100*r["blocks"][str(n)]["mde80"]:.4f}' for n in (30, 20, 40)]
        lines.append('|'+ '|'.join([name, *cells])+'|')
    lines += ['', '|年度|D1−D0|D1−D2|', '|---|---:|---:|']
    lines += [f'|{y}|{pp(a["by_year"][str(y)])}|{pp(b["by_year"][str(y)])}|' for y in summary['years']]
    lines += ['', '年与 seed 等权；缺价不替补、不重排。完整案例并不代表全部候选；重叠训练历史不是 13 次独立实盘。', '',
              '## 持有路径与执行诊断', '',
              '|臂|R5 超额|R10 超额|R15 超额|R10 报价覆盖|五槽代理日净收益|', '|---|---:|---:|---:|---:|---:|']
    net = execution.groupby(['year', 'model', 'arm']).net_return.mean().groupby('arm').mean()
    for arm in ARMS:
        row = terminal.loc[(arm, 10)]
        values = [pp(terminal.loc[(arm, h), 'top5_excess']) for h in (5, 10, 15)]
        lines.append('|'+ '|'.join([arm, *values, f'{row.top5_observed/row.top5_selected:.2%}', pp(net[arm])])+'|')
    lines += ['', '相同完整 15 日路径样本的分段对数超额（100×log 收益，可加）：', '',
              '|臂|第1日|第2–5日|第6–10日|第11–15日|', '|---|---:|---:|---:|---:|']
    for arm in ARMS:
        v = [pp(segments.loc[(arm, s), 'log_excess']) for s in ('1-1', '2-5', '6-10', '11-15')]
        lines.append('|'+ '|'.join([arm, *v])+'|')
    lines += ['', '五槽、固定十日、买卖各 0.5%、零滑点代理（不是经确认的实盘执行）。年均配对日净收益差：', '']
    for name, r in (('D1−D0', a), ('D1−D2', b)):
        e = r['execution']
        lines.append(f'- {name}：{pp(e["mean"])} pp/日，年度区间 {interval(e)}，正向 {e["positive_years"]}/13 年。')
    lines += ['', '## 结论与下一步', '', decision(a, b), '',
              'E 先用封存分数诊断年度与点时市场状态下的技术表现，再决定是否需要一个上下文增量臂。不得通过改成本、退出或选宽度挽救结果；若选股与执行不同向，先定位执行缺口。', '',
              '`data/experiments/trend_execution_alignment/stage_d_v1/summary.json` 保留逐年/逐 seed 配对量、有效日、区间和 MDE；各年 `evaluation.json` 绑定日表与交易。', '']
    return '\n'.join(lines)


def main():
    summary = read_json(OUT/'summary.json')
    if summary['id'] != OUT.name or tuple(summary['years']) != DIAGNOSTIC_YEARS:
        raise ValueError('D report requires all registered years')
    for name in ('protocol', 'sources'):
        if file_sha(OUT/f'{name}.json') != summary[f'{name}_sha256']:
            raise ValueError('summary provenance changed')
    annual = pd.read_parquet(OUT/'annual_means.parquet')
    data = []
    for y in summary['years']:
        path = OUT/str(y)/'execution_daily.parquet'
        if file_sha(path) != read_json(path.parent/'evaluation.json')['files'][path.name]:
            raise ValueError('execution artifact changed')
        data.append(pd.read_parquet(path, columns=['year', 'model', 'net_return']))
    content = render(summary, annual, pd.concat(data, ignore_index=True))
    with REPORT.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(content)
    print(REPORT, flush=True)


if __name__ == '__main__':
    main()
