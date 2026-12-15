"""只读 A/B 档案，生成可复核的开发研究报告。"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from config import pipeline as cfg
from core.eval.fold_archive import read_json, file_sha

ROOT = cfg.ACTIVE_DATA_DIR/'experiments/trend_execution_alignment/stage_ab_v1'
REPORT = cfg.ROOT/'docs/当前分析结果/趋势执行对齐_AB结果.md'


def main():
    summary = read_json(ROOT/'summary.json')
    years = summary['years']
    if years != list(range(2012, 2025)):
        raise ValueError('all annual folds required')
    for y in years:
        folder = ROOT/str(y)
        manifest = read_json(folder/'complete.json')
        for name, sha in manifest['files'].items():
            if file_sha(folder/name) != sha:
                raise ValueError(f'corrupt {y}/{name}')
    daily = pd.concat([pd.read_parquet(ROOT/str(y)/'daily.parquet') for y in years])
    selected = pd.concat([pd.read_parquet(ROOT/str(y)/'selected.parquet') for y in years])
    selected['trend_observed'] = selected.trend20.notna()
    selected['trend_positive'] = selected.trend20.gt(0).where(selected.trend20.notna())
    daily[['family', 'seed']] = daily.model.str.rsplit('_s', n=1, expand=True)
    selected[['family', 'seed']] = selected.model.str.rsplit('_s', n=1, expand=True)
    lines = ['# 趋势延续与执行对齐：A/B 开发结果', '',
             '日期：2026-12-11。13 年（2012–2024）、4 臂×2 seed，复用封存 R1 分数，无重训、无 OOS、无生产变更。', '',
             '口径见[冻结协议](趋势执行对齐_AB冻结协议.md)。下列均为开发证据，不是独立确认。主终点为 R10 Top5 完整案例费前超额；缺价不记零、不补选。', '',
             '## 头部固定持有收益', '',
             '收益单位为百分点/笔，不是日收益；先平均每个模型/seed/年内日，再等权平均 seed 和年度。Top5 是每天的选股批次，不是账户收益。', '',
             '|模型|R5 费前 / 超额|R10 费前 / 超额|R15 费前 / 超额|R10 入选收益可观察比例|',
             '|---|---:|---:|---:|---:|']
    terminal = daily.loc[daily.horizon.gt(0)]
    annual = terminal.groupby(['year', 'family', 'seed', 'horizon']).mean(numeric_only=True)
    mean = annual.groupby(['family', 'horizon']).mean(numeric_only=True)
    for family in ('mlp', 'gbdt', 'joint_static', 'joint'):
        cells = [family]
        for h in (5, 10, 15):
            row = mean.loc[(family, h)]
            cells.append(f'{row.top5_gross*100:+.3f} / {row.top5_excess*100:+.3f}')
        row = mean.loc[(family, 10)]
        cells.append(f'{row.top5_observed/row.top5_selected:.2%}')
        lines.append('|'+ '|'.join(cells)+'|')
    lines += ['', '## 冻结主比较族', '',
              '|R10 Top5 超额差（pp/笔）|年均差|95% 年度区间|同向年 / 排除 2021–22|BH q|过正向门|',
              '|---|---:|---:|---:|---:|---|']
    for name, r in summary['primary'].items():
        a = r['annual']
        ci = a['ci95']
        lines.append(f'|{name}|{100*a["mean"]:+.4f}|[{100*ci[0]:+.4f}, {100*ci[1]:+.4f}]|'
                     f'{a["positive_years"]}/13、{r["without_reused"]["positive_years"]}/11|{r["q"]:.4f}|{r["passes_positive_gate"]}|')
    lines += ['', '块区间按年内连续交易日抽样、年份等权；块不跨年，不能把缺失收益当独立零收益。', '']
    for name, r in summary['primary'].items():
        for block, st in r['blocks'].items():
            lines.append(f'- {name}，{block} 日块：95% 区间 [{100*st["ci95"][0]:+.4f}, {100*st["ci95"][1]:+.4f}]pp，80% MDE={100*st["mde80"]:.4f}pp。')
    lines += ['', '## 延续分解（完整 15 日路径共同样本）', '',
              '单位为 100×对数收益，四段可加；不把算术累计收益直接相加。共同样本有缺价选择偏差。', '',
              '|模型|第 1 日超额|第 2–5 日|第 6–10 日|第 11–15 日|', '|---|---:|---:|---:|---:|']
    segments = daily.loc[daily.horizon.eq(-1)].groupby(['year', 'family', 'seed', 'segment']).mean(numeric_only=True)
    segmean = segments.groupby(['family', 'segment']).mean(numeric_only=True)
    for family in ('mlp', 'gbdt', 'joint_static', 'joint'):
        lines.append('|'+family+'|'+ '|'.join(f'{100*segmean.loc[(family, s), "log_excess"]:+.4f}' for s in ('1-1', '2-5', '6-10', '11-15'))+'|')
    lines += ['', '## T 日趋势核验与不利波动', '',
              '趋势为截至 T 的 20 日复权收盘涨幅>0，仅描述，不过滤、不改策略。以下占比先年内/seed 再年度等权；不利波动是 15 日完整路径最低收盘相对入场价，不是盘中极值。', '']
    for family in ('mlp', 'gbdt', 'joint_static', 'joint'):
        s = selected.loc[selected.family.eq(family)].groupby(['year', 'seed'])[['trend_positive', 'trend_observed']].mean().mean()
        m = segmean.loc[(family, '1-1')]
        lines.append(f'- {family}：历史趋势为正占可观察入选的 {s.trend_positive:.2%}；趋势观察覆盖 {s.trend_observed:.2%}；头部平均不利收盘波动 {100*m.top5_mae_close:.3f}%。')
    lines += ['', '## 有限资金执行代理（不是实盘契约）', '',
              '固定 5 槽位、10 日；压力费用买卖各 0.5%，滑点代理 0，不调整成本。按年独立起步，年末不强平，残留持仓按最后报价标记；不拿累计终值选型。', '',
              '|模型|平均占用|买入失败次数/年|延期卖出股票日/年|年末未平仓/年|平均日净收益（pp）|', '|---|---:|---:|---:|---:|---:|']
    records = []
    for y in years:
        stats = read_json(ROOT/str(y)/'execution.json')
        eq = pd.read_parquet(ROOT/str(y)/'execution_daily.parquet')
        for name, st in stats.items():
            records.append({'year': y, 'family': name.rsplit('_s', 1)[0], **st,
                            'mean_net': eq.loc[eq.model.eq(name), 'net_return'].mean()})
    execution = pd.DataFrame(records).groupby('family').mean(numeric_only=True)
    for family in ('mlp', 'gbdt', 'joint_static', 'joint'):
        row = execution.loc[family]
        lines.append(f'|{family}|{row.mean_occupancy:.2%}|{row.buy_failed:.1f}|{row.sell_failed_days:.1f}|{row.unliquidated:.2f}|{row.mean_net*100:+.4f}|')
    lines += ['', '## 研究结论与方向', '',
              '1. **持有尺度改变模型比较结论。** MLP−GBDT 在 R10 未过门；完整四路−静态四路的头部超额过门，但未拆开上下文信息与时序表达，不能直接外推为复杂模型应晋级。',
              '2. **旧 R1 头部不等于趋势延续已经解决。** 查看上述完整路径分段；不根据后验路径挑卖点。',
              '3. **选股与执行结论分开。** 下面给账户日净配对区间，不把点估计为正当兑现。', '']
    execution_daily = pd.concat([pd.read_parquet(ROOT/str(y)/'execution_daily.parquet') for y in years])
    execution_daily[['family', 'seed']] = execution_daily.model.str.rsplit('_s', n=1, expand=True)
    wide = execution_daily.pivot(index=['year', 'date'], columns=['family', 'seed'], values='net_return')
    from core.eval.model_diagnostics import _annual_interval
    for left, right in (('mlp', 'gbdt'), ('joint', 'joint_static')):
        a = _annual_interval((wide[left]-wide[right]).mean(axis=1, skipna=False).groupby(level='year').mean())
        lines.append(f'- 账户 {left}−{right}：{100*a["mean"]:+.4f}pp/日，年度区间 [{100*a["ci95"][0]:+.4f}, {100*a["ci95"][1]:+.4f}]pp，正向 {a["positive_years"]}/13。')
    conditioned = ROOT/'trend_conditioned.parquet'
    if conditioned.exists():
        trend = pd.read_parquet(conditioned).groupby(['family', 'state']).mean(numeric_only=True)
        lines += ['', '预登记 T 日趋势分层（仅入选群体的描述，不是条件池超额或趋势因果效应，不创建过滤）：', '']
        for family in ('mlp', 'gbdt', 'joint_static', 'joint'):
            for state in ('prior_up', 'prior_nonup'):
                row = trend.loc[(family, state)]
                lines.append(f'- {family} / {state}：R10 费前 {100*row.r_10:+.3f}%，第2–10日对数收益 {100*row.log_2_10:+.4f}pp。')
    lines += ['', '下一步保持 C 的最小目标对照，不调退出或成本。D 固定 R10，先解决非技术输入、最长310行历史与截面参照问题，见 [D 前置核查](趋势执行对齐_D输入边界审计.md)。', '', '## 边界、档案与下一步', '',
              '- 原始数据库未读写；开发报价按每折年末截断，2024 不借 2025。末端未成熟标签为缺失，其低覆盖不应解释为模型评分失败。',
              '- `data/experiments/trend_execution_alignment/stage_ab_v1/`：协议、数据/代码 SHA、13 年的逐日/seed/模型终点、入选明细、账户日表、交易与失败计数。`summary.json` 为正式主比较，`annual_means.parquet` 为逐年诊断。',
              '- 真实持有规则和滑点尚未核实，故执行代理不能支持上线。选股完整案例与成交模拟不是同一估计对象，不相互替代。',
              '- C 已另行冻结并完成 R1/R10 配对训练，结果和评估进度见 [C 结果](趋势执行对齐_C结果.md)；A/B 不能替代其共同成熟样本与新隔离对照。',
              '- D 的输入表达消融固定在 R10 任务，先核对 49 列来源及最长历史需求，不同时扫架构、期限和上下文。', '']
    REPORT.write_text('\n'.join(lines), encoding='utf-8')
    print(REPORT)


if __name__ == '__main__':
    main()
