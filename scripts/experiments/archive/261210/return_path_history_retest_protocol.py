"""§32：只接受登记的早期 Train 折；共享 §31 的成本尺、日期调度和归档校验。"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import pandas as pd

from config import pipeline as cfg
from scripts.experiments import return_path_ema_report as ruler
from scripts.experiments.return_path_controls_data import SEGMENT_DAYS, SegmentRange
from scripts.experiments.return_path_coverage_data import BLOCKS, LAG, MATURE, ROUNDS, SLOTS, schedule
from scripts.experiments.return_path_coverage_report import DEST as PRIOR, NAMES
from scripts.experiments.return_path_joint_data import dev_file
from scripts.experiments.return_path_joint_protocol import HISTORY, ROOT, sha256

DEST = PRIOR.parent / 'coverage32'
PROTOCOL = 's32_earlier_fixed_coverage_retest'
YEARS, POOLS = (2017, 2018), ('short', 'wide')
# Wide start, short start, fit cap, select cap, test cap, from the calendar-only preflight.
BOUNDS = {2017: ('2015-06-09', '2017-01-19', '2017-08-16', '2017-10-24', '2017-12-29'),
          2018: ('2016-06-06', '2018-01-17', '2018-08-14', '2018-10-23', '2018-12-28')}


def layout(axis, year):
    if year not in YEARS or not axis.is_unique or not axis.is_monotonic_increasing or axis.hasnans:
        raise ValueError('非登记年份或日历非严格递增')
    stop = int(axis.searchsorted(f'{year}-12-31', side='right'))
    pos = stop - sum(n for _, n in SEGMENT_DAYS)
    first = pos - (BLOCKS - 1) * MATURE
    if first < HISTORY - 1 or axis[stop-1][:4] != str(year):
        raise ValueError('缺少扩窗历史或折末交易日')
    splits, blocks = {}, []
    for name, n in SEGMENT_DAYS:
        splits[name] = SegmentRange(str(axis[pos-HISTORY+1]), str(axis[pos]), str(axis[pos+n-1]), n)
        pos += n
    for b in range(BLOCKS-1):
        i = first + b*MATURE
        blocks.append((SegmentRange(str(axis[i-HISTORY+1]), str(axis[i]), str(axis[i+MATURE-1]), MATURE),
                       str(axis[i+MATURE+LAG-1])))
    blocks.append((splits['fit'], splits['fit'].end))
    return splits, blocks


def calendar(year):
    if year not in YEARS or cfg.DATA_DIR != cfg.ACTIVE_DATA_DIR:
        raise ValueError('只读登记的早期 Train 折与现役开发数据')
    path = dev_file(cfg.CLEAN_DIR / 'market_daily.parquet')
    axis = pd.Index(pd.read_parquet(path, columns=['date'], filters=[('date', '>=', '2015-01-01'),
                    ('date', '<=', f'{year}-12-31')])['date'].sort_values())
    s, blocks = layout(axis, year)
    if (blocks[0][0].start, s['fit'].start, s['fit'].end, s['select'].end, s['test'].end) != BOUNDS[year]:
        raise ValueError('市场日历与登记边界不一致')
    return axis, s, blocks


def predecessor():
    """只绑定之前冻结的协议和代码，不把原两折收益并入复验。"""
    path = ruler._file(PRIOR, 'summary.json')
    if json.loads(path.read_bytes())['gate']['retest_only'] is not True:
        raise ValueError('§31 未通过原复验门')
    for year in (2021, 2022):
        src = ruler._file(PRIOR.parent / 'controls29' / f'wf{year}', 'manifest.json')
        cov = json.loads(ruler._file(PRIOR / f'wf{year}', 'manifest.json').read_bytes())
        if sha256(src) != cov['source_manifest_sha256']:
            raise ValueError('§31 的短窗来源与原始清单不一致')
        for manifest in (cov, json.loads(src.read_bytes())):
            for name, digest in manifest['source_sha256'].items():
                if Path(name).name != name or sha256(ROOT / 'scripts' / 'experiments' / name) != digest:
                    raise ValueError(f'冻结入口代码漂移：{name}')
    return sha256(path)


def source_hashes():
    names = ('return_path_history_retest.py', 'return_path_history_retest_protocol.py',
             'return_path_history_retest_report.py')
    return {name: sha256(Path(__file__).with_name(name)) for name in names}


def norm_digest(norms):
    payload = json.dumps({k: n.to_dict() for k, n in norms.items()}, sort_keys=True,
                         separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def plan(seed, pool):
    if pool not in POOLS or seed not in (7, 27):
        raise ValueError('未知训练池或种子')
    return [[(b if pool == 'wide' else BLOCKS-1, j) for b, j in ep] for ep in schedule(seed)]


def date_log(axis, blocks, seed, pool):
    dates = [axis[axis.slice_indexer(s.start, s.end)].tolist() for s, _ in blocks]
    return [[dates[b][j] for b, j in ep] for ep in plan(seed, pool)]


def locked_inputs(root=DEST):
    """读取任一后续检验窗之前，先验证两折共 16 份权重和内部窗分数均已归档。"""
    locked = {}
    previous = None
    hashes = source_hashes()
    for year in YEARS:
        d = ruler._canonical(root / f'wf{year}')
        path = ruler._file(d, 'fit.json')
        m = json.loads(path.read_bytes())
        if m['source_sha256'] != hashes or (previous is not None and previous != m['predecessor_sha256']):
            raise ValueError('两折的来源或执行代码不一致')
        previous = m['predecessor_sha256']
        axis, splits, blocks = calendar(year)
        if (m.get('protocol') != PROTOCOL or m.get('year') != year or m.get('fixed_updates') != ROUNDS*SLOTS
                or m['ranges'] != {k: asdict(v) for k,v in splits.items()} or set(m['cells']) != set(POOLS)):
            raise ValueError('复验配置或跨段日期异常')
        for pool in POOLS:
            if set(m['cells'][pool]) != set(NAMES):
                raise ValueError('长短窗、结构或种子矩阵不完整')
            for name, item in m['cells'][pool].items():
                seed = int(name[4:]); arch = 'joint' if name.startswith('base') else 'rank'
                pt = item['point']
                if (item['config'] != dict(name=name, arch=arch, init=seed, order=seed, pairs=seed, loss='binned_gain')
                        or pt['epoch'] != ROUNDS or pt['updates'] != ROUNDS*SLOTS
                        or item['schedule'] != date_log(axis, blocks, seed, pool)
                        or item['initial_state_sha256'] != m['cells']['short'][name]['initial_state_sha256']):
                    raise ValueError(f'{year}/{name}/{pool}: 初值、训练日期或更新数不匹配')
                for field, h in [('checkpoint', 'checkpoint_sha256'), ('select_scores', 'select_sha256')]:
                    ruler._expect_sha(sha256(ruler._file(d, pt[field])), pt[h], pt[field])
        locked[year] = m, sha256(path)
    return locked
