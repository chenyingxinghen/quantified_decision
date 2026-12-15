from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core.eval.fold_archive import ARCHIVE, archive_path
from core.eval.model_diagnostics import summarize_stage12
from core.eval.model_evaluation import json_result


def main(argv=None):
    ap = argparse.ArgumentParser(description='从封存权重与分数核验阶段 1/2，只评估、不训练')
    ap.add_argument('--partial', action='store_true', help='只描述已封存折，不给阶段 2 判定')
    args = ap.parse_args(argv)
    report, daily, overlap = summarize_stage12(ARCHIVE, partial=args.partial)
    if report['decision']['verdict'] == 'INCOMPLETE':
        print(json_result({'years': report['years'], 'days': report['days'], 'models': report['models'], 'decision': report['decision']}))
        return
    out = archive_path(ARCHIVE / 'summary.json')
    if out.exists():
        raise FileExistsError(f'拒绝覆盖已有汇总：{out}')
    daily.to_parquet(archive_path(ARCHIVE / 'daily.parquet'), index=False)
    overlap.to_parquet(archive_path(ARCHIVE / 'seed_overlap.parquet'), index=False)
    with out.open('x', encoding='utf-8') as stream:
        stream.write(json_result(report) + '\n')
    print(out)
    print(json_result(report['decision']))


if __name__ == '__main__':
    main()
