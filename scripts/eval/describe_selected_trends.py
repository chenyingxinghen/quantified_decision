"""复核入选的既有趋势与未来延续；描述，不创建过滤规则。"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from config import pipeline as cfg
from core.data.calendar import trading_calendar
from core.labels.return_path import BAR_COLUMNS, build_return_paths
from core.eval.fold_archive import file_sha, write_json

ROOT = cfg.ACTIVE_DATA_DIR/'experiments/trend_execution_alignment/stage_ab_v1'


def main():
    cal = pd.Index(trading_calendar())
    rows = []
    for year in range(2012, 2025):
        selected = pd.read_parquet(ROOT/str(year)/'selected.parquet')
        bars = pd.read_parquet(cfg.CLEAN_DIR/f'daily_{year}.parquet', columns=list(BAR_COLUMNS))
        axis = cal[cal <= f'{year}-12-31']
        labels = build_return_paths(bars, axis, start=selected.date.min(), end=selected.date.max(),
                                   label_end=axis[-1], horizon=15)
        joined = selected.merge(labels, on=['date', 'code'], how='left', validate='many_to_one')
        joined['state'] = np.where(joined.trend20.isna(), 'unknown', np.where(joined.trend20.gt(0), 'prior_up', 'prior_nonup'))
        joined[['family', 'seed']] = joined.model.str.rsplit('_s', n=1, expand=True)
        joined['log_2_10'] = np.log1p(joined.r_10)-np.log1p(joined.r_1)
        joined['positive_r10'] = joined.r_10.gt(0).where(joined.r_10.notna())
        # Each date's selected cohort is summarized before averaging over dates.
        d = joined.groupby(['year', 'family', 'seed', 'date', 'state'])[['r_1', 'r_5', 'r_10', 'r_15', 'log_2_10', 'positive_r10']].mean()
        annual = d.groupby(['year', 'family', 'seed', 'state']).mean().reset_index()
        annual['selected_n'] = joined.groupby(['year', 'family', 'seed', 'state']).size().reindex(pd.MultiIndex.from_frame(annual[['year', 'family', 'seed', 'state']])).to_numpy()
        rows.append(annual)
    result = pd.concat(rows, ignore_index=True)
    path = ROOT/'trend_conditioned.parquet'
    if path.exists():
        raise FileExistsError(path)
    result.to_parquet(path, index=False)
    write_json(ROOT/'trend_conditioned.json', {'analysis': 'predefined T-close trend20 diagnostic, no trading filter',
               'script_sha256': file_sha(Path(__file__)), 'output_sha256': file_sha(path),
               'limitations': 'selected cohorts, not incremental causal effect of trend; no pool-relative conditional baseline'})
    print(result.groupby(['family', 'state']).mean(numeric_only=True).to_string())


if __name__ == '__main__':
    main()
