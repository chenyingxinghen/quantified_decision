"""同日、同一批已成熟候选上，审计三种排序目标。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
from scripts.eval.audit_atr_exit import OUT, file_sha, read_json, write_json


def conflicts(group, block=256):
    # 严格反序，任一边相等都不计。分块避免大截面构造完整 n*n 矩阵。
    v = group[['energy', 'r_10', 'gross']].to_numpy(float)
    if not np.isfinite(v).all():
        raise ValueError('expected common mature labels')
    valid = np.zeros(2, dtype=np.int64)
    reverse = np.zeros_like(valid)
    for start in range(0, len(v), block):
        end = min(start+block, len(v))
        i, j = np.tril_indices(end-start, k=start-1, m=end)
        diff = v[i+start]-v[j]
        products = diff[:, :2]*diff[:, 2:]
        valid += np.count_nonzero(products, axis=0)
        reverse += (products < 0).sum(axis=0)
    return {f'{name}_{key}': value for name, n, rev in zip(['energy','r10'], valid, reverse)
            for key, value in [('pairs', n), ('reversed', rev), ('rate', rev/n if n else np.nan)]}


def main():
    dest = OUT.parent / 'atr_exit_pair_audit_v1'
    dest.mkdir(exist_ok=False)
    manifest = read_json(OUT/'complete.json')
    daily = []
    for year in (2014, 2018):
        path = OUT/f'labels_{year}.parquet'
        if not manifest['complete'] or file_sha(path) != manifest['outputs'][path.name]:
            raise ValueError(path)
        data = pd.read_parquet(path).dropna(subset=['energy','r_10','gross'])
        for date, g in data.groupby('date'):
            if len(g) >= 50:
                daily.append(dict(year=year, date=date, count=len(g), **conflicts(g)))
    table = pd.DataFrame(daily)
    table.to_csv(dest/'days.csv', index=False)
    print(table.groupby('year').agg({'date':'size', 'count':'sum', 'energy_rate':'mean', 'r10_rate':'mean'}))
    write_json(dest/'complete.json', dict(complete=True, source=file_sha(OUT/'complete.json'),
               script=file_sha(Path(__file__)), daily=file_sha(dest/'days.csv')))


if __name__ == '__main__':
    main()
