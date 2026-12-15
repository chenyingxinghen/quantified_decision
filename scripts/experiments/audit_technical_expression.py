"""D 的无训练覆盖/吞吐 pilot；不看评价收益选参数。"""
from __future__ import annotations

import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import pyarrow as pa

from config import pipeline as cfg
from core.data.research import dev_file
from core.data.technical_expression import (ACTIVITY, CHANNELS, LOOKBACK, RETURN_UNIT, TECHNICAL,
                                            expression_panels, local_skew20)
from core.eval.fold_archive import write_json, file_sha
from core.features.family_trend import compute_family_a
from core.features.family_position import compute as compute_position
from core.features.family_liquidity import compute_new_columns
from core.features.family_age import compute as compute_age
from core.features.family_context import fast_maxdd, roll_corr


def reconstruct_features(panel, rows):
    """Rebuild all registered per-stock technical expressions from the path bank."""
    x = panel.paths(rows).astype(np.float64)
    present = x[..., -1] > 0
    pct = np.where(x[..., 13] > 0, x[..., 3] * (100 * RETURN_UNIT), np.nan)
    ret = np.where((x[..., 8] == 0) & np.isfinite(pct), pct / 100, 0.)
    nav = np.cumprod(1 + ret.clip(min=-.99), axis=1)
    data = pd.DataFrame({'code': np.broadcast_to(np.arange(len(rows))[:, None], present.shape)[present],
                         'nav': nav[present], 'close': nav[present], 'pctChg': pct[present],
                         'is_limit_up': x[..., 7][present], 'is_suspended': x[..., 8][present]})
    for j, field in enumerate(('open', 'high', 'low')):
        data[field] = np.where(x[..., 10 + j] > 0, nav * np.exp(x[..., j] * RETURN_UNIT), np.nan)[present]
    for j, (field, unit) in enumerate(ACTIVITY, 4):
        data[field] = np.where(x[..., j] >= 0, np.expm1(x[..., j]) * unit, np.nan)[present]

    out = compute_family_a(data.copy())
    positioned = compute_position(data.copy())
    liquid = compute_new_columns(data.copy())
    aged = compute_age(data.copy())
    for name in ('ts_pos_120', 'ts_pos_250', 'ts_pos_chg_60', 'ts_pos_range_250',
                 'ts_pos_turn_250', 'ts_pos_vol_250'):
        out[name] = positioned[name]
    for name in ('body20', 'ret20_over_vol20', 'up_ratio_20', 'vol_ratio_20_60',
                 'amp_expand', 'amt_ratio_5_20', 'limitup_cnt60', 'lower20', 'turn_z60', 'upper20'):
        out[name] = liquid[name]
    out['trend_age'] = aged['trend_age']
    out['age_since_local_low'] = aged['age_since_local_low']

    code = data['code']
    ret = data['pctChg'] / 100.0
    ret_est = ret.where(~(data['is_suspended'].astype(bool) | data['pctChg'].isna()))
    groups = data.groupby('code', sort=False)
    out['turn_rel20'] = data['turnover_rate'] / groups['turnover_rate'].transform(
        lambda s: s.rolling(20, min_periods=20).mean()).replace(0, np.nan)
    amt20 = groups['amount'].transform(lambda s: s.rolling(20, min_periods=20).mean())
    amt60 = groups['amount'].transform(lambda s: s.rolling(60, min_periods=40).mean())
    ratio = amt20 / amt60.replace(0, np.nan)
    out['amt_chg20'] = np.log(ratio.where(ratio > 0))
    data['_absret'] = ret_est.abs()
    out['vol_price_corr20'] = roll_corr(data, 'code', '_absret', 'amount', 20, 16)
    out['vol20'] = ret_est.groupby(code, sort=False).transform(
        lambda s: s.rolling(20, min_periods=16).std(ddof=0))
    vol5 = ret_est.groupby(code, sort=False).transform(
        lambda s: s.rolling(5, min_periods=4).std(ddof=0))
    out['vol_ratio_d'] = vol5 / out['vol20'].replace(0, np.nan)
    out['skew20'] = local_skew20(data)
    dd = np.full(len(data), np.nan)
    nav_all = data['nav'].to_numpy()
    for index in groups.indices.values():
        dd[index] = fast_maxdd(nav_all[index], 20)
    out['max_dd_20'] = dd
    return out.groupby('code', sort=False).tail(1)[list(TECHNICAL)].to_numpy(float)


def audit_reconstruction(panel, rows):
    rebuilt = reconstruct_features(panel, rows)
    expected = panel.frame.iloc[rows][list(TECHNICAL)].to_numpy(float)
    result = {}
    for i, name in enumerate(TECHNICAL):
        actual, reference = rebuilt[:, i], expected[:, i]
        valid = np.isfinite(actual) & np.isfinite(reference)
        error = np.abs(actual[valid] - reference[valid])
        close = np.isclose(actual[valid], reference[valid], rtol=2e-4, atol=2e-6)
        result[name] = {
            'finite_mask_mismatch_rows': int((np.isfinite(actual) != np.isfinite(reference)).sum()),
            'valid_rows': int(valid.sum()),
            'numeric_outside_tolerance_rows': int((~close).sum()),
            'abs_error_p99': float(np.quantile(error, .99)) if len(error) else None,
            'abs_error_max': float(error.max()) if len(error) else None,
        }
    return result


def main():
    pa.set_cpu_count(4)
    pa.set_io_thread_count(2)
    out = dev_file(cfg.ACTIVE_DATA_DIR/'experiments/trend_execution_alignment/stage_d_preflight_v5')
    output = out/'coverage.json'
    if output.exists():
        raise FileExistsError(output)
    result = {}
    start = time.perf_counter()
    for year, panel in expression_panels((2012, 2024), audit=True):
        ids = np.linspace(0, len(panel.frame)-1, 1024, dtype=np.int64)
        reconstruction = audit_reconstruction(panel, ids)
        old = panel.frame.iloc[ids].skew20_cached.to_numpy(float)
        new = panel.frame.iloc[ids].skew20.to_numpy(float)
        result[str(year)] = {'rows': len(panel.frame), 'bank_bytes': panel.bank.nbytes,
                            'seconds_since_start': time.perf_counter()-start,
                            'full_310_row_share': float((panel.history_counts == LOOKBACK).mean()),
                            'audit_sample_rows': len(ids), 'technical_columns': list(TECHNICAL),
                            'channels': list(CHANNELS), 'path_finite': bool(np.isfinite(panel.bank).all()),
                            'local_vs_cached_skew_mask_mismatch': int((np.isfinite(old) != np.isfinite(new)).sum()),
                            'all_33_feature_reconstruction': reconstruction}
        print(year, {k: x for k, x in reconstruction.items()
                     if x['finite_mask_mismatch_rows'] or x['numeric_outside_tolerance_rows']}, flush=True)
        del panel
    out.mkdir(parents=True, exist_ok=True)
    result['sources'] = {f.relative_to(cfg.ROOT).as_posix(): file_sha(f) for f in (
        Path(__file__), cfg.ROOT/'core/data/technical_expression.py')}
    write_json(output, result)


if __name__ == '__main__':
    main()
