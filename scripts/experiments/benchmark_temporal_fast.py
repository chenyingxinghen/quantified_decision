"""独立只读测速；不改变在跑源码、不训练或选择模型。"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import json
import time
import numpy as np
import pandas as pd
import torch
from config import pipeline as cfg
from core.data.calendar import trading_calendar
from core.data.annual_panel import load_annual_panel
from core.data.research import feature_columns
from core.models.annual_fit import TrainingPanel, HistoryBank
from core.models.joint_loss import load_mature_energy
from core.models.temporal_joint import make_temporal_model
from core.eval.temporal_joint_fit import load_path_targets
from core.eval.temporal_fast import measure_buffered
from core.eval.fold_archive import file_sha, write_json
from scripts.experiments.train_market_frequency import measure


def main():
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    source = cfg.ACTIVE_DATA_DIR/'experiments/dual_alpha/market_frequency_v1/2014/market_every1_s7_e00.pt'
    before = file_sha(source)
    checkpoint = torch.load(source, map_location='cpu', weights_only=False)
    from core.models.norm import NormStats
    norms = {k: NormStats.from_dict(v) for k, v in checkpoint['norms'].items()}
    start = time.perf_counter()
    cal = pd.Index(trading_calendar()); cal = cal[cal <= '2023-12-31']
    raw = load_annual_panel(cal, 2014, feature_columns())
    panel = TrainingPanel(raw, norms['rank'].transform(raw.raw.rank), len(raw.raw.parts))
    bank = HistoryBank(panel, norms, device)
    e, _ = load_mature_energy(panel, raw.quote_end)
    path, market, _ = load_path_targets(panel, cal, raw.quote_end)
    targets = tuple(torch.as_tensor(x, dtype=torch.float32, device=device) for x in (e/.05, path, market))
    model = make_temporal_model('temporal_multi', 7).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    load_seconds = time.perf_counter()-start
    args = (model, panel, bank, targets, device)
    for fn in (measure, measure_buffered):
        fn(*args, range(8))
    results = []; metrics = {}
    # 顺序交错减小运行中其他GPU任务造成的时间偏差。
    for repeat in range(3):
        order = [('reference', measure), ('buffered', measure_buffered)]
        if repeat % 2:
            order.reverse()
        for name, fn in order:
            if device.type == 'cuda': torch.cuda.synchronize()
            start = time.perf_counter()
            result = fn(*args, range(panel.days))
            if device.type == 'cuda': torch.cuda.synchronize()
            elapsed = time.perf_counter()-start
            metrics[name] = result
            results.append({'repeat': repeat, 'method': name, 'seconds': elapsed, 'days': panel.days})
            print(results[-1], flush=True)
    for key in metrics['reference']:
        if not np.isclose(metrics['reference'][key], metrics['buffered'][key], rtol=0, atol=1e-6):
            raise ValueError(f'metric mismatch: {key}')
    if file_sha(source) != before:
        raise ValueError('source checkpoint changed')
    out = cfg.ACTIVE_DATA_DIR/'experiments/dual_alpha/temporal_perf_v1'
    out.mkdir(parents=True, exist_ok=True)
    write_json(out/'validation_benchmark.json', {
        'scope': 'full 2014 validation; no training epoch throughput claim; concurrent training may contend',
        'checkpoint': str(source), 'sha': before, 'load_seconds': load_seconds,
        'timings': results, 'metrics': metrics,
        'sources': {p: file_sha(cfg.ROOT/p) for p in ['core/eval/temporal_fast.py',
                    'scripts/experiments/benchmark_temporal_fast.py']},
    })
    print('METRICS', metrics, flush=True)


if __name__ == '__main__':
    main()
