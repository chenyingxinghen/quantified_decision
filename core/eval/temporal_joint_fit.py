"""三输出信息流探索的标签与逐日梯度累积训练。"""
from __future__ import annotations

import time
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from config import pipeline as cfg
from config.research import KEY, PATH_UNIT
from core.labels.return_path import BAR_COLUMNS, build_return_paths
from core.models.temporal_joint import HORIZON


def path_targets(keys, bars, calendar, label_cut):
    labels = build_return_paths(bars, calendar[calendar <= label_cut],
        start=str(keys.date.min()), end=str(keys.date.max()), label_end=label_cut, horizon=HORIZON)
    cols = [f'r_{h}' for h in range(1, HORIZON+1)]
    paths = keys.merge(labels[[*KEY, *cols]], on=KEY, how='left', validate='one_to_one')[cols]
    valid = paths.notna()
    grouped = paths.assign(date=keys.date.to_numpy()).groupby('date', sort=True)
    common = grouped[cols].mean().where(grouped[cols].count() >= 50)
    common = common.reindex(pd.unique(keys.date)).to_numpy(dtype=np.float64)
    audit = {'rows': len(keys), 'finite_by_horizon': valid.sum().astype(int).tolist(),
             'market_finite_by_horizon': np.isfinite(common).sum(0).astype(int).tolist(),
             'quote_cap': label_cut,
             'market_definition': 'mean of finite horizon labels in T candidate pool; min 50'}
    return paths.to_numpy(dtype=np.float64)/PATH_UNIT, common/PATH_UNIT, audit


def load_path_targets(panel, calendar, label_cut):
    keys = panel.panel.raw.keys.iloc[:len(panel.rank)].reset_index(drop=True)
    year = int(keys.date.iat[0][:4])
    # 至多跨入下一年；只读当前训练折截止日前报价，不读预测年。
    end = min(label_cut, f'{year+1}-12-31')
    bars = pd.concat([pd.read_parquet(cfg.CLEAN_DIR/f'daily_{y}.parquet', columns=list(BAR_COLUMNS),
                     filters=[('date', '>=', str(keys.date.min())), ('date', '<=', end)])
                     for y in range(year, int(end[:4])+1)], ignore_index=True)
    return path_targets(keys, bars, calendar, end)


def _term(pred, truth, denominator):
    valid = torch.isfinite(truth)
    err = (pred.float() - truth.masked_fill(~valid, 0)).masked_fill(~valid, 0)
    return err.square().sum()/denominator.clamp_min(1)


def fit_temporal(model, arm, seed, panels, banks, energies, paths, markets, device, log):
    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001,
                                  fused=device.type == 'cuda')
    targets = [(torch.as_tensor(e.astype(np.float32)/PATH_UNIT, device=device),
                torch.as_tensor(p, dtype=torch.float32, device=device), torch.as_tensor(m, dtype=torch.float32, device=device))
               for e, p, m in zip(energies, paths, markets, strict=True)]
    work = [(y, dates) for y, p in enumerate(panels) for dates in p.blocks()]
    rng = np.random.default_rng(seed)
    history = []
    for epoch in range(8):
        start = time.perf_counter()
        totals = np.zeros(3)
        for j in rng.permutation(len(work)):
            y, dates = work[j]
            p, bank = panels[y], banks[y]
            rows = p.rows(dates)
            e, path, common = targets[y]
            residual = path[rows] - common[bank.day[rows]]
            denominators = (torch.isfinite(e[rows]).sum(), torch.isfinite(residual).sum(),
                            torch.isfinite(common[dates]).sum())
            optimizer.zero_grad(set_to_none=True)
            for d in range(dates.start, dates.stop):
                ds = slice(d, d+1); rs = p.rows(ds)
                rank = torch.as_tensor(p.rank[rs], device=device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                    out = model.block_outputs(rank, *bank.inputs(ds, rs))
                terms = [_term(out['score'], e[rs], denominators[0])]
                if arm.endswith('_multi'):
                    terms += [_term(out['residual'], path[rs]-common[d:d+1], denominators[1]),
                              _term(out['market'], common[d:d+1], denominators[2])]
                loss = terms[0] + (.2*sum(terms[1:]) if len(terms) > 1 else 0)
                if not torch.isfinite(loss):
                    raise RuntimeError('nonfinite training objective')
                loss.backward()
                totals[:len(terms)] += [float(t.detach()) for t in terms]
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, foreach=True)
            optimizer.step()
        record = (totals/len(work)).tolist()
        history.append(record)
        log(f'epoch {epoch+1}/8 score/stock/market={record} {time.perf_counter()-start:.1f}s')
    return history


@torch.inference_mode()
def predict_temporal(model, panel, bank, device):
    model.to(device).eval()
    output = {k: [] for k in ('score', 'path', 'market')}
    for d in range(panel.days):
        ds = slice(d, d+1); rs = panel.rows(ds)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            out = model.block_outputs(torch.as_tensor(panel.rank[rs], device=device), *bank.inputs(ds, rs))
        for k in output:
            output[k].append(out[k].float().cpu().numpy()*PATH_UNIT)
    return {k: np.concatenate(v) for k, v in output.items()}
