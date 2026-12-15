"""同 energy_raw 监督下重训四路 joint（对照单路），逐年 WF。

结构与 annual_r1_joint_v2 的 joint 完全相同（JointRank + 60 日 HistoryBank），
唯一差别：监督标签从 R1(T+1开→T+2开) 换成 energy_raw(事件残差/持有天数×路径效率)，
与现役 rank_gbdt_causal 监督同源。不改 annual_fit.py / diagnose_models.py，
避免触碰已封存的年度诊断档案。
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch

from config import pipeline as cfg
from config.research import HISTORY, KEY
from core.data.research import dev_file
from core.models.annual_fit import TrainingPanel, HistoryBank, _forward, predict_neural, fit_neural
from core.models.norm import NormStats

LABELS = cfg.LABELS_CAUSAL_DIR
EV = ['date', 'code', 'event_observed', 'is_censored', 'hold_days', 'event_return_resid', 'path_eff']


def panel_energy(panel: TrainingPanel) -> np.ndarray:
    """把因果 energy_raw 按 (date,code) 对齐到 panel 的候选行（逐候选一个值，无事件 NaN）。"""
    keys = panel.panel.raw.keys
    y = int(keys['date'].iat[0][:4])
    lab = pd.read_parquet(dev_file(LABELS/f'labels_causal_{y}.parquet'), columns=EV)
    ok = ((lab.event_observed == 1) & (lab.is_censored == 0)
          & (lab.hold_days.fillna(0) > 0)
          & np.isfinite(lab.event_return_resid) & np.isfinite(lab.path_eff))
    e = np.where(ok, (lab.event_return_resid/lab.hold_days)*lab.path_eff, np.nan)
    merged = keys.merge(lab.assign(energy=e)[[*KEY, 'energy']], on=KEY, how='left', validate='one_to_one')
    if len(merged) != len(keys):
        raise ValueError(f'{y}: energy label merge changed candidate rows')
    return merged['energy'].to_numpy(float)


def fit_neural_energy(model, arm, seed, panels: list[TrainingPanel], energies: list[np.ndarray],
                      banks, device, log, forward_fn=None, objective=None):
    """fit_neural 的 energy 标签版；其余（结构/优化器/块/剪裁）完全一致。
    forward_fn 可选，用于输入消融（默认用现役 _forward）。
    """
    if forward_fn is None:
        from core.models.annual_fit import _forward as forward_fn
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4, fused=device.type == 'cuda')
    work = [(y, dates) for y, p in enumerate(panels) for dates in p.blocks()]
    targets = []
    for p, e in zip(panels, energies, strict=True):
        raw = e[:len(p.rank)]
        mask = np.isfinite(raw)
        targets.append((torch.as_tensor(np.where(mask, raw/0.05, 0).astype(np.float32), device=device),
                        torch.as_tensor(mask, device=device)))
    rng = np.random.default_rng(seed)
    epochs = []
    for ep in range(8):
        t0 = time.perf_counter()
        total = torch.zeros(2, device=device)
        for i in rng.permutation(len(work)):
            y, dates = work[i]
            rows = panels[y].rows(dates)
            truth, valid = targets[y]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda' and arm == 'joint'):
                score = forward_fn(model, arm, panels[y], dates, banks[y], device)
            err = (score.float()-truth[rows]).masked_fill(~valid[rows], 0)
            sse, n = err.square().sum(), valid[rows].sum()
            loss = (sse/n.clamp_min(1) if objective is None else
                    objective(score, truth[rows], valid[rows], panels[y], dates))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, foreach=True)
            opt.step()
            total += torch.stack((sse.detach(), n.detach()))
        mse = float((total[0]/total[1]).item())
        if not np.isfinite(mse):
            raise RuntimeError(f'{arm}/{seed} nonfinite energy loss')
        epochs.append(mse)
        log(f'{arm}/s{seed} epoch {ep+1}/8 mse={mse:.6g} {time.perf_counter()-t0:.1f}s')
    return epochs
