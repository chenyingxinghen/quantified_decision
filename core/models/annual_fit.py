from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
import torch
from torch import nn

from config.research import DIAGNOSTIC_BATCH_DAYS as BATCH_DAYS, DIAGNOSTIC_EPOCHS, HISTORY, PATH_UNIT
from core.data.annual_panel import AnnualPanel
from core.data.research import normalize_bank
from core.models.multibranch import JointRank

NEURAL_RECIPE = {'epochs': DIAGNOSTIC_EPOCHS, 'block_days': BATCH_DAYS, 'loss': 'mse',
                 'target_scale': PATH_UNIT, 'lr': 0.001, 'weight_decay': 0.0001, 'grad_clip': 5.0,
                 'precision': 'FP32 (TF32 matmul); CUDA BF16 autocast for joint convolution and dense layers'}


class FlatMLP(nn.Sequential):
    def __init__(self, n_features: int):
        super().__init__(nn.Linear(n_features, 128), nn.GELU(), nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1),
                         nn.Flatten(start_dim=0))


@dataclass
class TrainingPanel:
    panel: AnnualPanel
    rank: np.ndarray
    days: int

    def blocks(self):
        return [slice(i, min(i + BATCH_DAYS, self.days)) for i in range(0, self.days, BATCH_DAYS)]

    def rows(self, dates: slice) -> slice:
        parts = self.panel.raw.parts
        return slice(parts[dates.start].start, parts[dates.stop - 1].stop)


class HistoryBank:
    def __init__(self, data: TrainingPanel, norms, device):
        raw = data.panel.raw
        end = HISTORY - 1 + data.days
        nrows = data.panel.rows_through(data.days)
        self.stage = torch.as_tensor(normalize_bank(raw.stage[:, :end], norms['stage']), device=device)
        self.industry = torch.as_tensor(normalize_bank(raw.industry[:, :end], norms['industry']), device=device)
        self.market = torch.as_tensor(norms['market'].transform(raw.market[:end]), device=device)
        self.stock = torch.as_tensor(raw.stock_ids[:nrows], device=device)
        self.member = torch.as_tensor(np.where(raw.industry_ids[:nrows] < 0, len(raw.industry),
                                              raw.industry_ids[:nrows]), device=device)
        day = np.repeat(np.arange(data.days), [s.stop - s.start for s in raw.parts[:data.days]])
        self.day = torch.as_tensor(day, device=device)

    def inputs(self, dates: slice, rows: slice):
        history = slice(dates.start, dates.stop + HISTORY - 1)
        return (self.stage[:, history], self.industry[:, history], self.market[history],
                self.stock[rows], self.member[rows], self.day[rows] - dates.start)


def make_neural(arm: str, seed: int, width: int) -> nn.Module:
    torch.manual_seed(seed)
    return FlatMLP(width) if arm == 'mlp' else JointRank()


def _forward(model, arm, data, dates, bank, device):
    rows = data.rows(dates)
    x = torch.as_tensor(data.rank[rows], device=device)
    if arm == 'mlp':
        return model(x)
    if arm == 'joint_static':
        return model.snapshot_score(x)
    return model.block_score(x, *bank.inputs(dates, rows))


def fit_neural(model, arm, seed, train, banks, device, log):
    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=NEURAL_RECIPE['lr'],
                                  weight_decay=NEURAL_RECIPE['weight_decay'], fused=device.type == 'cuda')
    work = [(y, dates) for y, p in enumerate(train) for dates in p.blocks()]
    targets = []
    for p in train:
        raw = p.panel.r1[:len(p.rank)]
        mask = np.isfinite(raw)
        targets.append((torch.as_tensor(np.where(mask, raw / PATH_UNIT, 0).astype(np.float32), device=device),
                        torch.as_tensor(mask, device=device)))
    rng = np.random.default_rng(seed)
    epochs = []
    for epoch in range(DIAGNOSTIC_EPOCHS):
        start = time.perf_counter()
        total = torch.zeros(2, device=device)
        for i in rng.permutation(len(work)):
            y, dates = work[i]
            rows = train[y].rows(dates)
            truth, valid = targets[y]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda' and arm == 'joint'):
                score = _forward(model, arm, train[y], dates, banks[y], device)
            err = (score.float() - truth[rows]).masked_fill(~valid[rows], 0)
            sse, n = err.square().sum(), valid[rows].sum()
            (sse / n.clamp_min(1)).backward()
            nn.utils.clip_grad_norm_(model.parameters(), NEURAL_RECIPE['grad_clip'], foreach=True)
            optimizer.step()
            total += torch.stack((sse.detach(), n.detach()))
        mse = float((total[0] / total[1]).item())
        if not np.isfinite(mse):
            raise RuntimeError(f'{arm}/seed {seed} loss 非有限')
        epochs.append(mse)
        log(f'epoch {epoch + 1}/{DIAGNOSTIC_EPOCHS} fit MSE={mse:.6g}, {time.perf_counter()-start:.1f}s')
    return epochs


@torch.inference_mode()
def predict_neural(model, arm, data, bank, device):
    model.to(device).eval()
    scores = [_forward(model, arm, data, dates, bank, device).float().cpu().numpy() for dates in data.blocks()]
    return np.concatenate(scores) * PATH_UNIT
