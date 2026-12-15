"""energy_raw 同监督下的 MLP 逐年 walk-forward rank。

与现役 GBDT(lambdarank 5档) 对照：监督同源 energy_raw（因果事件残差/持有天数×路径效率），
损失按模型族惯例——树用 listwise 5 档 rel，NN 用逐行 MSE 回归连续能量值。
其余（特征、NormStats、年份边界、打分候选、seed）全部一致，只换模型族。

NN 目标用训练日内的截面标准分（z），消除 energy_raw 的量纲并稳定 MSE；
排序只依赖单调变换，z 化不改变同日名次。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

from config import pipeline as cfg
from core.data.panels import RANK_EXTRA_COLS, _read_features, _read_factor_panel
from core.models.norm import NormStats

FEAT = None
EPOCHS = 8
LR = 1e-3
WD = 1e-4
CLIP = 5.0
BATCH_DAYS = 8


class FlatMLP(nn.Sequential):
    def __init__(self, n: int):
        super().__init__(nn.Linear(n, 128), nn.GELU(), nn.Linear(128, 64), nn.GELU(),
                         nn.Linear(64, 1), nn.Flatten(start_dim=0))


def _z_by_day(y: np.ndarray, dates: np.ndarray) -> np.ndarray:
    s = pd.Series(y)
    g = s.groupby(dates)
    mu, sd = g.transform('mean').to_numpy(), g.transform('std').to_numpy()
    return np.clip((y-mu)/(sd+1e-6), -10, 10)


def score_year(year: int, panel: pd.DataFrame, feat: list[str], seed: int,
               cal: pd.Index, rounds_placeholder: int = 0) -> pd.DataFrame:
    """按标签终点 cutoff 训练 MLP，给当年全部可交易候选打分。"""
    base = [c for c in feat if c not in set(RANK_EXTRA_COLS)]
    clean = pd.read_parquet(cfg.CLEAN_DIR/f'daily_{year}.parquet', columns=['date', 'code', 'is_tradable'])
    clean = clean[clean.is_tradable.eq(1)][['date', 'code']].copy()
    clean['date'] = clean['date'].astype(str)
    fy = _read_features(year, base).merge(_read_factor_panel(year, RANK_EXTRA_COLS),
                                          on=['date', 'code'], how='left')
    keys = clean.merge(fy, on=['date', 'code'], how='left', validate='one_to_one')

    first = int(cal.searchsorted(f'{year}-01-01'))
    d = panel['date'].to_numpy()
    day_idx = cal.get_indexer(d)
    end_idx = day_idx + panel['label_rows'].to_numpy(int)
    tr = end_idx < first
    if not tr.any():
        raise ValueError(f'{year}: no mature training rows')
    train_last = cal[day_idx[tr].max()]

    xtr_raw = panel.loc[tr, feat].to_numpy(float)
    norm = NormStats.fit(xtr_raw)
    xtr = norm.transform(xtr_raw)
    xte = norm.transform(keys[feat].to_numpy(float))
    ytr = _z_by_day(panel.loc[tr, 'label_value'].to_numpy(float), d[tr])
    dtr = d[tr]

    # 训练块：按 8 个连续市场日分组，与树版 block_days 一致。
    # 一次 argsort 分块，避免逐日布尔全扫描。
    order = np.argsort(dtr, kind='stable')
    sizes = np.unique(dtr, return_counts=True)[1]
    edges = np.r_[0, sizes.cumsum()]
    blocks = [order[edges[i]:edges[i+1]] for i in range(len(sizes))]
    batches = [np.concatenate(blocks[i:i+BATCH_DAYS]) for i in range(0, len(blocks), BATCH_DAYS)]

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(seed)
    model = FlatMLP(len(feat)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD, fused=device.type == 'cuda')
    tx = torch.as_tensor(xtr, device=device, dtype=torch.float32)
    ty = torch.as_tensor(ytr.astype(np.float32), device=device)
    rng = np.random.default_rng(seed)
    model.train()
    for _ in range(EPOCHS):
        for idx in rng.permutation(len(batches)):
            sl = batches[idx]
            opt.zero_grad(set_to_none=True)
            err = model(tx[sl])-ty[sl]
            loss = err.square().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CLIP, foreach=True)
            opt.step()
    model.eval()
    with torch.inference_mode():
        pred = np.concatenate([model(torch.as_tensor(xte[i:i+65536], device=device)).cpu().numpy()
                               for i in range(0, len(xte), 65536)])
    if not np.isfinite(pred).all():
        raise ValueError(f'{year}: non-finite MLP scores')
    return pd.DataFrame({'date': keys['date'].to_numpy(), 'code': keys['code'].to_numpy(),
                         'rank': pred, 'seed': seed, 'year': year,
                         'train_last': train_last, 'train_rows': int(tr.sum()),
                         'max_train_end': cal[end_idx[tr].max()]})
