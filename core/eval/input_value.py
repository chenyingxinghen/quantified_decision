"""Daily, paired measurements for the explicit-input ablations."""
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from config.research import PATH_UNIT
from scripts.eval.evaluate_temporal_joint import correlation


def selection(score, codes, r10):
    if len(score) < 5 or not np.isfinite(score).all():
        raise ValueError('invalid candidate scores')
    chosen = np.lexsort((codes, -score))[:5]
    valid = np.isfinite(r10)
    excess = (r10[chosen].mean()-r10[valid].mean())*PATH_UNIT if valid[chosen].all() else np.nan
    return '|'.join(codes[chosen]), excess


def partial_rank(p, y, end_p, end_y):
    a = np.column_stack((p, y, end_p, end_y))
    a = a[np.isfinite(a).all(axis=1)]
    if len(a) < 5:
        return np.nan
    ranks = rankdata(a, axis=0)
    ranks -= ranks.mean(axis=0)
    x, controls = ranks[:, :2], ranks[:, 2:]
    err = x-controls @ np.linalg.lstsq(controls, x, rcond=None)[0]
    if (np.linalg.norm(err, axis=0) <= 1e-10*np.linalg.norm(x, axis=0)).any():
        return np.nan
    return correlation(*err.T)


def path_rows(residual, common, truth, market):
    full = residual + common
    for h in range(10):
        p, y = residual[:, h], truth[:, h]
        ok = np.isfinite(y) & np.isfinite(market[h])
        row = dict(h=h+1, n=int(ok.sum()), market_n=int(np.isfinite(market[h])))
        row['market'] = (float(common[h])-float(market[h]))**2 if row['market_n'] else 0.
        row['market_zero'] = float(market[h])**2 if row['market_n'] else 0.
        target = y[ok].astype(float)
        r = target-market[h]
        pred = p[ok].astype(float)
        errors = dict(residual=pred-r, residual_zero=r, full=full[ok,h]-target,
                      no_common=pred-target, full_zero=target,
                      interpolation=residual[ok,9].astype(float)*((h+1)/10)-r)
        row.update({k: float(np.sum(v*v)) for k,v in errors.items()})
        row['path_ic'] = correlation(pred, r, True)
        row['shape_ic'] = partial_rank(p[ok], r, residual[ok,9], truth[ok,9]-market[9]) if h<9 else np.nan
        yield row


@torch.inference_mode()
def measure(model, fold, paths=False):
    model.eval()
    panel, bank = fold.panels[-1], fold.banks[-1]
    energy, path, market = (a.cpu().numpy() for a in fold.targets[-1])
    keys = panel.panel.raw.keys
    codes = keys.code.to_numpy(dtype=str)
    dates = keys.date.to_numpy(dtype=str)
    daily, detail = [], []
    for d in range(panel.days):
        ds = slice(d, d+1)
        rs = panel.rows(ds)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = model.block_outputs(torch.as_tensor(panel.rank[rs], device='cuda'), *bank.inputs(ds, rs))
        score = out['score'].float().cpu().numpy()
        r10 = path[rs, -1]
        selected, excess = selection(score, codes[rs], r10)
        date = dates[rs.start]
        daily.append(dict(date=date, top5=selected, excess=excess, market10=market[d,9]*PATH_UNIT,
                          energy_ic=correlation(score, energy[rs], True), r10_ic=correlation(score, r10, True)))
        if paths:
            pred = out['residual'].float().cpu().numpy()
            common = out['market'][0].float().cpu().numpy()
            if not np.isfinite(pred).all() or not np.isfinite(common).all():
                raise ValueError('nonfinite path')
            detail.extend(dict(date=date, **row) for row in path_rows(pred, common, path[rs], market[d]))
    return pd.DataFrame(daily), pd.DataFrame(detail)


def path_summary(frame):
    rows = []
    for h, group in [(0,frame), *frame.groupby('h')]:
        row = dict(h=h, n=group.n.sum(), market_n=group.market_n.sum(),
                   path_ic=group.path_ic.mean(), shape_ic=group.shape_ic.mean())
        for name in ['market','market_zero','residual','residual_zero','full','no_common','full_zero','interpolation']:
            row[name] = group[name].sum()/row['market_n' if name.startswith('market') else 'n']
        rows.append(row)
    return pd.DataFrame(rows)


def paired(left, right):
    a, b = (f.set_index('date').sort_index() for f in (left,right))
    if not a.index.is_unique or not a.index.equals(b.index) or not a.market10.equals(b.market10):
        raise ValueError('unpaired days')
    delta = a[['energy_ic','r10_ic','excess']]-b[['energy_ic','r10_ic','excess']]
    delta['down_ic'] = delta.r10_ic.where(a.market10 < 0)
    return {**delta.mean().to_dict(), **delta.count().add_suffix('_days').to_dict(), 'days':len(delta)}
