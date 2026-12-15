"""CPU-only audit of mature same-day references in the extreme volatility tail."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from config import pipeline as cfg
from core.data.calendar import trading_calendar
from core.labels import r10
from core.labels.atr_exit import KEY, adjusted_prices
from core.eval.fold_archive import read_json, file_sha

ROOT = cfg.DATA_DIR / 'experiments/dual_alpha/input_value_v1'
OUT = ROOT / 'r10_tail_reference_v1'
YEARS = (2012, 2014, 2016, 2018, 2020, 2022)


def panel(year):
    return ROOT / 'r10_settled_v1' / ('A_K20H5' if year < 2020 else 'A_C_D_K20_K20H5') / str(year)


def volatility():
    bound = read_json(panel(2022)/'binding.json')['hashes']
    frames = []
    for y in range(2009, 2023):
        path = cfg.CLEAN_DIR / f'daily_{y}.parquet'
        if file_sha(path) != bound[str(path)]:
            raise ValueError(path)
        frames.append(pd.read_parquet(path, columns=KEY+['open','close','high','low','preclose','is_tradable']))
    bars = pd.concat(frames, ignore_index=True).sort_values(['code','date'],ignore_index=True)
    _, close, atr = adjusted_prices(bars)
    bars['vol'] = np.divide(atr, close, out=np.full_like(atr, np.nan), where=close > 0)
    return bars.loc[bars.is_tradable.eq(1), KEY+['vol']].reset_index(drop=True)


def count_refs(lab):
    extreme = lab.groupby('date').vol.rank(pct=True).gt(.99)
    rank = lab.groupby('date').r_10.rank(ascending=False, method='first')
    low = lab.r_10.lt(lab.groupby('date').r_10.transform('median'))
    gain = lab.r_10.ge(.10)
    loss = lab.r_10.le(-.10)
    flags = pd.DataFrame(dict(active=rank.notna(), tail=extreme & rank.notna(),
                              refs=extreme & rank.le(50), gains=extreme & gain,
                              above=extreme & ~low & rank.notna(), mistakes=extreme & low,
                              losses=extreme & loss, delist=extreme & lab.r10_reason.eq('delisted')))
    result = flags.groupby(lab.date).sum()
    # Require the same-day high-return reference to lie above the error threshold.
    result['tail_gain_n'] = (extreme & gain & ~low).groupby(lab.date).sum()
    result['tail_pairs'] = result.tail_gain_n * result.mistakes
    result['opposite_pairs'] = result.gains * result.losses
    return result.reset_index()


def main():
    OUT.mkdir(exist_ok=True)
    calendar = pd.Index(trading_calendar())
    bars = volatility()
    parts = []
    for y in range(2010, 2022):
        dates = calendar[calendar.str.startswith(str(y))]
        keys = pd.read_parquet(cfg.FEATURES_DIR/f'features_{y}.parquet',columns=KEY,
                               filters=[('date','<=',dates[-3])])
        part = keys.merge(bars.loc[bars.date.between(dates[0],dates[-3])],on=KEY,validate='1:1')
        parts.append(part.sort_values(KEY,ignore_index=True))
    del bars
    for year in YEARS:
        first = calendar.searchsorted(f'{year}-01-01')
        cutoff = calendar[first-1]
        audit = panel(year)/'label_audit.json'
        archived = read_json(audit) if audit.exists() else None
        records = []
        for i, part in enumerate(parts[:year-2010]):
            keys = part.loc[part.date.le(calendar[first-8])].reset_index(drop=True)
            lab = r10.load_r10(keys[KEY],calendar,cutoff)
            if archived and lab.r10_reason.value_counts().to_dict() != archived[i]['path']['r10_reasons']:
                raise ValueError((year,i,'mismatched training outcomes'))
            lab['vol'] = keys.vol
            records.append(count_refs(lab))
        frame = pd.concat(records,ignore_index=True)
        frame.to_csv(OUT/f'{year}.csv',index=False)
        valid = frame.loc[frame.active.ge(50)]
        print(year,'active',len(valid),'mean refs',round(valid.refs.mean(),2),
              'days with refs/gains/both tails/above median',valid.refs.gt(0).sum(),valid.gains.gt(0).sum(),
              (valid.gains.gt(0)&valid.losses.gt(0)).sum(),valid.above.gt(0).sum(),
              'days with delist',valid.delist.gt(0).sum(),'misses with gain ref',
              valid.loc[valid.gains.gt(0),'mistakes'].sum(),valid.mistakes.sum(),
              'tail pairs',int(valid.tail_pairs.sum()),'tail gain/mistakes',
              int(valid.tail_gain_n.sum()),int(valid.mistakes.sum()),
              'opposite pairs',int(valid.opposite_pairs.sum()),
              'tail delist',int(valid.delist.sum()),flush=True)


if __name__ == '__main__':
    main()
