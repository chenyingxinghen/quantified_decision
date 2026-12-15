import numpy as np
import pandas as pd
import pytest
import torch

from core.labels import r10
from scripts.experiments.train_r10_settled import replace_endpoint


DAYS = pd.bdate_range('2019-12-13', periods=18).strftime('%Y-%m-%d')


def quotes(code='a', halt=(), out='', days=DAYS):
    rows = pd.DataFrame(dict(date=days, code=code, open=10., close=10., nav=20.,
                             is_suspended=0, is_tradable=0, outDate=out))
    rows.loc[0, 'is_tradable'] = 1
    rows.loc[list(halt), 'is_suspended'] = 1
    return rows


def settle(*frames, cap=-1):
    bars = pd.concat(frames).sample(frac=1,random_state=42)
    return r10.build_r10(bars,DAYS,start=DAYS[0],end=DAYS[0],label_end=DAYS[cap]).set_index('code')


def test_adjusted_open_first_resume_cross_year_no_lookahead():
    bars = quotes(halt=[11,12,13])
    bars.loc[14, ['open','close','nav']] = [6, 5, 25]
    assert settle(bars,cap=13).loc['a','r10_reason'] == 'pending_resume'
    assert np.isnan(settle(bars,cap=13).loc['a','r_10'])
    row = settle(bars).loc['a']
    assert row.r10_date == DAYS[14] and row.r10_reason == 'resumed'
    assert row.r_10 == pytest.approx(.5)
    assert row.r10_date[:4] != DAYS[0][:4]


def test_delisting_during_holding_during_halt_and_after_exit():
    early = quotes('early',out=DAYS[6]).iloc[:6]
    waiting = quotes('waiting', halt=[11,12],out=DAYS[13]).iloc[:13]
    same = quotes('same',out=DAYS[11])
    later = quotes('later',out=DAYS[12])
    later.loc[11,'open'] = 11.
    after = quotes('after',halt=[11],out=DAYS[13])
    result = settle(early,waiting,same,later,after)
    for code, day in [('early',6),('waiting',13),('same',11)]:
        assert result.loc[code,'r_10'] == -.5
        assert result.loc[code,'r10_reason'] == 'delisted'
        assert result.loc[code,'r10_date'] == DAYS[day]
    assert result.loc['later','r_10'] == pytest.approx(.1)
    assert result.loc['after','r10_reason'] == 'resumed'
    assert result.loc['after','r_10'] == 0.
    assert settle(early,cap=6).loc['early','r_10'] == -.5
    assert settle(early,cap=5).loc['early','r10_reason'] == 'cutoff'
    assert settle(waiting,cap=12).loc['waiting','r10_reason'] == 'pending_resume'


def test_no_entry_no_synthetic_price_no_cross_stock_leak():
    entry = quotes('entry',halt=[1],out=DAYS[8])
    gap = quotes('gap').drop(11)
    absent = quotes('absent',halt=[10]).drop([11,12])
    invalid = quotes('invalid',halt=[11])
    invalid.loc[12,'open'] = 0
    pending = quotes('pending',halt=[11]).iloc[:12]
    result = settle(entry,gap,invalid,absent,pending)
    assert result.loc['absent','r10_date'] == DAYS[13]
    for name, why in [('entry','no_entry'),('gap','missing_quote'),('invalid','missing_resume_price'),
                      ('pending','pending_resume')]:
        assert np.isnan(result.loc[name,'r_10']) and pd.isna(result.loc[name,'r10_date'])
        assert result.loc[name,'r10_reason'] == why


def test_multi_year_halt_reads_only_through_fold_boundary(tmp_path,monkeypatch):
    monkeypatch.setattr(r10.cfg,'CLEAN_DIR',tmp_path)
    days = DAYS[:12].append(pd.Index(['2020-12-30','2021-01-04','2021-01-05']))
    bars = quotes(halt=[11,12],days=days)
    bars.loc[13,'nav'] = 24.
    for year,frame in bars.groupby(bars.date.str[:4]):
        frame.to_parquet(tmp_path/f'daily_{year}.parquet',index=False)
    keys = bars.iloc[:1][r10.KEY]
    assert r10.load_r10(keys,days,days[12]).r10_reason.iat[0] == 'pending_resume'
    assert r10.load_r10(keys,days,days[13]).r_10.iat[0] == pytest.approx(.2)


def test_market_mean_and_normalized_path_only_replace_r10():
    lab = pd.DataFrame(dict(date=['d1']*50+['d2']*49,r_10=[-.5]+[.1]*98,
                            r10_reason=['delisted']+['resumed']*98))
    energy = torch.ones(len(lab))
    path, market = torch.ones(len(lab),10), torch.ones(2,10)
    path[:,9] = torch.nan
    y, mean = replace_endpoint((energy,path,market),lab)
    assert y[0] == -.5 and path[0,9] == -10
    assert mean[0] == pytest.approx((-.5+49*.1)/50)
    assert market[0,9].item() == pytest.approx(mean[0]/.05) and torch.isnan(market[1,9])
    assert (energy==1).all() and (market[:,:9]==1).all() and (path[:,:9]==1).all()
