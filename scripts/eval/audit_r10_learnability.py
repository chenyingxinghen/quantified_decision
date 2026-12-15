"""Small walk-forward probes using signal-day features in the top volatility percentile."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from core.eval.fold_archive import read_json, write_json, file_sha
from core.models.norm import NormStats
from scripts.eval import audit_r10_six_tail as six
from scripts.eval.audit_r10_score_grad import PLAN

refs = six.refs
OUT = refs.ROOT/'r10_learnability_v1'
YEARS = (2016,2018,2020,2022)
COLS = six.ref.feature_columns()
EXTRA = ['close','is_limit_down','downs20']


def load_features(cal):
    bars = refs.volatility()
    hashes = read_json(refs.panel(2022)/'binding.json')['hashes']
    frames = {}
    for year in range(2010,2023):
        dates = cal[cal.str.startswith(str(year))]
        f = refs.cfg.FEATURES_DIR/f'features_{year}.parquet'
        if hashes[str(f)]!=file_sha(f):
            raise ValueError(f)
        k = pd.read_parquet(f,columns=refs.KEY+COLS,filters=[('date','<=',dates[-3])])
        data = k.merge(bars.loc[bars.date.str.startswith(str(year))],on=refs.KEY,validate='1:1')
        tail = data.loc[data.groupby('date').vol.rank(pct=True).gt(.99)].copy()
        raw = pd.concat([pd.read_parquet(refs.cfg.CLEAN_DIR/f'daily_{y}.parquet',
                         columns=refs.KEY+['close','is_limit_down','adjustflag']) for y in (year-1,year)])
        if not raw.adjustflag.eq('3').all():
            raise ValueError('expected raw quotes')
        raw = raw.sort_values(['code','date'],ignore_index=True)
        raw['downs20'] = raw.groupby('code').is_limit_down.rolling(20,min_periods=1).sum().droplevel(0)
        frames[year] = tail.merge(raw[refs.KEY+EXTRA],on=refs.KEY,validate='1:1').sort_values(refs.KEY,ignore_index=True)
        if len(tail)!=len(frames[year]):
            raise ValueError('quote coverage')
    return frames


def training(frames,cal,year):
    first = cal.searchsorted(f'{year}-01-01')
    cut = cal[first-1]
    parts = []
    for y in range(2010,year):
        k = frames[y].loc[frames[y].date.le(cal[first-8])].reset_index(drop=True)
        lab = refs.r10.load_r10(k[refs.KEY],cal,cut)
        parts.append(k.assign(r_10=lab.r_10,r10_reason=lab.r10_reason))
    d = pd.concat(parts,ignore_index=True).dropna(subset=['r_10'])
    check = pd.read_csv(refs.OUT/f'{year}.csv')
    np.testing.assert_array_equal([len(d),d.r10_reason.eq('delisted').sum(),d.r_10.ge(.10).sum(),d.r_10.le(-.10).sum()],
                                  check[['tail','delist','gains','losses']].sum().to_numpy())
    return d


def probe(frames,cal,year):
    train = training(frames,cal,year)
    folder = refs.panel(year)
    six.prior.check(folder,['labels.parquet','norms.json'],{})
    lab = pd.read_parquet(folder/'labels.parquet',columns=refs.KEY+['r_10','r10_reason'])
    test = frames[year].merge(lab,on=refs.KEY,how='left',validate='1:1')
    norm = NormStats.from_dict(read_json(folder/'norms.json')['rank'])
    x,z = [norm.transform(d[COLS].to_numpy()) for d in (train,test)]
    importance = []
    for model in ('cs49','extra'):
        if model=='extra':
            x,z = [np.column_stack((a,d[EXTRA].to_numpy(float))) for a,d in [(x,train),(z,test)]]
        reg = LGBMRegressor(n_estimators=80,learning_rate=.05,num_leaves=7,max_depth=3,min_child_samples=100,
                            n_jobs=2,random_state=7,verbosity=-1,deterministic=True,force_col_wise=True)
        reg.fit(x,train.r_10)
        test[model] = reg.booster_.predict(z,num_threads=2)
        for name,weight in zip(COLS+EXTRA, reg.booster_.feature_importance('gain')):
            importance.append(dict(year=year,model=model,feature=name,gain=weight))
    return test.assign(year=year), importance


def diagnostics(data):
    rows = []
    for (year,date),d in data.groupby(['year','date']):
        y = d.r_10.to_numpy(float)
        gone = d.r10_reason.eq('delisted').to_numpy()
        for name in ('cs49','extra'):
            score = d[name].to_numpy(float)
            rec = dict(year=year,date=date,model=name,**six.direction(score,y,gone))
            ids = np.lexsort((d.code.to_numpy(str),-score))
            n = len(ids)//5
            if n<1:
                raise ValueError('thin tail')
            for k,ix in [('hi',ids[:n]),('lo',ids[-n:]),('all',ids)]:
                v = y[ix]
                rec[k+'_missing'] = np.isnan(v).sum()
                if np.isfinite(v).all():
                    rec[k] = v.mean()*100
                    rec[k+'_gain'] = (v>=.10).mean()*100
                    rec[k+'_loss'] = (v<=-.10).mean()*100
            rows.append(rec)
    return pd.DataFrame(rows)


def main():
    if (OUT/'complete.json').exists():
        six.rep.coverage.verify(OUT)
        return
    OUT.mkdir(exist_ok=True)
    cal = pd.Index(refs.trading_calendar())
    frames = load_features(cal)
    results, importance = [], []
    for year in YEARS:
        df, weights = probe(frames,cal,year)
        results.append(df)
        importance.extend(weights)
        print('verified',year,len(df),flush=True)
    data = pd.concat(results,ignore_index=True)
    days = diagnostics(data)
    pair = days.groupby(['year','model'])[['other_hit','delist_hit','all_hit']].mean()
    complete = days.dropna(subset=['hi','lo'])
    stats = complete.groupby(['year','model'])[['hi','lo','hi_gain','lo_gain','hi_loss','lo_loss']].mean()
    tab = pair.join(stats).join(complete.groupby(['year','model']).size().rename('days'))
    print(tab.round(5).to_string())
    data.to_parquet(OUT/'predictions.parquet',index=False)
    days.to_csv(OUT/'days.csv',index=False)
    tab.to_csv(OUT/'summary.csv')
    pd.DataFrame(importance).to_csv(OUT/'importance.csv',index=False)
    inputs = [Path(__file__),PLAN,Path(refs.__file__),Path(six.__file__),*(refs.panel(y)/'complete.json' for y in YEARS)]
    write_json(OUT/'complete.json',dict(complete=True,inputs={str(p):file_sha(p) for p in inputs},
               outputs={p.name:file_sha(p) for p in OUT.iterdir() if p.suffix in ('.parquet','.csv')}))


if __name__ == '__main__':
    main()
