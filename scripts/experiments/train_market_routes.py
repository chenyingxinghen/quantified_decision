"""Shared panels, private seed states. Benchmark before routing, routing before capacity."""
from __future__ import annotations
import json
import os
import sys
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
from scripts.experiments import train_market_interaction as ref
from core.models.market_routes import MarketRoute, ROUTES
from core.eval.fold_archive import exclusive_run, file_sha, write_json

OUT = ref.OUT.parent/'market_routes_v1'
DEVICE = torch.device('cuda')
SEEDS = (7, 27)


class Fold:
    def __init__(self, year, folder):
        self.year = year
        cal = pd.Index(ref.trading_calendar()); cal = cal[cal <= '2023-12-31']
        signal, label = ref.split_boundary(cal, year)
        cols = ref.feature_columns()
        raw = [ref.load_annual_panel(cal, y, cols) for y in range(2010, year+1)]
        limits = [p.days_through(signal) for p in raw[:-1]]
        norms = ref.fit_annual_norms(raw[:-1], limits)
        self.norms = {k:v.to_dict() for k,v in norms.items()}
        limits.append(len(raw[-1].raw.parts))
        self.panels = [ref.TrainingPanel(p,norms['rank'].transform(p.raw.rank[:p.rows_through(n)]),n)
                       for p,n in zip(raw,limits)]
        self.banks = [ref.HistoryBank(p,norms,DEVICE) for p in self.panels]
        self.targets = []; audit = []
        for i,p in enumerate(self.panels):
            cut = label if i<len(raw)-1 else raw[-1].quote_end
            e,a = ref.load_mature_energy(p,cut)
            path,market,b = ref.load_path_targets(p,cal,cut)
            self.targets.append(tuple(torch.as_tensor(x,device=DEVICE,dtype=torch.float32)
                                      for x in (e/.05,path,market)))
            audit.append({'energy':a,'path':b})
        self.work = [(i,ds) for i,p in enumerate(self.panels[:-1]) for ds in p.blocks()]
        write_json(folder/'label_audit.json',audit)
        write_json(folder/'norms.json',self.norms)
        raw[-1].raw.keys.to_parquet(folder/'validation_universe.parquet',index=False)


class Run:
    def __init__(self, arm, seed, parallel):
        self.arm, self.seed = arm, seed
        self.rng = np.random.default_rng(seed)
        # No stochastic forward ops. Construct both models before launching worker threads.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.model = MarketRoute(arm).to(DEVICE)
        self.opt = torch.optim.AdamW(self.model.parameters(),lr=.001,weight_decay=.0001,fused=True)
        self.stream = torch.cuda.Stream() if parallel else torch.cuda.current_stream()

    def train(self, fold, limit=None):
        with torch.cuda.stream(self.stream):
            self.model.train()
            for j in self.rng.permutation(len(fold.work))[:limit]:
                i,ds = fold.work[j]; p = fold.panels[i]; bank = fold.banks[i]
                e,path,market = fold.targets[i]; rs = p.rows(ds)
                den = [torch.isfinite(x).sum() for x in (e[rs],path[rs]-market[bank.day[rs]],market[ds])]
                self.opt.zero_grad(set_to_none=True)
                losses = []
                for d in range(ds.start,ds.stop,2):
                    one = slice(d,min(d+2,ds.stop)); rr = p.rows(one)
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        out = self.model.block_outputs(torch.as_tensor(p.rank[rr],device=DEVICE),*bank.inputs(one,rr))
                    loss = (ref._term(out['score'],e[rr],den[0])
                            +.2*ref._term(out['residual'],path[rr]-market[bank.day[rr]],den[1])
                            +.2*ref._term(out['market'],market[one],den[2]))
                    losses.append(loss.detach()); loss.backward()
                if not torch.isfinite(torch.cat((torch.stack(losses),self.model.clip()))).all():
                    raise ValueError('nonfinite loss or gradient')
                self.opt.step()
            self.stream.synchronize()

    def save(self, folder, fold, epoch, sources):
        path = folder/f'{self.arm}_s{self.seed}_e{epoch:02}.pt'
        if path.exists(): raise FileExistsError(path)
        tmp = path.with_suffix('.partial')
        torch.save(dict(state_dict={k:v.cpu() for k,v in self.model.state_dict().items()},
                        optimizer=self.opt.state_dict(),rng=self.rng.bit_generator.state,epoch=epoch,
                        seed=self.seed,arm=self.arm,norms=fold.norms,sources=sources,batch_days=2),tmp)
        os.replace(tmp,path)
        write_json(path.with_suffix('.json'),dict(sha=file_sha(path),epoch=epoch))

    def evaluate(self, fold, epoch):
        sample = np.unique(np.linspace(0,fold.panels[-2].days-12,32,dtype=int))
        for split,i,dates in [('train_recent',-2,sample),('validation',-1,range(fold.panels[-1].days))]:
            metrics = ref.measure(self.model,fold.panels[i],fold.banks[i],fold.targets[i],DEVICE,dates)
            if not np.isfinite(list(metrics.values())).all(): raise ValueError('nonfinite measurement')
            yield dict(year=fold.year,arm=self.arm,seed=self.seed,epoch=epoch,split=split,**metrics)


def train_pair(pair,fold,parallel,limit=None):
    # Owners retain all shared and cross-stream tensors until this full barrier.
    torch.cuda.synchronize()
    if parallel:
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(run.train,fold,limit) for run in pair]
            for job in jobs: job.result()
    else:
        for run in pair: run.train(fold,limit)
    torch.cuda.synchronize()


def sample_gpu(stop,rows):
    fields = ('temperature.gpu,clocks.sm,power.draw,utilization.gpu,memory.used,'
              'clocks_throttle_reasons.sw_thermal_slowdown,clocks_throttle_reasons.hw_thermal_slowdown')
    while not stop.is_set():
        line = subprocess.check_output(['nvidia-smi','--query-gpu='+fields,'--format=csv,noheader,nounits'],
                                       timeout=10,text=True).splitlines()[0]
        temp,mhz,watts,util,mem,sw,hw = [s.strip() for s in line.split(',')]
        rows.append(dict(time=time.time(),temp=int(temp),mhz=int(mhz),watts=float(watts),util=int(util),
                         mem=int(mem),thermal='Active' in (sw,hw)))
        stop.wait(1)


def benchmark(folder,sources):
    folder.mkdir()
    fold = Fold(2014,folder)
    for mode in [False,True]:
        train_pair([Run('market_only',seed,mode) for seed in SEEDS],fold,mode,8)
    results = []; states = {}
    for idx,mode in enumerate([False,True,True,False]):
        part = folder/str(idx); part.mkdir()
        pair = [Run('market_only',seed,mode) for seed in SEEDS]
        if pair[0].opt is pair[1].opt or any(a.data_ptr()==b.data_ptr() for a,b in
                zip(pair[0].model.parameters(),pair[1].model.parameters(),strict=True)):
            raise ValueError('aliased seed state')
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        samples = []; stop = threading.Event()
        with ThreadPoolExecutor(max_workers=1) as pool:
            monitor = pool.submit(sample_gpu,stop,samples)
            start = time.perf_counter()
            try:
                train_pair(pair,fold,mode)
                trained = time.perf_counter()
                for run in pair: run.save(part,fold,1,sources)
                metrics = [row for run in pair for row in run.evaluate(fold,1)]
                end = time.perf_counter()
            finally:
                stop.set()
            monitor.result()
        if len(samples)<2: raise ValueError('missing GPU samples')
        pd.DataFrame(samples).to_csv(part/'gpu.csv',index=False)
        deltas = []
        for run in pair:
            vector = torch.nn.utils.parameters_to_vector(run.model.parameters()).detach().cpu()
            if not torch.isfinite(vector).all(): raise ValueError('invalid parameters')
            deltas.append(float((vector-states.setdefault(run.seed,vector)).abs().max()))
            if any(int(s['step'])!=len(fold.work) for s in run.opt.state.values()):
                raise ValueError('wrong optimizer clock')
        row = dict(parallel=mode,train=trained-start,total=end-start,metrics=metrics,delta=deltas,
                   peak_mib=torch.cuda.max_memory_allocated()/2**20,temperature=max(x['temp'] for x in samples),
                   thermal_fraction=np.mean([x['thermal'] for x in samples]))
        results.append(row); print(row,flush=True)
        write_json(folder/'runs.json',results)
        del pair,run
    serial = [results[0],results[3]]; dual = results[1:3]
    speed = sum(x['total'] for x in serial)/sum(x['total'] for x in dual)
    use = (speed>=1.10 and all(a['total']<b['total'] for a,b in zip(dual,serial))
           and max(x['thermal_fraction'] for x in dual)<=max(x['thermal_fraction'] for x in serial)+.05
           and max(x['temperature'] for x in dual)<=max(x['temperature'] for x in serial)+2
           and max(max(x['delta']) for x in dual)<=max(.0001,2*max(serial[1]['delta'])))
    decision = dict(speed=speed,parallel=bool(use),sources=sources)
    write_json(folder/'decision.json',decision); print(decision,flush=True)
    return bool(use)


def experiment(folder,arms,parallel,sources):
    folder.mkdir()
    for year in ref.YEARS:
        part = folder/str(year); part.mkdir()
        fold = Fold(year,part); rows = []
        for arm in arms:
            pair = [Run(arm,seed,parallel) for seed in SEEDS]
            for epoch in range(ref.EPOCHS+1):
                if epoch: train_pair(pair,fold,parallel)
                for run in pair: run.save(part,fold,epoch,sources)
                for run in pair: rows.extend(run.evaluate(fold,epoch))
                pd.DataFrame(rows).to_csv(part/'curves.csv',index=False)
                print(rows[-1],flush=True)
            del pair,run
        del fold
        torch.cuda.empty_cache()
    for path in folder.glob('*/*.pt'):
        if file_sha(path)!=json.loads(path.with_suffix('.json').read_text())['sha']:
            raise ValueError(path)
    count = len(list(folder.glob('*/*.pt')))
    if count!=len(arms)*3*2*17: raise ValueError('missing checkpoint')
    write_json(folder/'verified.json',dict(count=count))


def main():
    torch.set_num_threads(2); torch.set_num_interop_threads(1); torch.set_float32_matmul_precision('high')
    root = ref.cfg.ROOT
    binding = json.loads((ref.OUT/'binding.json').read_text(encoding='utf8'))
    sources = dict(binding['sources'])
    for name in ['scripts/experiments/train_market_routes.py','core/models/market_routes.py']:
        sources[name] = file_sha(root/name)
    def verify():
        for name,digest in {**sources,**binding['inputs']}.items():
            if file_sha(root/name)!=digest: raise ValueError(f'snapshot changed: {name}')
    with exclusive_run(ref.cfg.ACTIVE_DATA_DIR/'experiments/model_diagnostics/market_routes_v1.lock'):
        if sys.argv[1:]==['--benchmark']:
            with exclusive_run(ref.cfg.ACTIVE_DATA_DIR/'experiments/model_diagnostics/market_interaction_v1.lock'):
                verify(); OUT.mkdir()
                benchmark(OUT/'benchmark',sources)
                verify()
                write_json(OUT/'benchmark'/'verified.json',dict(inputs=binding['inputs']))
            return
        decision = json.loads((OUT/'benchmark'/'decision.json').read_text())
        verified = json.loads((OUT/'benchmark'/'verified.json').read_text())
        if decision['sources']!=sources or verified['inputs']!=binding['inputs']: raise ValueError('benchmark changed')
        if (OUT/'binding.json').exists(): raise FileExistsError(OUT)
        print('Waiting for sealed interaction experiment',flush=True)
        until = time.monotonic()+24*3600
        while not (ref.OUT/'complete.json').exists():
            if time.monotonic()>until: raise TimeoutError('interaction experiment not sealed')
            time.sleep(30)
        flags = json.loads((ref.OUT/'complete.json').read_text())
        if not flags.get('complete') or not flags.get('sources_inputs_unchanged'): raise ValueError(flags)
        verify()
        write_json(OUT/'binding.json',dict(sources=sources,inputs=binding['inputs'],arms=list(ROUTES)+['small'],
                   years=ref.YEARS,seeds=SEEDS,epochs=16,clip='market and stock separately 5'))
        parallel = decision['parallel']
        verify()
        experiment(OUT/'routes',ROUTES,parallel,sources)
        verify()
        experiment(OUT/'capacity',['small'],parallel,sources)
        verify()
        write_json(OUT/'complete.json',dict(complete=True,sources_inputs_unchanged=True))


if __name__=='__main__': main()
