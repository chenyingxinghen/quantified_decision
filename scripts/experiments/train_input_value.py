"""Two-fold screening, sealed fixed starting weights and epoch-eight control."""
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import pandas as pd
import torch
from core.eval.fold_archive import exclusive_run, file_sha, read_json, write_json
from core.eval.input_value import measure, paired
from core.models.input_value import TRAIN_ARMS, InputValue
from scripts.eval import evaluate_input_value as ev
from scripts.experiments.train_market_routes import Run, SEEDS, Fold

OUT = ev.OUT.parent/'screen_2014_2018'
YEARS = (2014, 2018)
PAIRS = [('fixed','no_market'), ('stats','no_market'), ('fixed','no_path'),
         ('fixed','short10'), ('stats','fixed')]


def snapshot():
    meta = read_json(ev.OUT/'complete.json')
    if not meta['complete'] or meta['epoch'] != 8 or any(meta[k]!=v for k,v in ev.binding().items()):
        raise ValueError('inference binding')
    for name, digest in meta['outputs'].items():
        if file_sha(ev.OUT/name) != digest:
            raise ValueError(name)
    return dict(years=list(YEARS), seeds=list(SEEDS), arms=list(TRAIN_ARMS), epochs=8,
                sources={**meta['sources'], **meta['evaluation'], __file__:file_sha(Path(__file__))},
                inputs=meta['inputs'], inference=file_sha(ev.OUT/'complete.json'))


def fit(folder, fold, arm, seed, initial, sources):
    run = Run('fixed', seed, False)
    run.arm = arm
    run.model = InputValue(arm).cuda()
    run.model.load_state_dict(initial)
    run.opt = torch.optim.AdamW(run.model.parameters(), lr=.001, weight_decay=.0001, fused=True)
    for epoch in range(9):
        start = time.monotonic()
        if epoch:
            run.train(fold)
        run.save(folder, fold, epoch, sources)
        print(f'{fold.year} {arm} seed={seed} epoch={epoch} seconds={time.monotonic()-start:.1f}', flush=True)
    frame, _ = measure(run.model, fold)
    frame.to_parquet(folder/f'{arm}_s{seed}.parquet', index=False)
    return frame


def screen(year, meta):
    folder = OUT/str(year)
    folder.mkdir()
    fold = Fold(year, folder)
    for name in ['norms.json','label_audit.json','validation_universe.parquet']:
        if file_sha(folder/name) != file_sha(ev.archive.ROOT/'routes'/str(year)/name):
            raise ValueError(name)
    control = pd.read_parquet(ev.OUT/f'daily_{year}.parquet')
    rows = []
    for seed in SEEDS:
        initial = ev.archive.load_state('routes','fixed',year,seed,0,read_json(ev.OUT/'complete.json')['sources'])
        frames = {'fixed':control[control.arm.eq('fixed') & control.seed.eq(seed)]}
        for arm in TRAIN_ARMS:
            frames[arm] = fit(folder, fold, arm, seed, initial, meta['sources'])
        for left,right in PAIRS:
            rows.append(dict(year=year,seed=seed,comparison=f'{left} - {right}',**paired(frames[left],frames[right])))
        pd.DataFrame(rows).to_csv(folder/'paired.csv',index=False)
    return rows


def report(frame):
    frame.to_csv(OUT/'paired.csv', index=False)
    metrics = ['energy_ic','r10_ic','down_ic','excess']
    values = frame.copy()
    values['excess'] *= 100
    lines = ['# 输入消融两折初筛', '', '2014、2018 年，种子 7 和 27，第 8 轮。左组减右组，Top5 为十日费前超额差（百分点）。各指标按共同有效日配对，种子与年份等权。2023 年未重训，结论仅用于筛选。', '']
    for title, keys in [('总体',['comparison']),('分年',['comparison','year']),('分种子',['comparison','seed'])]:
        lines.extend([f'## {title}', '', '|比较|Energy IC|R10 IC|跌日 R10 IC|Top5|','|---|---:|---:|---:|---:|'])
        for key, row in values.groupby(keys)[metrics].mean().iterrows():
            name = ' '.join(map(str,key)) if isinstance(key,tuple) else key
            lines.append(f'|{name}|'+'|'.join(f'{x:+.6f}' for x in row)+'|')
        lines.append('')
    lines.append('每组逐指标配对天数见 paired.csv。BF16 跨运行存在数值漂移，小差异需谨慎解释。')
    (OUT/'report.md').write_text('\n'.join(lines),encoding='utf8')


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    with exclusive_run(ev.archive.ref.cfg.ACTIVE_DATA_DIR/'experiments/model_diagnostics/input_value_v1.lock'):
        meta = snapshot()
        OUT.mkdir()
        write_json(OUT/'binding.json',meta)
        rows = []
        for year in YEARS:
            print('loading',year,flush=True)
            rows.extend(screen(year,meta))
            torch.cuda.empty_cache()
        checkpoints = list(OUT.glob('*/*.pt'))
        if len(checkpoints)!=144 or snapshot()!=meta:
            raise ValueError('incomplete archive or changed inputs')
        for path in checkpoints:
            if file_sha(path)!=read_json(path.with_suffix('.json'))['sha']:
                raise ValueError(path)
        report(pd.DataFrame(rows))
        write_json(OUT/'complete.json',dict(complete=True,checkpoints=len(checkpoints),
                   outputs={str(p.relative_to(OUT)):file_sha(p) for p in OUT.rglob('*') if p.suffix in ('.csv','.parquet','.md')}))
        print('complete',flush=True)


if __name__=='__main__':
    main()
