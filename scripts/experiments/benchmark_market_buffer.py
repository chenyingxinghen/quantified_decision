"""训练块微基准：同前向/损失/更新，仅替换辅助计数同步。非全epoch排期。"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import time
import torch
from config import pipeline as cfg
from core.models.temporal_joint import make_temporal_model
from core.eval.market_frequency import MarketGradientBuffer
from core.eval.temporal_fast import CountedMarketBuffer, market_counts
from core.eval.fold_archive import write_json


def main():
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(77)
    n = 256; groups = 12
    rank = torch.randn(n, 49, device=device)
    stage = torch.randn(n, 60, 8, device=device); stage[..., -1] = 1
    industry = torch.randn(groups, 60, 8, device=device); industry[..., -1] = 1
    market = torch.randn(60, 17, device=device)
    args = (rank, stage, industry, market, torch.arange(n, device=device),
            torch.arange(n, device=device)%groups, torch.zeros(n, dtype=torch.long, device=device))
    target = torch.randn(1, 10, device=device)
    count = sum(market_counts(target))
    timings = []
    for repeat in range(3):
        order = ['reference', 'counted'] if repeat%2 == 0 else ['counted', 'reference']
        for method in order:
            model = make_temporal_model('temporal_multi', 7).to(device).train()
            buffer = MarketGradientBuffer(model) if method == 'reference' else CountedMarketBuffer(model)
            opt = torch.optim.AdamW(model.parameters(), lr=.001, fused=device.type == 'cuda')
            def block():
                opt.zero_grad(set_to_none=True)
                for _ in range(8):
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                        out = model.block_outputs(*args)
                    if method == 'reference':
                        buffer.accumulate(out['market'], target)
                    else:
                        buffer.accumulate_counted(out['market'], target, count)
                    loss = (out['score'].float().square().mean()+.2*out['residual'].float().square().mean())/8
                    if not torch.isfinite(loss): raise ValueError('nonfinite objective')
                    loss.backward()
                if method == 'counted': buffer.check_block()
                buffer.flush()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5, foreach=True)
                opt.step()
            block()
            if device.type == 'cuda': torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(4): block()
            if device.type == 'cuda': torch.cuda.synchronize()
            row = dict(repeat=repeat, method=method, seconds=time.perf_counter()-start, blocks=4)
            timings.append(row); print(row, flush=True)
    out = cfg.ACTIVE_DATA_DIR/'experiments/dual_alpha/temporal_perf_v1'
    out.mkdir(parents=True, exist_ok=True)
    write_json(out/'training_microbenchmark.json', {'scope':'synthetic 256 stocks, 12 groups, repeated day, 8-day blocks; NOT full epoch; concurrent GPU training', 'timings':timings})


if __name__ == '__main__': main()
