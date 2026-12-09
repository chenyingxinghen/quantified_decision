"""训练吞吐归因：把一次 step 拆成 forward / backward / clip / sync 四段，量化各自成本。

用法：python scripts/experiments/perf_bench.py --batch 4096 --feats 64
"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np, torch
from torch import nn
from core.models import build_model
from core.models.losses import huber_ndcg

ap = argparse.ArgumentParser()
ap.add_argument("--batch", type=int, default=4096)
ap.add_argument("--feats", type=int, default=64)
ap.add_argument("--iters", type=int, default=30)
args = ap.parse_args()

torch.backends.cudnn.benchmark = True
X = torch.randn(args.batch, args.feats, device="cuda")
y = torch.randn(args.batch, 1, device="cuda") * 0.02
m = build_model(args.feats, seed=7).cuda()
opt = torch.optim.AdamW(m.parameters(), lr=1e-3)

def bench(fn, label, warm=10):
    for _ in range(warm): fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(args.iters): fn()
    e.record(); torch.cuda.synchronize()
    ms = s.elapsed_time(e) / args.iters
    print(f"{label:28s} {ms:7.1f} ms  {args.batch/ms*1000/1e3:6.1f}k rows/s", flush=True)
    return ms

def fwd():
    m.train(); return m(X)
def fwdbwd():
    opt.zero_grad(set_to_none=True); loss = huber_ndcg(m(X), y); loss.backward()
def fwdbwd_clip():
    opt.zero_grad(set_to_none=True); loss = huber_ndcg(m(X), y); loss.backward()
    nn.utils.clip_grad_norm_(m.parameters(), 5.0, error_if_nonfinite=True); opt.step()
def fwdbwd_clip_sync():
    opt.zero_grad(set_to_none=True); loss = huber_ndcg(m(X), y); loss.backward()
    g = nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step()
    _ = float(loss.detach()); _ = float(g)          # 现行 train_step 的两次同步
def step_nosync():
    opt.zero_grad(set_to_none=True); loss = huber_ndcg(m(X), y); loss.backward()
    nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step()   # 不取标量

bench(fwd, "forward only")
bench(fwdbwd, "fwd+bwd")
bench(fwdbwd_clip, "fwd+bwd+clip+step")
t_base = bench(fwdbwd_clip_sync, "fwd+bwd+clip+step+2sync (现行)")
t_nosync = bench(step_nosync, "去掉两次 float() 同步")

# TF32
old = torch.backends.cuda.matmul.allow_tf32
torch.backends.cuda.matmul.allow_tf32 = True
t_tf32 = bench(fwdbwd_clip_sync, "现行 + TF32")
torch.backends.cuda.matmul.allow_tf32 = old

# fused AdamW
opt2 = torch.optim.AdamW(m.parameters(), lr=1e-3, fused=True)
def step_fused():
    opt2.zero_grad(set_to_none=True); loss = huber_ndcg(m(X), y); loss.backward()
    nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt2.step()
bench(step_fused, "nosync + fused AdamW")

# torch.compile
try:
    mc = torch.compile(build_model(args.feats, seed=7).cuda(), mode="reduce-overhead")
    optc = torch.optim.AdamW(mc.parameters(), lr=1e-3)
    def step_compiled():
        optc.zero_grad(set_to_none=True); loss = huber_ndcg(mc(X), y); loss.backward()
        nn.utils.clip_grad_norm_(mc.parameters(), 5.0); optc.step()
    bench(step_compiled, "nosync + torch.compile", warm=5)
except Exception as ex:
    print("compile failed:", type(ex).__name__, ex)

print(f"\n同步开销 {(t_base - t_nosync) / t_base * 100:.1f}%   TF32 收益 {(t_base - t_tf32) / t_base * 100:.1f}%")
