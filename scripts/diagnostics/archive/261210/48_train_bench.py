"""训练数据通路基准：定位 `fit_model` 与纯 compute 之间的吞吐差（03 §8 / 日志 43）。

背景：全量 train 1017.8 万行 × 37 列，bs=512 时约 19,900 step/epoch。日志 43 实测
`fit_model` 路径远慢于「纯 compute 单步 × 步数」，怀疑成本在 `Xt[idx]`（GPU 高级索引
每步新建张量）而不是模型本身。本脚本把三段成本拆开量：

    A. 纯 compute      —— 固定 batch 反复 forward/backward，不碰索引
    B. GPU 常驻 + 高级索引 —— 现状：`Xt[idx]`（idx 为 numpy 数组）
    C. CPU 常驻 + 逐批 H2D —— 候选：`numpy[idx]` 后 `.to(dev)`
    D. GPU 常驻 + 每 epoch 一次 permute 后连续切片 —— 候选：1 次 gather + 零拷贝切片

只跑 200 step 取样，不写任何数据，不改 `core/models/trainer.py`。

用法：
    python scripts/diagnostics/48_train_bench.py --rows 2000000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import labels as lb  # noqa: E402
from config import pipeline as cfg  # noqa: E402
from core.models import build_group_model  # noqa: E402


def group_soft_ce(logp, target):
    return -(target * logp).sum(dim=1).mean()


def _mk(n_rows: int, n_feat: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, (n_rows, n_feat)).astype(np.float32)
    y = rng.random((n_rows, 9)).astype(np.float32)
    y /= y.sum(axis=1, keepdims=True)
    return X, y


def _times(fn, steps: int) -> tuple[float, int]:
    """返回 (总秒数, 实际 step 数)；前 20 step 视为预热丢弃。"""
    fn(0)  # warmup / cudnn autotune
    torch.cuda.synchronize()
    t = time.perf_counter()
    done = 0
    for i in range(1, steps + 1):
        fn(i)
        done += 1
    torch.cuda.synchronize()
    return time.perf_counter() - t, done


def run(mode: str, X: np.ndarray, y: np.ndarray, bs: int, steps: int,
        dev: torch.device, n_feat: int, amp: str = "off") -> dict:
    torch.manual_seed(0)
    model = build_group_model(n_feat, len(lb.KEYPOINT_SCALES), len(lb.KEYPOINT_CLASSES),
                              seed=0).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    n = len(X)

    if mode in ("compute", "gpu_index"):
        Xg = torch.tensor(X, device=dev)
        yg = torch.tensor(y, device=dev)
        xb = Xg[:bs].contiguous()
        yb = yg[:bs].contiguous()

    if mode == "compute":
        def step(i):
            model.train()
            opt.zero_grad(set_to_none=True)
            if amp == "bf16":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = group_soft_ce(model(xb), yb)
            else:
                loss = group_soft_ce(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

    elif mode == "gpu_index":
        offs = np.arange(steps + 2) * bs % max(1, n - bs)

        def step(i):
            idx = (offs[i] + np.arange(bs)) % n
            model.train()
            opt.zero_grad(set_to_none=True)
            loss = group_soft_ce(model(Xg[idx]), yg[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

    elif mode == "cpu_h2d":
        def step(i):
            s = i * bs % max(1, n - bs)
            xb2 = torch.from_numpy(X[s:s + bs]).to(dev, non_blocking=True)
            yb2 = torch.from_numpy(y[s:s + bs]).to(dev, non_blocking=True)
            model.train()
            opt.zero_grad(set_to_none=True)
            loss = group_soft_ce(model(xb2), yb2)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

    elif mode == "gpu_permute":
        Xg = torch.tensor(X, device=dev)
        yg = torch.tensor(y, device=dev)

        def step(i):
            if i % 25 == 0:                      # 每 25 step 假装是一次 epoch 级重排
                p = torch.randperm(n, device=dev)
                Xg.copy_(Xg[p])
                yg.copy_(yg[p])
            s = (i * bs) % max(1, n - bs)
            model.train()
            opt.zero_grad(set_to_none=True)
            loss = group_soft_ce(model(Xg[s:s + bs]), yg[s:s + bs])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
    else:
        raise ValueError(mode)

    sec, done = _times(step, steps)
    return {"mode": mode, "bs": bs, "amp": amp,
            "ms_per_step": round(1000 * sec / done, 2),
            "rows_per_s": round(bs * done / sec, 0),
            "gpu_mem_mb": round(torch.cuda.max_memory_allocated() / 2**20, 0)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=2_000_000)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--feat", type=int, default=37)
    ap.add_argument("--out", default="data/_meta/train_bench.json")
    a = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA")
    dev = torch.device("cuda")
    print(f"gpu {torch.cuda.get_device_name(0)}  rows={a.rows:,} feat={a.feat} "
          f"steps={a.steps}")

    X, y = _mk(a.rows, a.feat)
    full_epoch_rows = 10_177_898
    res = []
    for amp in ("off", "bf16"):
        for bs in (512, 2048):
            for mode in ("compute", "gpu_index", "cpu_h2d", "gpu_permute"):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                try:
                    r = run(mode, X, y, bs, a.steps, dev, a.feat, amp)
                except RuntimeError as e:
                    r = {"mode": mode, "bs": bs, "amp": amp, "error": str(e)[:120]}
                if "rows_per_s" in r and r["rows_per_s"]:
                    r["est_epoch_s"] = round(full_epoch_rows / r["rows_per_s"], 0)
                res.append(r)
                print(f"  amp={amp:4s} bs={bs:5d} {mode:11s} "
                      f"{r.get('ms_per_step', '-')!s:>7} ms/step  "
                      f"{r.get('rows_per_s', '-')!s:>9} rows/s  "
                      f"epoch≈{r.get('est_epoch_s', '-')}s  "
                      f"{r.get('gpu_mem_mb', '-')} MB"
                      + (f"  ERR {r['error']}" if "error" in r else ""))

    out = {"gpu": torch.cuda.get_device_name(0), "rows": a.rows, "feat": a.feat,
           "full_epoch_rows": full_epoch_rows, "results": res}
    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"-> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
