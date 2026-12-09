from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


DAY_PACK = 8


@dataclass
class TrainSpec:
    epochs: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 5.0
    batch_size: int = 512
    patience: int = 5
    pack_days: int = DAY_PACK        # 按日建模时整天打包的天数上限（1=逐日一步）
    amp: str = "off"                 # off | bf16：混合精度（实测 bs=1024 时 1.7x）
    shuffle: bool = False            # 每个 epoch 重排样本。默认关以保持阶段 B/C/D 可复现；
                                     # 逐票面板**必须**显式开（见 `_epoch_batches`）
    seed: int = 0                    # 打乱用，与模型 seed 分开


def resolve_device(device: str = "cpu") -> torch.device:
    """`auto` = 有 CUDA 就用 CUDA。

    实测（RTX 4050 Laptop，日志 40）：同一 TabularTransformer 单步 617 ms(CPU) vs 11.3 ms(GPU)。
    阶段 B 的合成/梯度检查固定 `cpu` 以保持数值可复现；阶段 C/D 用 `auto`。
    """
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


# 按日建模的模型（rank/stage）：单日样本量约 300~5000，逐日一步会让 GPU 空转
# （实测 rank 15 分钟未跑完 1 个 epoch）。这里把**整天**打包到 batch_size×pack_days，
# 天与天之间不切分（02 §2.3-15 的本意），既保持截面完整又提高吞吐。
def batch_indices(n: int, batch_size: int, dates: np.ndarray | None = None,
                  pack_days: int = DAY_PACK):
    if dates is None:
        for start in range(0, n, batch_size):
            yield slice(start, min(start + batch_size, n))
        return
    order = np.argsort(dates, kind="stable")
    sorted_dates = dates[order]
    groups = np.split(order, np.flatnonzero(sorted_dates[1:] != sorted_dates[:-1]) + 1)
    target = max(batch_size, batch_size * max(1, int(pack_days)))
    buf: list[np.ndarray] = []
    size = 0
    for group in groups:
        if not group.size:
            continue
        if buf and size + group.size > target:
            yield np.concatenate(buf)
            buf, size = [], 0
        buf.append(group)
        size += group.size
    if buf:
        yield np.concatenate(buf)


def train_step(model: nn.Module, xb: torch.Tensor, yb: torch.Tensor,
               optimizer: torch.optim.Optimizer, loss_fn,
               grad_clip: float = 5.0, amp: str = "off",
               want_norm: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
    """返回**设备上的** loss 张量（不 `.item()`），可选连梯度范数一起返回。

    每步 `.item()` 会强制一次设备同步。逐票面板一个 epoch 有近万步，bs=1024 时
    每次同步在 WDDM 上的代价可观（日志 43 §8 的性能复盘），而 epoch 均值本来只需要
    在 epoch 末读一次，所以这里把同步推迟到 epoch 边界。
    """
    model.train()
    optimizer.zero_grad(set_to_none=True)
    if amp == "bf16":
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = loss_fn(model(xb), yb)
    else:
        loss = loss_fn(model(xb), yb)
    loss.backward()
    # error_if_nonfinite=False：它的实现要读回 bool，等于每步一次同步。
    # 非有限值改在 epoch 末由 loss 均值检查（一次同步，且同样能拦住爆炸）。
    norm = nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=False)
    optimizer.step()
    return loss.detach(), (norm.detach() if want_norm else None)


def _epoch_batches(n: int, spec: TrainSpec, dates: np.ndarray | None,
                   rng: np.random.Generator) -> list:
    """一个 epoch 的批索引。

    **`dates is None` 且 `shuffle=True` 时必须打乱**：逐票面板的物理行序是
    「按 code、再按 date」，直接顺序切批会让每个 batch 都是同一只票连续 ~500 个交易日
    ——梯度高度相关，等价于单票小批量 SGD。日志 43 §8 复盘时发现旧实现正是这样跑的。
    `TrainSpec.shuffle` 默认 False 是为了不改变阶段 B/C/D 已定的指纹，逐票面板脚本自己开。
    """
    if dates is not None:                      # 按日建模：整天打包，天内不打散
        return list(batch_indices(n, spec.batch_size, dates, spec.pack_days))
    if not spec.shuffle:
        return [slice(s, min(s + spec.batch_size, n)) for s in range(0, n, spec.batch_size)]
    perm = rng.permutation(n)
    return [perm[s:s + spec.batch_size] for s in range(0, n, spec.batch_size)]


def fit_model(model: nn.Module, X: np.ndarray, y: np.ndarray, spec: TrainSpec,
              loss_fn, X_val: np.ndarray | None = None,
              y_val: np.ndarray | None = None, verbose: bool = False, *,
              dates: np.ndarray | None = None, val_dates: np.ndarray | None = None,
              grad_norms: list[float] | None = None,
              device: str = "cpu") -> list[float]:
    dev = resolve_device(device)
    model.to(dev)

    # 数据**留在 CPU**，每批再搬上卡（日志 43 §8 基准：bs=512 时 cpu_h2d 与 GPU 常驻
    # 同速，但显存占用从 527 MB 降到 176 MB）。逐票面板 train 有一千万行，
    # float32 常驻显存要 1.5 GB，6 GB 卡上会和 val 抢空间。
    Xa = np.ascontiguousarray(X, dtype=np.float32)
    ya = np.ascontiguousarray(y, dtype=np.float32)
    if ya.ndim == 1:                       # 标量/单标签任务；多组软目标保持 (B, G*C) 形状
        ya = ya.reshape(-1, 1)
    if X_val is not None:
        Xva = np.ascontiguousarray(X_val, dtype=np.float32)
        yva = np.ascontiguousarray(y_val, dtype=np.float32)
        if yva.ndim == 1:
            yva = yva.reshape(-1, 1)

    opt = torch.optim.AdamW(model.parameters(), lr=spec.lr, weight_decay=spec.weight_decay)
    rng = np.random.default_rng(spec.seed)
    history: list[float] = []
    best, bad = float("inf"), 0
    state = None
    n, nv = len(Xa), (0 if X_val is None else len(Xva))
    for ep in range(spec.epochs):
        losses = []
        for idx in _epoch_batches(n, spec, dates, rng):
            xb = torch.from_numpy(Xa[idx]).to(dev, non_blocking=True)
            yb = torch.from_numpy(ya[idx]).to(dev, non_blocking=True)
            want = grad_norms is not None and len(grad_norms) < 100
            loss, gn = train_step(model, xb, yb, opt, loss_fn, spec.grad_clip, spec.amp,
                                  want_norm=want)
            losses.append(loss)
            if want and gn is not None:
                grad_norms.append(float(gn))
        epoch_loss = float(torch.stack(losses).mean())
        history.append(epoch_loss)
        if not np.isfinite(epoch_loss):
            raise RuntimeError(f"epoch {ep+1} 训练损失非有限 ({epoch_loss})，中止以免白跑")
        if X_val is not None:
            model.eval()
            with torch.no_grad():
                vals = []
                for idx in _epoch_batches(nv, spec, val_dates, rng):
                    xb = torch.from_numpy(Xva[idx]).to(dev, non_blocking=True)
                    yb = torch.from_numpy(yva[idx]).to(dev, non_blocking=True)
                    if spec.amp == "bf16":
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            vals.append(loss_fn(model(xb), yb))
                    else:
                        vals.append(loss_fn(model(xb), yb))
                v = float(torch.stack(vals).mean())
            if v < best - 1e-6:
                best, bad = v, 0
                state = {k: t.detach().clone() for k, t in model.state_dict().items()}
            else:
                bad += 1
                if bad >= spec.patience:
                    break
        if verbose:
            print(f"epoch {ep+1:02d} loss={epoch_loss:.5f}")
    if state is not None:
        model.load_state_dict(state)
    model.to(dev)
    model.eval()
    return history


@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray, batch_size: int = 4096,
            device: str | None = None) -> np.ndarray:
    """device=None 时沿用模型当前所在设备。"""
    dev = next(model.parameters()).device if device is None else resolve_device(device)
    model.to(dev)
    model.eval()
    Xt = torch.tensor(np.asarray(X, dtype=np.float32), device=dev)
    parts = []
    for idx in batch_indices(len(Xt), batch_size):
        parts.append(model(Xt[idx]).detach().cpu().numpy())
    out = np.concatenate(parts)
    return out[:, 0] if out.shape[1] == 1 else out
