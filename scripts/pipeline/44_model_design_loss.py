"""模型设计 M1：损失函数对照 —— 点式 MSE vs Huber vs LambdaNDCG2@5 vs 混合。

背景（2026-12-04）
------------------
设计文档 §3.2 承诺的损失函数是

    L = (1−α)·Huber(energy_label) + α·LambdaNDCG2@5(energy_label)
        + λ3·CE(stage_label) + λ4·L_mono

但代码里**一个都没实现**：rank head 至今是纯点式 MSELoss（33 号 `_torch_mlp_fit_predict`
的 `task != "stage"` 分支），只有 LGBMRanker 臂间接验证了「排序损失优于点式」。

问题：主判据是 NDCG@5（头部导向），而点式 MSE 优化的是**全池平均**。M0 实测
rank head 的 Top5 事件命中率仅 22.8%（池基线 17.9%）——典型的点式回归症状。

本脚本在**同一个 MLP 架构、同一个训练集、同一组种子**下，只换损失函数，做严格对照：

| 变体 | 损失 | 说明 |
|---|---|---|
| L_mse | MSELoss | 当前实现（基线） |
| L_huber | Huber(δ=0.05) | 设计文档主项，抑制长尾大值主导 |
| L_ndcg | LambdaNDCG2@5 | 设计文档排序项，按每日截面分档 relevance |
| L_hybrid | (1−α)·Huber + α·LambdaNDCG2@5 | 设计文档原式 |
| L_mse_ndcg | MSELoss + β·LambdaNDCG2@5 | 混合对照 |

LambdaNDCG2@5 实现（关键）：
- 训练样本按**每日**分组（同日 = 一个 query），组内按 `energy_label` 分 5 档 relevance
  （0..4），用 gain = 2^rel − 1 的 NDCG@5；
- 删失与非事件行 target=0 → relevance 最低档；
- 每组不足 K 个样本时该组不贡献（LambdaNDCG 需至少 K 个候选才有定义）。

另外加两个对照，用来分离「排序损失」与「容量/正则」两种解释：
- 用 shuffled-label 的 LambdaNDCG（打乱组内 relevance）→ 零假设；
- 用**随机分数**参与合成的对照组。

产物：data/_meta/model_design_loss.json、logs/model_design_loss.md
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("G:/ai_proj/quantified_research")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LOG_NAME = "model_design_loss"

from config import ablation as ab  # noqa: E402
from config import pipeline as cfg  # noqa: E402
from scripts import common  # noqa: E402

TRAIN_YEARS = list(range(2009, 2023))
EVAL_YEARS = [2023, 2024]
HIDDEN = (64, 32)
EPOCHS = 32
BATCH = 8192          # 仅 MSE/Huber 变体使用
# 批构造：按天累积到 ~BATCH 行，天不切分（保证 LambdaNDCG 的 query 完整）
# 且与原实现的随机 8192 行批规模可比。
LR = 1e-3
HUBER_DELTA = 0.05
NDCG_K = 5
ALPHA_GRID = [0.3, 0.5, 0.7]
VARIANTS = ["L_mse", "L_huber", "L_ndcg", "L_hybrid", "L_mse_ndcg"]

LOG = common.get_logger(LOG_NAME, f"{LOG_NAME}.log")


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _relevance(dates: np.ndarray, energy: np.ndarray, n_groups: int) -> np.ndarray:
    """每日截面内 energy_label 分 n_groups 档 → 整数 relevance 0..n_groups-1。

    用 rank(method='first') 后等分箱，保证档位是整数（LambdaRank 的 gain
    需要离散 relevance；连续值会让 gain 失去分档意义）。
    dates 需已排序（同日的行连续）。
    """
    order = np.argsort(dates, kind="stable")
    d = dates[order]
    e = energy[order]
    rel = np.zeros(len(e), dtype=np.float64)
    start = 0
    for i in range(1, len(d) + 1):
        if i == len(d) or d[i] != d[start]:
            seg = e[start:i]
            n = len(seg)
            if n >= n_groups:
                r = pd.Series(seg).rank(method="first").to_numpy()
                rel[start:i] = np.minimum((r - 1) * n_groups // n, n_groups - 1)
            start = i
    out = np.zeros(len(e), dtype=np.float64)
    out[order] = rel
    return out


def _lambda_ndcg_loss(scores: "torch.Tensor", rel: "torch.Tensor",
                       day_ids: "torch.Tensor", k: int = NDCG_K) -> "torch.Tensor":
    """LambdaNDCG@K（可导的 pairwise 形式，LambdaMART 标准）。

    为什么不用「排序后按位取 gain」的形式：topk / argsort 的索引不可导，
    梯度会断（实测 requires_grad=False）。

    本实现：
    - 组 = 一天（batch 按天组织，故 query 完整）；
    - 当前排序由 scores.detach() 得到（只用于算权重，不参与梯度）；
    - 对每对 (i, j)：若 rel_i > rel_j，
        ΔNDCG_ij = |(g_i − g_j) · (d_{p_i} − d_{p_j})| / IDCG
        其中 g = 2^rel − 1，d_p = 1/log2(p+2)，IDCG = 理想 DCG@K；
    - 损失 = Σ softplus(−(s_i − s_j)) · |ΔNDCG_ij|
      梯度经由 s_i − s_j 回传，是标准 LambdaRank 的可导代理。

    组内样本数 < k 时跳过（DCG 无定义）。
    """
    import torch

    scores = scores.reshape(-1)
    rel = rel.reshape(-1)
    d = day_ids.detach().cpu().numpy()
    uniq, inv = np.unique(d, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(len(uniq) + 1))

    total = scores.new_zeros(())
    n_q = 0
    for gi in range(len(uniq)):
        pos = order[bounds[gi]:bounds[gi + 1]]
        n = len(pos)
        if n < k:
            continue
        s = scores[pos]
        r = rel[pos]
        g = torch.pow(2.0, r) - 1.0
        # 当前排序（不导）
        with torch.no_grad():
            perm = torch.argsort(s.detach(), descending=True)
            rank = torch.empty(n, dtype=torch.long, device=s.device)
            rank[perm] = torch.arange(n, device=s.device)
            disc = 1.0 / torch.log2(rank.float() + 2.0)
            gains_desc, _ = torch.sort(g.detach(), descending=True)
            idcg = (gains_desc[:k] * (1.0 / torch.log2(
                torch.arange(min(k, n), device=s.device).float() + 2.0))).sum()
        if float(idcg) <= 0:
            continue
        # pairwise 权重（用 detach 的当前排序与 gain）
        with torch.no_grad():
            gi_ = g.detach()
            dpos = disc.detach()
            # 位置差（i 在 j 之前为正）
            delta_disc = (dpos[:, None] - dpos[None, :]).abs()
            delta_gain = (gi_[:, None] - gi_[None, :])
            w = (delta_gain.abs() * delta_disc) / idcg
            # 只保留 rel_i > rel_j 且 i 排在 j 前 的有向对
            better = (r[:, None] > r[None, :]) & (rank[:, None] < rank[None, :])
            w = w * better.float()
        if float(w.sum()) <= 0:
            continue
        # softplus(-(s_i - s_j))：可导
        diff = s[:, None] - s[None, :]
        sp = torch.nn.functional.softplus(-diff)
        total = total + (w * sp).sum()
        n_q += 1
    if n_q == 0:
        return scores.sum() * 0.0     # 保持可导（值为 0）
    return total / n_q


def _train_variant(m33, tr, va, cols, variant: str, seed: int, alpha: float = 0.5,
                   beta: float = 0.5) -> np.ndarray:
    """在给定损失下训练 MLP 并返回评估池分数。

    批次按**天**组织（DAYS_PER_BATCH 天一批），保证 LambdaNDCG 的 query 完整。
    """
    import torch
    from torch import nn

    torch.manual_seed(seed)
    Xtr = tr[cols].to_numpy(dtype="float32")
    Xe = va[cols].to_numpy(dtype="float32")
    Xtr, Xe = m33._prep(Xtr, Xe)
    y = tr["energy_label"].to_numpy(dtype="float32")
    y = np.where(np.isfinite(y), y, 0.0).astype("float32")

    dates_tr = tr["date"].astype(str).to_numpy()
    # 训练集按日期排序，使同一天的行连续 → 可用 day_id 分组
    srt = np.argsort(dates_tr, kind="stable")
    Xtr = Xtr[srt]
    y = y[srt]
    dates_tr = dates_tr[srt]
    uniq_dates, day_id = np.unique(dates_tr, return_inverse=True)
    day_id = day_id.astype(np.int64)

    rel_full = _relevance(dates_tr, y, 5)
    if variant == "L_ndcg_shuffled":
        rng = np.random.default_rng(seed)
        rel_full = rng.permutation(rel_full)

    layers = []
    d = Xtr.shape[1]
    for h in HIDDEN:
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    layers += [nn.Linear(d, 1)]
    model = nn.Sequential(*layers)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    mse = nn.MSELoss()
    huber = nn.HuberLoss(delta=HUBER_DELTA)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)

    Xt = torch.from_numpy(np.ascontiguousarray(Xtr)).to(dev)
    yt = torch.from_numpy(y).view(-1, 1).to(dev)
    rt = torch.from_numpy(rel_full.astype("float32")).to(dev)
    dt = torch.from_numpy(day_id).to(dev)

    # 每日行区间
    bounds = np.searchsorted(day_id, np.arange(len(uniq_dates) + 1))

    # 按天累积成块：块内天完整（LambdaNDCG 的 query 不可拆），
    # 块行数接近 BATCH（与原实现的随机 8192 行批可比）。
    # 训练时对**天的顺序**做随机置换，但同一天的行必须相邻，
    # 因此按天的原始连续区间取（不跨天拆）。
    def _day_blocks(day_order: np.ndarray) -> list[np.ndarray]:
        blocks = []
        cur = []
        n_rows = 0
        for d0 in day_order:
            n0 = bounds[d0 + 1] - bounds[d0]
            if cur and n_rows + n0 > BATCH:
                blocks.append(np.concatenate(cur))
                cur = []
                n_rows = 0
            cur.append(np.arange(bounds[d0], bounds[d0 + 1]))
            n_rows += n0
        if cur:
            blocks.append(np.concatenate(cur))
        return blocks

    n_days = len(uniq_dates)
    for ep in range(EPOCHS):
        # 每天的块内行区间固定（天连续），但**天与天之间**的分组顺序随机，
        # 以免模型学到时间顺序。
        perm = np.random.default_rng(seed * 1000 + ep).permutation(n_days)
        model.train()
        for idx in _day_blocks(perm):
            idx_t = torch.from_numpy(idx).to(dev)
            opt.zero_grad()
            pred = model(Xt[idx_t])
            if variant == "L_mse":
                loss = mse(pred, yt[idx_t])
            elif variant == "L_huber":
                loss = huber(pred, yt[idx_t])
            elif variant in ("L_ndcg", "L_ndcg_shuffled"):
                loss = _lambda_ndcg_loss(pred, rt[idx_t], dt[idx_t])
            elif variant == "L_hybrid":
                loss = (1 - alpha) * huber(pred, yt[idx_t]) \
                    + alpha * _lambda_ndcg_loss(pred, rt[idx_t], dt[idx_t])
            elif variant == "L_mse_ndcg":
                loss = (1 - beta) * mse(pred, yt[idx_t]) \
                    + beta * _lambda_ndcg_loss(pred, rt[idx_t], dt[idx_t])
            else:
                raise ValueError(variant)
            loss.backward()
            opt.step()

    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(Xe), 200000):
            xb = torch.from_numpy(np.ascontiguousarray(Xe[i:i + 200000])).to(dev)
            out.append(model(xb).cpu().numpy())
    return np.concatenate(out).ravel()


def _diag(m33, va: pd.DataFrame, score: np.ndarray) -> dict:
    d = va.copy()
    d["_s"] = np.asarray(score, dtype="float64")
    hit, rets, holds = [], [], []
    for _, g in d.groupby("date", sort=False):
        top = g.nlargest(5, "_s")
        ev = top[top["can_enter"] == 1]
        hit.append(len(ev) / len(top))
        if len(ev):
            rets.append(float(ev["event_return"].mean()))
            holds.append(float(ev["hold_days"].mean()))
    nd = m33.evaluate(pd.Series(np.asarray(score, dtype="float32")),
                      va[ab.EVAL_TARGET], va["date"])
    return {
        "event_hit_rate": round(float(np.mean(hit)), 4) if hit else None,
        "mean_event_return": round(float(np.mean(rets)), 5) if rets else None,
        "mean_hold_days": round(float(np.mean(holds)), 3) if holds else None,
        "ndcg@5": nd["ndcg@5"]["mean"],
        "rank_ic": nd["rank_ic"]["mean"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="*", type=int, default=list(ab.SEEDS))
    ap.add_argument("--variants", nargs="*", default=VARIANTS)
    args = ap.parse_args()

    m33 = _load("a33", "scripts/pipeline/33_stage1_v2.py")
    gc = m33.group_columns()
    cols = sum((gc[g] for g in ab.GROUPS), [])
    t0 = time.time()
    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "purpose": "损失函数对照：点式 MSE vs Huber vs LambdaNDCG2@5（设计文档 §3.2 落地）",
        "protocol": {
            "arch": f"MLP hidden={HIDDEN} epochs={EPOCHS} batch={BATCH} lr={LR}",
            "huber_delta": HUBER_DELTA, "ndcg_k": NDCG_K,
            "alpha_grid": ALPHA_GRID, "seeds": args.seeds,
            "train_years": [TRAIN_YEARS[0], TRAIN_YEARS[-1]],
            "eval_years": EVAL_YEARS, "cols": len(cols),
            "note": "同一架构、同一训练集、同一 seed，只换损失函数；"
                    "训练用全池（rank head 原口径：仅事件样本，此处保持一致以便与 33 号对照）。",
        },
        "cells": [],
    }

    for seed in args.seeds:
        tr = m33.load_panel(TRAIN_YEARS, cols, sample=True, seed=seed,
                            split_end=ab.SPLIT["train_end"], pool="rank")
        va = m33.load_panel(EVAL_YEARS, cols, sample=False, seed=seed,
                            split_end=ab.SPLIT["val_end"], pool="all")
        if len(tr) == 0 or len(va) == 0:
            continue
        for v in args.variants:
            alphas = [0.5]
            if v == "L_hybrid":
                alphas = ALPHA_GRID
            if v == "L_mse_ndcg":
                alphas = [0.5]
            for a in alphas:
                p = _train_variant(m33, tr, va, cols, v, seed, alpha=a, beta=a)
                key = v if v not in ("L_hybrid", "L_mse_ndcg") else f"{v}_a{a}"
                met = _diag(m33, va, p)
                out["cells"].append({"seed": seed, "variant": key, **met})
                LOG.info("seed=%d %-16s 命中=%.3f 收益=%s ndcg=%.4f ic=%.4f",
                         seed, key, met["event_hit_rate"], met["mean_event_return"],
                         met["ndcg@5"], met["rank_ic"])

    out["seconds"] = round(time.time() - t0, 1)
    (cfg.META_DIR / "model_design_loss.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    _report(out)
    print(json.dumps({"cells": len(out["cells"]), "seconds": out["seconds"]}, ensure_ascii=False))
    return 0


def _report(out: dict) -> None:
    cells = out["cells"]
    variants = sorted({c["variant"] for c in cells})

    def agg(v, f):
        vals = [c[f] for c in cells if c["variant"] == v and c.get(f) is not None]
        return (round(float(np.median(vals)), 4),
                round(float(min(vals)), 4), round(float(max(vals)), 4)) if vals else None

    L = ["# 模型设计 M1：损失函数对照", "",
         f"生成时间：{out['generated_at']}　耗时：{out['seconds']}s",
         f"架构：{out['protocol']['arch']}　Huber δ={out['protocol']['huber_delta']}",
         f"种子：{out['protocol']['seeds']}", "",
         "## 结果（跨种子中位，min~max）", "",
         "| 损失 | Top5事件命中率 | 选中事件均收益 | 平均持有日 | NDCG@5 | rank IC |",
         "|---|---:|---:|---:|---:|---:|"]
    for v in variants:
        h = agg(v, "event_hit_rate")
        r = agg(v, "mean_event_return")
        hd = agg(v, "mean_hold_days")
        nd = agg(v, "ndcg@5")
        ic = agg(v, "rank_ic")
        if not h:
            continue
        L.append(f"| {v} | {h[0]:.4f} ({h[1]:.4f}~{h[2]:.4f}) | {r[0]:.4f} | {hd[0]:.2f} | "
                 f"{nd[0]:.4f} | {ic[0]:.4f} |")

    base = agg("L_mse", "ndcg@5")
    L += ["", "## 相对 L_mse（点式 MSE，当前实现）的增量", "",
          "| 损失 | ΔNDCG@5 | Δ命中率 |", "|---|---:|---:|"]
    if base:
        for v in variants:
            nd = agg(v, "ndcg@5")
            h = agg(v, "event_hit_rate")
            if not nd or v == "L_mse":
                continue
            L.append(f"| {v} | {nd[0]-base[0]:+.4f} | {h[0]-agg('L_mse','event_hit_rate')[0]:+.4f} |")

    (cfg.LOGS_DIR / "model_design_loss.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
