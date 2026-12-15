"""个股残差路径 + 市场β独立头：只改路径目标与其配套的市场头，其余不动。

排序目标 `q ∝ exp(10·pct_rank(R₇))` 是日内分位，对共同位移不变，所以去掉 M_h
不改变它；污染通道只有绝对收益的路径头。协议见执行计划 §16。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from config import pipeline as cfg
from core.data.panels import rank_pool_columns
from core.eval import tilt as tl
from core.eval.weighted_ic import alpha_for_width, daily_weighted_ic
from core.models import NormStats
from scripts.experiments.return_path_joint import configure_cuda, optimizer
from scripts.experiments.return_path_joint_data import (
    DeviceWindow, aligned_paths, feature_columns, fit_norms, load_window, make_targets,
)
from scripts.experiments.return_path_joint_model import (
    CausalConv, JointRank, historical_readout, masked_mean, new_model,
)
from scripts.experiments.return_path_joint_protocol import ARMS, DEV, OUT, SEEDS, TRAIN, TARGET_SCALE, PATH_UNIT

DEST = Path(OUT).parent / "nn_diagnostics"
SPLIT = "2022-11-01"
MAX_EPOCHS, PATIENCE, MIN_GAIN = 40, 8, 0.002
PATH_W = MKT_W = 0.2
DEADLINE_S = 720
EXPOSURE = ("ret_10_cs", "skip1_mom20_cs", "dist_high20_cs")
WIDTH = 5


class MarketBetaHead(nn.Module):
    """独立的一套 conv，和门控不共享参数：β 的梯度不回传到融合层。"""

    def __init__(self):
        super().__init__()
        self.conv = CausalConv(17)
        self.out = nn.Linear(16, 7)

    def forward(self, market):
        m = self.conv(market.T.unsqueeze(0))
        m = 0.5 * (m[..., -20:].mean(dim=-1) + m.mean(dim=-1))
        return self.out(m).squeeze(0)


class JointRankResidual(JointRank):
    def __init__(self):
        super().__init__()
        self.market_beta = MarketBetaHead()

    def forward(self, rank, stage, industry, member, market):
        r = self.rank(rank)
        h = self.stage["conv"](stage.transpose(1, 2))
        mask = stage[..., -1].unsqueeze(1)
        s = self.stage["out"](torch.cat([masked_mean(h, mask, n) for n in (10, 20, 40)], dim=1))
        s = s * mask.any(dim=-1)
        stock = torch.cat((r, s), dim=1)
        g = industry.shape[0]
        if g:
            indicator = F.one_hot(member, num_classes=g + 1).to(dtype=stock.dtype)[:, :g]
            peer = (indicator.T @ stock) / indicator.sum(dim=0).clamp_min(1).unsqueeze(1)
            i = historical_readout(self.industry["conv"], industry)
            i = self.industry["out"](torch.cat((i, peer), dim=1))
            i = F.pad(i, (0, 0, 0, 1))[member]
        else:
            i = stock.new_zeros((len(stock), 16))
        m = self.market["conv"](market.T.unsqueeze(0))
        m = 0.5 * (m[..., -20:].mean(dim=-1) + m.mean(dim=-1))
        gate = 1 + 0.1 * torch.tanh(self.market["gate"](m))
        score, path = self.heads(self.fusion(torch.cat((stock, i), dim=1) * gate))
        return score, path, self.market_beta(market)


def score_dev(model, dat, arm) -> np.ndarray:
    out = np.empty(len(dat.raw.keys), dtype=np.float32)
    model.eval()
    with torch.inference_mode():
        for i in range(len(dat.raw.parts)):
            s = model(*dat.inputs(i, arm))[0]
            out[dat.raw.parts[i]] = s.cpu().numpy()
    return out


def log(msg: str) -> None:
    print(f"[{time.perf_counter() - T0:7.1f}s] {msg}", flush=True)


def market_path(raw, truth) -> np.ndarray:
    out = np.full((len(raw.parts), truth.shape[1]), np.nan)
    for i, sl in enumerate(raw.parts):
        b = truth[sl]
        cnt = np.isfinite(b).sum(axis=0)
        mean = np.nan_to_num(np.nanmean(b, axis=0)) if b.size else np.zeros(truth.shape[1])
        out[i] = np.where(cnt > 0, mean, np.nan)
    return out


def residual_pack(raw, truth):
    day = np.empty(len(raw.keys), dtype=np.int64)
    for i, sl in enumerate(raw.parts):
        day[sl] = i
    mkt = market_path(raw, truth)
    resid = truth - mkt[day]
    mask = np.isfinite(resid)
    term = mask[:, -1]
    pct = pd.Series(np.where(term, resid[:, -1], np.nan)).groupby(raw.keys["date"]).rank(pct=True).to_numpy()
    q = np.where(term, np.exp(TARGET_SCALE * (pct - 1.0)), 0).astype(np.float32)
    steps = []
    for i, sl in enumerate(raw.parts):
        if int(term[sl].sum()):
            q[sl] /= q[sl].sum()
        if mask[sl].any():
            steps.append(i)
    return {"q": q, "y": np.where(mask, resid / PATH_UNIT, 0).astype(np.float32), "mask": mask,
            "m": np.where(np.isfinite(mkt), mkt / PATH_UNIT, 0).astype(np.float32),
            "m_mask": np.isfinite(mkt), "steps": steps}


def listnet(score, q):
    if not q.any():
        return score.sum() * 0.0
    logits = score.masked_fill(q == 0, -1e9)
    return -(q * F.log_softmax(logits, dim=0)).sum()


def smooth(pred, target, mask):
    if not mask.any():
        return pred.sum() * 0.0
    per = (F.smooth_l1_loss(pred, target, reduction="none", beta=1.0) * mask).sum(dim=0)
    cnt = mask.sum(dim=0).clamp_min(1)
    hit = mask.any(dim=0)
    return (per / cnt).sum() / hit.sum().clamp_min(1)


def train_step(model, opt, dat, tg, i, arm):
    sl = dat.raw.parts[i]
    opt.zero_grad(set_to_none=True)
    out = model(*dat.inputs(i, arm))
    if arm == "A":
        score, path = out
        total = listnet(score, tg["q"][sl]) + PATH_W * smooth(path, tg["y"][sl], tg["mask"][sl])
    else:
        score, path, mkt = out
        mm = torch.as_tensor(tg["m_mask"][i], device=mkt.device)
        mvec = torch.as_tensor(tg["m"][i], device=mkt.device)
        mkt_loss = (F.smooth_l1_loss(mkt, mvec, reduction="none", beta=1.0) * mm).sum() / mm.sum().clamp_min(1)
        total = (listnet(score, tg["q"][sl]) + PATH_W * smooth(path, tg["y"][sl], tg["mask"][sl])
                 + MKT_W * mkt_loss)
    total.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
    opt.step()


def ic_daily(dates, score, y):
    d = pd.DataFrame({"date": dates, "s": score, "y": y})
    d = d[np.isfinite(d["s"]) & np.isfinite(d["y"])]
    out = []
    for _, g in d.groupby("date"):
        if len(g) < 50:
            continue
        a, b = g["s"].rank().to_numpy(), g["y"].rank().to_numpy()
        if a.std() and b.std():
            out.append(float(np.corrcoef(a, b)[0, 1]))
    return np.asarray(out)


def boot(x, block=10, reps=2000, seed=42):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size < block + 2:
        return {"mean": None, "ci95": [None, None], "days": int(x.size)}
    k = int(np.ceil(x.size / block))
    rng = np.random.default_rng(seed)
    st = rng.integers(0, x.size - block + 1, size=(reps, k))
    idx = (st[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :x.size]
    bm = x[idx].mean(1)
    return {"mean": round(float(x.mean()), 5),
            "ci95": [round(float(v), 5) for v in np.percentile(bm, [2.5, 97.5])], "days": int(x.size)}


def exposure(dates, score, codes, feats) -> dict:
    d = pd.DataFrame({"date": np.asarray(dates), "code": np.asarray(codes), "s": score}).merge(
        feats, on=["date", "code"], how="inner")
    out = {}
    for c in EXPOSURE:
        v = []
        for _, g in d.groupby("date"):
            a, b = g["s"].rank(), g[c].rank()
            if a.std() and b.std():
                v.append(float(np.corrcoef(a, b)[0, 1]))
        out[c] = round(float(np.nanmean(v)), 3)
    return out


def main() -> int:
    t0 = time.perf_counter()
    deadline = t0 + DEADLINE_S
    device, hardware = configure_cuda()
    cols = feature_columns()
    raw, _, bars = load_window(TRAIN, cols)
    truth = aligned_paths(raw, bars, TRAIN)
    base = make_targets(raw, truth)
    tg_a = {"q": base.q, "y": base.y, "mask": base.mask, "steps": base.steps,
            "m": np.zeros((1, 7), np.float32), "m_mask": np.zeros((1, 7), bool)}
    tg_b = residual_pack(raw, truth)
    if not np.allclose(tg_a["q"], tg_b["q"], atol=1e-6):
        raise AssertionError("残差化改变了排序目标，与预登记不符")
    dates = raw.dates
    fit_common = [i for i in base.steps if dates[i] < SPLIT]
    val_idx = [i for i in range(len(dates)) if dates[i] >= SPLIT and base.mask[raw.parts[i], -1].any()]
    log(f"fit {len(fit_common)} 日 / val {len(val_idx)} 日；排序目标逐位相同（已校验）")

    mask_a = base.mask.copy()
    for i in range(len(dates)):
        if dates[i] >= SPLIT:
            mask_a[raw.parts[i]] = False
    from scripts.experiments.return_path_joint_data import Targets
    norms = fit_norms(raw, Targets(base.q, base.y, mask_a, fit_common))
    dat = DeviceWindow(raw, norms, device)
    tg_t = {k: torch.as_tensor(v, device=device) if k in ("q", "y", "mask") else v for k, v in tg_a.items()}
    tg_r = {k: (torch.as_tensor(v, device=device) if k in ("q", "y", "mask") else v) for k, v in tg_b.items()}

    report = {"protocol": "residual_path_market_beta", "split": SPLIT, "fit_days": len(fit_common),
              "val_days": len(val_idx), "seeds": list(SEEDS), "runs": {}, "dev": {}, "hardware": hardware}
    for arm in ("A", "B"):
        tg = tg_t if arm == "A" else tg_r
        steps = fit_common
        for seed in SEEDS:
            torch.manual_seed(seed)
            model = (new_model("joint", seed) if arm == "A" else JointRankResidual()).to(device)
            opt = optimizer(model)
            rng = np.random.default_rng(seed)
            best, best_ic, best_ep, stale, curve = None, -9.0, -1, 0, []
            for epoch in range(MAX_EPOCHS):
                if time.perf_counter() > deadline:
                    log("硬停：保存已完成部分")
                    break
                model.train()
                for j in rng.permutation(steps):
                    train_step(model, opt, dat, tg, j, arm)
                model.eval()
                sc, ys, ds = [], [], []
                with torch.inference_mode():
                    for i in val_idx:
                        sl = raw.parts[i]
                        keep = base.mask[sl, -1]
                        if not keep.any():
                            continue
                        s = model(*dat.inputs(i, arm))[0]
                        k = int(keep.sum())
                        sc.append(s.cpu().numpy()[keep])
                        ys.append(truth[sl, -1][keep])
                        ds.append(np.full(k, dates[i]))
                vic = (float(np.nanmean(ic_daily(np.concatenate(ds), np.concatenate(sc),
                                                 np.concatenate(ys)))) if sc else -9.0)
                curve.append(round(vic, 5))
                if vic > best_ic + MIN_GAIN:
                    best = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    best_ic, best_ep, stale = vic, epoch + 1, 0
                else:
                    stale += 1
                log(f"  {arm} s{seed} ep{epoch + 1:02d} valIC={vic:+.4f} best={best_ic:+.4f}@{best_ep}")
                if stale >= PATIENCE:
                    break
            report["runs"][f"{arm}/s{seed}"] = {"best_epoch": best_ep, "best_val_ic": round(best_ic, 5),
                                                "curve": curve}
            if best is None:
                continue
            model.load_state_dict(best)
            dev = {}
            for w in DEV:
                r2, _, b2 = load_window(w, cols)
                d2 = DeviceWindow(r2, norms, device)
                y2 = aligned_paths(r2, b2, w)
                s2 = score_dev(model, d2, "joint")
                sc = pd.DataFrame({"date": r2.keys["date"].to_numpy(), "code": r2.keys["code"].to_numpy(),
                                   "score": s2})
                rets = pd.DataFrame({"date": r2.keys["date"].to_numpy(), "code": r2.keys["code"].to_numpy(),
                                     "r1": y2[:, 0]})
                rets = rets[np.isfinite(rets["r1"])]
                n_ref = int(np.median(sc.groupby("date").size()))
                j = sc.merge(rets, on=["date", "code"], how="inner")
                wid = daily_weighted_ic(j["date"], j["score"], j["r1"], alpha_for_width(WIDTH, n_ref))
                series = tl.tilt_series(sc, rets, kind="breadth", top_n=5, ladder=tl.LADDER)
                feats = load_exposure(w)
                dev[w.name] = {"ic_r7": round(float(np.nanmean(ic_daily(r2.keys["date"], s2, y2[:, -1]))), 5),
                               "ic_r1": round(float(np.nanmean(ic_daily(r2.keys["date"], s2, y2[:, 0]))), 5),
                               "wic_top5": boot(wid["ic"]), "active_top5": boot(series["active"]),
                               "exposure": exposure(r2.keys["date"].to_numpy(), s2,
                                                    r2.keys["code"].to_numpy(), feats)}
                sc.to_parquet(DEST / f"resid_{arm}_s{seed}_{w.start}.parquet", index=False)
                del r2, d2, y2
                torch.cuda.empty_cache()
            report["dev"][f"{arm}/s{seed}"] = dev
            log(f"  {arm} s{seed} dev " + " | ".join(
                f"{k}: exp={v['exposure']} ic={v['ic_r1']:+.3f} wic={v['wic_top5']['mean']:+.4f} "
                f"act={v['active_top5']['mean']:+.4f}" for k, v in dev.items()))
        torch.cuda.empty_cache()
    text = json.dumps(report, ensure_ascii=False, indent=2)
    path = DEST / "residual_path.json"
    if path.exists():
        raise SystemExit(f"拒绝覆盖：{path}")
    path.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def load_exposure(w) -> pd.DataFrame:
    years = sorted({w.start[:4], w.end[:4]})
    parts = []
    for y in years:
        p = cfg.FEATURES_DIR / f"features_{y}.parquet"
        d = pd.read_parquet(p, columns=["date", "code", *EXPOSURE])
        d = d[d["date"].between(w.start, w.end)]
        parts.append(d.astype({"date": str, "code": str}))
    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    T0 = time.perf_counter()
    raise SystemExit(main())
