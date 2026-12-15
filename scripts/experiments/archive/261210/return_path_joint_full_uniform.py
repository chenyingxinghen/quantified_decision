"""E1 全量训练 + 均匀 MSE 排序（目标修正后重做 §14）。

复用 FullBank 与全量分片，只把排序损失从 ListNet 换成对 pct_rank(R7) 的均匀 MSE。
判定见执行计划 §22。不写现役模型、不读 OOS。
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np, pandas as pd, torch
import torch.nn.functional as F

from scripts.experiments.return_path_joint import configure_cuda, optimizer
from scripts.experiments.return_path_joint_data import (aligned_paths, feature_columns, load_window,
    DeviceWindow, fit_norms, make_targets)
from scripts.experiments.return_path_joint_full import (FullBank, full_norms, load_shard, train_axis,
    train_ranges)
from scripts.experiments.return_path_joint_model import new_model
from scripts.experiments.return_path_joint_protocol import DEV, OUT, PATH_UNIT, SEEDS
from scripts.experiments.return_path_joint_residual import MIN_GAIN, PATIENCE, ic_daily, load_exposure, exposure
from core.eval.weighted_ic import alpha_for_width, daily_weighted_ic
from core.eval import tilt as tl

DEST = Path(OUT).parent / "nn_diagnostics"
SPLIT = "2022-11-01"
MAX_EPOCHS, DEADLINE_S = 12, 3600
T0 = time.perf_counter()

def log(m): print(f"[{time.perf_counter()-T0:7.1f}s] {m}", flush=True)

def pack_targets(shards):
    """给每个 shard 的 Targets 追加 uniform target = 10*(pct-0.5)。"""
    for s in shards:
        x, t = s.raw, s.target
        term = t.mask[:, -1]
        pct = pd.Series(np.where(term, t.y[:, -1] * PATH_UNIT, np.nan)).groupby(x.keys["date"].to_numpy()).rank(pct=True).to_numpy()
        s.uniform = (10 * (pct - 0.5)).astype(np.float32)

def step(model, opt, bank, i, uniform, path_w):
    sl = bank.raw.parts[i]
    opt.zero_grad(set_to_none=True)
    score, path = model(*bank.inputs(i, "joint"))
    term = torch.as_tensor(np.isfinite(uniform[sl]), device=score.device)
    if term.any():
        rank = F.mse_loss(score[term], torch.as_tensor(uniform[sl], device=score.device)[term])
    else:
        rank = score.sum() * 0.0
    total = rank
    if path_w:
        m = bank.targets[2][sl]; y = bank.targets[1][sl]
        cnt = m.sum(0)
        per = (F.smooth_l1_loss(path, y, reduction="none", beta=1.0) * m).sum(0)
        curve = (per / cnt.clamp_min(1)).sum() / (cnt > 0).sum().clamp_min(1)
        total = total + path_w * curve
    total.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
    opt.step()

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    ap.add_argument("--path-w", type=float, default=0.2)
    ap.add_argument("--out", default=None)
    ap.add_argument("--save-weights", action="store_true")
    ap.add_argument("--force-epochs", type=int, default=None, help="固定训练轮数，跳过早停评估（已知 best epoch 时用）")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--wd", type=float, default=None)
    args = ap.parse_args()
    deadline = T0 + DEADLINE_S
    device, hw = configure_cuda(); cols, axis = feature_columns(), train_axis()
    shards = []
    for lo, hi in train_ranges(axis):
        shards.append(load_shard(axis, lo, hi, cols))
        log(f"shard {axis[lo][:4]} rows={len(shards[-1].raw.keys):,}")
        if time.perf_counter() > deadline: raise TimeoutError("分片读入越预算")
    norms = full_norms(shards)
    pack_targets(shards)
    uni = np.concatenate([s.uniform for s in shards])
    bank = FullBank(shards, norms, device, deadline)
    del shards; torch.cuda.empty_cache()
    fit_idx = [i for i in bank.steps if bank.raw.dates[i] < SPLIT]
    val_idx = [i for i in bank.rank_steps if bank.raw.dates[i] >= SPLIT]
    log(f"fit {len(fit_idx)} 日 / val {len(val_idx)} 日 / path_w={args.path_w}")
    report = {"protocol": "full_uniform_rank", "split": SPLIT, "fit_days": len(fit_idx),
              "val_days": len(val_idx), "path_weight": args.path_w, "seeds": args.seeds,
              "runs": {}, "dev": {}, "hardware": hw}
    for seed in args.seeds:
        torch.manual_seed(seed)
        model = new_model("joint", seed).to(device)
        if args.lr is not None or args.wd is not None:
            import torch as _torch
            base_lr = 0.001 if args.lr is None else args.lr
            base_wd = 0.0001 if args.wd is None else args.wd
            opt = _torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=base_wd, fused=True)
        else:
            opt = optimizer(model)
        rng = np.random.default_rng(seed)
        best, best_ic, best_ep, stale, curve = None, -9.0, -1, 0, []
        for ep in range(MAX_EPOCHS):
            if time.perf_counter() > deadline: log("硬停"); break
            model.train()
            for j in rng.permutation(fit_idx): step(model, opt, bank, j, uni, args.path_w)
            model.eval(); sc, ys, ds = [], [], []
            with torch.inference_mode():
                for i in val_idx:
                    sl = bank.raw.parts[i]; keep = bank.targets[2][sl, -1].cpu().numpy()
                    if not keep.any(): continue
                    s = model(*bank.inputs(i, "joint"))[0]
                    k = int(keep.sum()); sc.append(s.cpu().numpy()[keep])
                    ys.append(np.where(bank.targets[1][sl, -1].cpu().numpy()[keep], True, True).astype(float)
                              * bank.targets[1][sl, -1].cpu().numpy()[keep] * PATH_UNIT)
                    ds.append(np.full(k, bank.raw.dates[i]))
            vic = float(np.nanmean(ic_daily(np.concatenate(ds), np.concatenate(sc), np.concatenate(ys)))) if sc else -9.0
            curve.append(round(vic, 5))
            if vic > best_ic + MIN_GAIN:
                best = {k: v.detach().clone() for k, v in model.state_dict().items()}
                best_ic, best_ep, stale = vic, ep + 1, 0
            else: stale += 1
            log(f"  s{seed} ep{ep+1:02d} val={vic:+.4f} best={best_ic:+.4f}@{best_ep}")
            if stale >= PATIENCE: break
            if args.force_epochs is not None and ep + 1 >= args.force_epochs: break
        report["runs"][str(seed)] = {"best_epoch": best_ep, "best_val_ic": round(best_ic, 5), "curve": curve}
        if best is None: continue
        if args.save_weights:
            wp = DEST / f"full_uniform_s{seed}_weights.pt"
            if wp.exists(): raise SystemExit(f"拒绝覆盖：{wp}")
            torch.save(best, wp); log(f"  saved {wp.name}")
        model.load_state_dict(best); dev = {}
        for w in DEV:
            raw, _, bars = load_window(w, cols); dat = DeviceWindow(raw, norms, device); truth = aligned_paths(raw, bars, w)
            out = np.empty(len(raw.keys), dtype=np.float32)
            model.eval()
            with torch.inference_mode():
                for i in range(len(raw.parts)):
                    out[raw.parts[i]] = model(*dat.inputs(i, "joint"))[0].cpu().numpy()
            sc = pd.DataFrame({"date": raw.keys["date"].to_numpy(), "code": raw.keys["code"].to_numpy(), "score": out})
            rt = pd.DataFrame({"date": raw.keys["date"].to_numpy(), "code": raw.keys["code"].to_numpy(), "r1": truth[:, 0]})
            rt = rt[np.isfinite(rt["r1"])]; j = sc.merge(rt, on=["date","code"], how="inner")
            n_ref = int(np.median(sc.groupby("date").size()))
            wid = daily_weighted_ic(j["date"], j["score"], j["r1"], alpha_for_width(5, n_ref))
            se = tl.tilt_series(sc, rt, kind="breadth", top_n=20, ladder=tl.LADDER)
            dev[w.name] = {"ic_r7": round(float(np.nanmean(ic_daily(raw.keys["date"], out, truth[:, -1]))), 5),
                           "ic_r1": round(float(np.nanmean(ic_daily(raw.keys["date"], out, truth[:, 0]))), 5),
                           "wic_top5": {"mean": round(float(np.nanmean(wid["ic"])), 5)},
                           "active_top20": {"mean": round(float(np.nanmean(se["active"])), 6)},
                           "exposure": exposure(raw.keys["date"].to_numpy(), out, raw.keys["code"].to_numpy(), load_exposure(w))}
            del raw, dat, truth; torch.cuda.empty_cache()
        report["dev"][str(seed)] = dev
        log(f"  s{seed} dev r7={[v['ic_r7'] for v in dev.values()]}")
        torch.cuda.empty_cache()
    name = args.out or f"full_uniform_s{'-'.join(map(str,args.seeds))}.json"
    path = DEST / name
    if path.exists(): raise SystemExit(f"拒绝覆盖：{path}")
    text = json.dumps(report, ensure_ascii=False, indent=2); path.write_text(text+"\n", encoding="utf-8")
    print(text); return 0

if __name__ == "__main__":
    raise SystemExit(main())
