"""坍缩归因：把 ListNet 换成对 pct_rank 的均匀 MSE，看能否拿到线性对照的全局 IC。

臂：mse-path0（纯均匀排序）、listnet-path0（ListNet 关路径）、mse-path02（均匀排序 + 原路径权重 0.2）。
判定见执行计划 §18/§19；本脚本不写现役模型、不读 OOS。
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np, pandas as pd, torch
import torch.nn.functional as F

from scripts.experiments.return_path_joint import configure_cuda, optimizer
from scripts.experiments.return_path_joint_data import (aligned_paths, feature_columns, load_window,
    make_targets, DeviceWindow, fit_norms, Targets)
from scripts.experiments.return_path_joint_model import new_model, listnet_loss
from scripts.experiments.return_path_joint_protocol import DEV, SEEDS, TRAIN, PATH_UNIT
from scripts.experiments.return_path_joint_residual import (
    DEST, MIN_GAIN, PATH_W, PATIENCE, SPLIT, WIDTH, boot, exposure, ic_daily, load_exposure, score_dev)
from core.eval.weighted_ic import alpha_for_width, daily_weighted_ic
from core.eval import tilt as tl

ALL_ARMS = ("mse-path0", "listnet-path0", "mse-path02")
PATH_W02 = 0.2
MAX_EPOCHS, DEADLINE_S = 45, 900
T0 = time.perf_counter()

def log(m): print(f"[{time.perf_counter()-T0:6.1f}s] {m}", flush=True)

def pack(raw, truth):
    term = np.isfinite(truth[:, -1])
    pct = pd.Series(np.where(term, truth[:, -1], np.nan)).groupby(raw.keys["date"]).rank(pct=True).to_numpy()
    q = np.where(term, np.exp(10 * (pct - 1.0)), 0).astype(np.float32)
    mask = np.isfinite(truth)
    steps = []
    for i, sl in enumerate(raw.parts):
        if int(term[sl].sum()): q[sl] /= q[sl].sum()
        if mask[sl].any(): steps.append(i)
    return {"q": q, "target": (10 * (pct - 0.5)).astype(np.float32), "term": term,
            "y": np.where(mask, truth / PATH_UNIT, 0).astype(np.float32), "mask": mask, "steps": steps}

def step(model, opt, dat, tg, i, arm):
    sl = dat.raw.parts[i]
    opt.zero_grad(set_to_none=True)
    score, path = model(*dat.inputs(i, "joint"))
    term = torch.as_tensor(tg["term"][sl], device=score.device)
    if arm.startswith("mse"):
        if term.any():
            rank = F.mse_loss(score[term], torch.as_tensor(tg["target"][sl], device=score.device)[term])
        else:
            rank = score.sum() * 0.0
    else:
        rank = listnet_loss(score, torch.as_tensor(tg["q"][sl], device=score.device))
    total = rank
    pw = PATH_W02 if arm.endswith("02") else 0.0
    if pw:
        m = torch.as_tensor(tg["mask"][sl], device=score.device)
        y = torch.as_tensor(tg["y"][sl], device=score.device)
        cnt = m.sum(dim=0)
        per = (F.smooth_l1_loss(path, y, reduction="none", beta=1.0) * m).sum(dim=0)
        curve = (per / cnt.clamp_min(1)).sum() / (cnt > 0).sum().clamp_min(1)
        total = total + pw * curve
    total.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
    opt.step()

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arms", nargs="*", default=["mse-path02"], choices=ALL_ARMS)
    ap.add_argument("--out", default="uniform_rank_path.json")
    ap.add_argument("--path-w", type=float, default=None, help="覆盖路径权重（E3 扫描）")
    ap.add_argument("--save-weights", action="store_true", help="保存 best state_dict 供路径诊断")
    args = ap.parse_args()
    arms = tuple(args.arms)
    if args.path_w is not None:
        global PATH_W02
        PATH_W02 = args.path_w
    deadline = T0 + DEADLINE_S
    device, hw = configure_cuda(); cols = feature_columns()
    raw, _, bars = load_window(TRAIN, cols); truth = aligned_paths(raw, bars, TRAIN)
    base = make_targets(raw, truth); dates = raw.dates
    fit_idx = [i for i in base.steps if dates[i] < SPLIT]
    val_idx = [i for i in range(len(dates)) if dates[i] >= SPLIT and base.mask[raw.parts[i], -1].any()]
    mask = base.mask.copy()
    for i in range(len(dates)):
        if dates[i] >= SPLIT: mask[raw.parts[i]] = False
    norms = fit_norms(raw, Targets(base.q, base.y, mask, fit_idx))
    dat = DeviceWindow(raw, norms, device)
    tg = pack(raw, truth)
    report = {"protocol": "uniform_rank_diagnostic", "split": SPLIT, "arms": list(arms),
              "seeds": list(SEEDS), "runs": {}, "dev": {}, "hardware": hw,
              "path_weight": {a: (PATH_W02 if a.endswith("02") else 0.0) for a in arms}}
    for arm in arms:
        for seed in SEEDS:
            torch.manual_seed(seed)
            model = new_model("joint", seed).to(device); opt = optimizer(model)
            rng = np.random.default_rng(seed)
            best, best_ic, best_ep, stale, curve = None, -9.0, -1, 0, []
            for ep in range(MAX_EPOCHS):
                if time.perf_counter() > deadline: log("硬停"); break
                model.train()
                for j in rng.permutation(fit_idx): step(model, opt, dat, tg, j, arm)
                model.eval(); sc, ys, ds = [], [], []
                with torch.inference_mode():
                    for i in val_idx:
                        sl = raw.parts[i]; keep = base.mask[sl, -1]
                        if not keep.any(): continue
                        s = model(*dat.inputs(i, "joint"))[0]
                        k = int(keep.sum()); sc.append(s.cpu().numpy()[keep]); ys.append(truth[sl,-1][keep])
                        ds.append(np.full(k, dates[i]))
                vic = float(np.nanmean(ic_daily(np.concatenate(ds), np.concatenate(sc), np.concatenate(ys)))) if sc else -9.0
                curve.append(round(vic, 5))
                if vic > best_ic + MIN_GAIN:
                    best = {k: v.detach().clone() for k,v in model.state_dict().items()}
                    best_ic, best_ep, stale = vic, ep+1, 0
                else: stale += 1
                log(f"  {arm} s{seed} ep{ep+1:02d} val={vic:+.4f} best={best_ic:+.4f}@{best_ep}")
                if stale >= PATIENCE: break
            report["runs"][f"{arm}/s{seed}"] = {"best_epoch": best_ep, "best_val_ic": round(best_ic,5), "curve": curve}
            if best is None: continue
            if args.save_weights and best is not None:
                wp = DEST / f"uniform_{arm.replace('-','_')}_s{seed}_weights.pt"
                if wp.exists(): raise SystemExit(f"拒绝覆盖：{wp}")
                torch.save(best, wp); log(f"  saved {wp.name}")
            model.load_state_dict(best); dev = {}
            for w in DEV:
                r2, _, b2 = load_window(w, cols); d2 = DeviceWindow(r2, norms, device); y2 = aligned_paths(r2, b2, w)
                s2 = score_dev(model, d2, "joint")
                sc = pd.DataFrame({"date": r2.keys["date"].to_numpy(), "code": r2.keys["code"].to_numpy(), "score": s2})
                sp = DEST / f"uniform_{arm.replace('-','_')}_s{seed}_{w.name}.parquet"
                if not sp.exists():
                    pd.DataFrame({"date": sc["date"], "code": sc["code"], "score": sc["score"],
                                  "seed": np.int64(seed)}).to_parquet(sp, index=False)
                    log(f"  saved {sp.name}")
                rt = pd.DataFrame({"date": r2.keys["date"].to_numpy(), "code": r2.keys["code"].to_numpy(), "r1": y2[:,0]})
                rt = rt[np.isfinite(rt["r1"])]; n_ref = int(np.median(sc.groupby("date").size()))
                j = sc.merge(rt, on=["date","code"], how="inner")
                wid = daily_weighted_ic(j["date"], j["score"], j["r1"], alpha_for_width(WIDTH, n_ref))
                se = tl.tilt_series(sc, rt, kind="breadth", top_n=5, ladder=tl.LADDER)
                dev[w.name] = {"ic_r7": round(float(np.nanmean(ic_daily(r2.keys["date"], s2, y2[:,-1]))),5),
                    "ic_r1": round(float(np.nanmean(ic_daily(r2.keys["date"], s2, y2[:,0]))),5),
                    "wic_top5": boot(wid["ic"]), "active_top5": boot(se["active"]),
                    "exposure": exposure(r2.keys["date"].to_numpy(), s2, r2.keys["code"].to_numpy(), load_exposure(w))}
                del r2, d2, y2; torch.cuda.empty_cache()
            report["dev"][f"{arm}/s{seed}"] = dev
            log(f"  {arm} s{seed} " + " | ".join(f"{k}: r7={v['ic_r7']:+.3f} wic={v['wic_top5']['mean']:+.4f}" for k,v in dev.items()))
        torch.cuda.empty_cache()
    path = DEST / args.out
    if path.exists(): raise SystemExit(f"拒绝覆盖：{path}")
    text = json.dumps(report, ensure_ascii=False, indent=2); path.write_text(text+"\n", encoding="utf-8")
    print(text); return 0

if __name__ == "__main__":
    raise SystemExit(main())
