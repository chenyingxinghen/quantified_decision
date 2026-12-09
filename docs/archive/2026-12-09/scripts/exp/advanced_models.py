"""先进表格/排序模型对照（同一 64 列、同一事件池、同一事件收益尺）。

候选（调研见日志 41 §4.7）：
  1. lgbm_reg     LGBM 回归（当前基线，目标 energy_raw）
  2. lgbm_rank    LGBM lambdarank（ListNet 式组内排序，按日分组、日内 5 档相关度）
  3. mlp          单 MLP（64-256-256-1）
  4. tabm         BatchEnsemble 的 MLP 集成（共享权重 + 每成员 rank-1 缩放，TabM 思路）
评价：事件收益尺（Top5 / 成本 0.0021 / 超额 / 命中 / 平均持有）+ NDCG@5 + IC。

用法：QUANTIFIED_DATA_DIR=... python scripts/exp/advanced_models.py --val full
"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np, pandas as pd
import torch
from torch import nn
from config import pipeline as cfg
from core.data.panels import RANK_EXTRA_COLS, load_event_fields, load_rank_panel, rank_pool_columns
from core.models import NormStats
from core.eval.holding import event_hold_metrics
from scripts.models.common import date_masks, feature_selection, write_report
from scripts.exp.feature_screening import eval_val

ap = argparse.ArgumentParser()
ap.add_argument("--val", default="full", choices=["full", "small"])
ap.add_argument("--epochs", type=int, default=24)
ap.add_argument("--device", default="cuda")
ap.add_argument("--seeds", nargs="*", type=int, default=[7, 27])
ap.add_argument("--train-rows", type=int, default=0, help="0=全量；>0 时按天等间隔抽样（四模型同口径）")
args = ap.parse_args()

t0 = time.time()
base = rank_pool_columns()
panel = load_rank_panel(range(2009, 2025), feature_cols=base, only_events=True, extra_cols=RANK_EXTRA_COLS)
feat = [c for c in (feature_selection("rank").get("features") or base + RANK_EXTRA_COLS) if c in panel.columns]
panel = panel.merge(load_event_fields(range(2009, 2025)), on=["date", "code"], how="left")
panel = panel[np.isfinite(panel["energy_raw"])].reset_index(drop=True)
m = date_masks(panel["date"]); df = panel[m["train"] | m["val"]].reset_index(drop=True)
mk = date_masks(df["date"]); tr, va = mk["train"], mk["val"]
if args.val == "small":
    rng = np.random.default_rng(7)
    days = np.sort(df.loc[va, "date"].unique())
    keep = set(rng.choice(days, size=max(20, len(days) // 3), replace=False))
    va = va & df["date"].isin(keep).to_numpy()
if args.train_rows:
    days = np.sort(df.loc[tr, "date"].unique())
    rng = np.random.default_rng(7)
    keep = set(rng.choice(days, size=max(50, min(len(days), args.train_rows // 600)), replace=False))
    tr = tr & df["date"].isin(keep).to_numpy()
    print(f"train subsampled: {int(tr.sum())} rows / {len(keep)} days", flush=True)
norm = NormStats.fit(df.loc[tr, feat].to_numpy(float))
Xtr = norm.transform(df.loc[tr, feat].to_numpy(float)); Xva = norm.transform(df.loc[va, feat].to_numpy(float))
y_raw = df.loc[tr, "energy_raw"].to_numpy(float); y_va = df.loc[va, "energy_raw"].to_numpy(float)
dtr = df.loc[tr, "date"].astype(str).to_numpy(); dva = df.loc[va, "date"].astype(str).to_numpy()
va_df = df.loc[va].reset_index(drop=True)
Y = y_raw / 0.05          # 与损失归一尺度一致

# 日内相关度（lambdarank 用）
rel = pd.Series(y_raw).groupby(pd.Series(dtr)).rank(pct=True)
rel_int = np.minimum((rel.to_numpy() * 5).astype(int), 4).clip(0)
order = np.argsort(dtr, kind="stable")
groups = np.unique(dtr[order], return_counts=True)[1]

res = {}
def report(name, pred):
    ev = event_hold_metrics(va_df, pred)
    met = eval_val(dva, pred, y_va)
    res[name] = {**{f"event_{k}": v for k, v in ev.items()}, "ndcg": met["ndcg5"], "ic": met["ic"]}
    print(f"{name:12s} net={ev['net_per_trade']:+.5f} excess={ev['excess_vs_universe']:+.5f} "
          f"hit={ev['hit_rate']:.3f} hold={ev['avg_hold_days']:.1f}d NDCG={met['ndcg5']:.4f} IC={met['ic']:.4f}", flush=True)

# 1) LGBM 回归
import lightgbm as lgb
p = {"objective": "regression", "learning_rate": 0.03, "num_leaves": 15, "min_data_in_leaf": 200,
     "feature_fraction": 0.6, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
     "verbose": -1, "num_threads": 0, "seed": 7}
report("lgbm_reg", lgb.train(p, lgb.Dataset(Xtr, label=y_raw), 300).predict(Xva))

# 2) LGBM lambdarank（按日分组，日内 5 档相关度）
Xs, ys, rs = Xtr[order], Y[order], rel_int[order]
p2 = {**p, "objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [5], "lambdarank_truncation_level": 30}
report("lgbm_rank", lgb.train(p2, lgb.Dataset(Xs, label=rs, group=groups), 300).predict(Xva))

# 3/4) MLP 与 TabM（BatchEnsemble）
class MLP(nn.Module):
    def __init__(self, f, h=256):
        super().__init__(); self.net = nn.Sequential(nn.Linear(f, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 1))
    def forward(self, x): return self.net(x).squeeze(-1)

class TabM(nn.Module):
    """BatchEnsemble：共享权重，每个成员用 rank-1 缩放 (r,s) 产生差异。"""
    def __init__(self, f, h=256, k=8):
        super().__init__(); self.k = k
        self.W1 = nn.Linear(f, h); self.r1 = nn.Parameter(torch.ones(k, f)); self.s1 = nn.Parameter(torch.ones(k, h))
        self.W2 = nn.Linear(h, h); self.r2 = nn.Parameter(torch.ones(k, h)); self.s2 = nn.Parameter(torch.ones(k, h))
        self.W3 = nn.Linear(h, 1)
    def forward(self, x):
        h = x.unsqueeze(1) * self.r1          # (B, k, F)：每成员 rank-1 缩放
        h = self.W1(h) * self.s1              # (B, k, H)
        h = torch.nn.functional.gelu(h)
        h = self.W2(h * self.r2) * self.s2
        h = torch.nn.functional.gelu(h)
        return self.W3(h).squeeze(-1).mean(1)  # (B,)

def train_torch(model, epochs, lr=2e-3, bs=8192, tag=""):
    dev = torch.device(args.device)
    Xt = torch.tensor(Xtr, dtype=torch.float32, device=dev)
    yt = torch.tensor(Y, dtype=torch.float32, device=dev).view(-1)
    Xv = torch.tensor(Xva, dtype=torch.float32, device=dev)
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n = len(Xt)
    for ep in range(epochs):
        model.train(); perm = torch.randperm(n, device=dev)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(Xt[idx]), yt[idx])
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        torch.cuda.empty_cache()
        if ep % 4 == 3:
            model.eval()
            with torch.no_grad():
                yv = torch.tensor(y_va / 0.05, dtype=torch.float32, device=dev)
                tot, cnt = 0.0, 0
                for j in range(0, len(Xv), 16384):
                    xb, yb = Xv[j:j + 16384], yv[j:j + 16384]
                    tot += nn.functional.mse_loss(model(xb), yb).item() * len(xb); cnt += len(xb)
                v = tot / cnt
            print(f"  {tag} ep{ep+1} val_mse={v:.4f}", flush=True)
    model.eval(); out = []
    with torch.no_grad():
        for j in range(0, len(Xv), 65536):
            out.append(model(Xv[j:j + 65536]).cpu().numpy())
    return np.concatenate(out)

torch.manual_seed(7)
report("mlp", train_torch(MLP(len(feat)), args.epochs, tag="mlp"))
torch.manual_seed(7)
report("tabm", train_torch(TabM(len(feat), k=8), args.epochs, tag="tabm"))

write_report("advanced_models", {"features": len(feat), "train": int(tr.sum()), "val": int(va.sum()),
                                 "epochs": args.epochs, "results": res, "seconds": round(time.time() - t0, 1)})
