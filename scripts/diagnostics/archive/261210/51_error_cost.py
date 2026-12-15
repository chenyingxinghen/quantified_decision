"""误判 vs 漏判的代价不对称（回答「正样本该不该加权」的前提问题）。

## 为什么先测这个

「要不要给正样本加权 / 要不要压薄底薪」的答案取决于**两类错误哪个代价大**，
而这在股票上不能靠先验拍定：

    误判（FP）  模型说「这里见底」，实际不是 → 买在一个不是底的位置
    漏判（FN）  真的见底了，模型没提名     → 错过

若 FP 的超额收益明显为负、FN 明显为正，则应当**偏保守**（加权压 recall 是错的）；
若 FP 的超额收益中性甚至为正，则「多提名」几乎无成本，应当**偏激进**。

## 两个视角，不能混

    A 决策视角  **模型提名的那些位置**，命中(TP) vs 未命中(FP) 的 fwd20
                → 「照模型做，指错了亏多少」
    B 覆盖视角  **真值事件的那些日子**，被覆盖(TP) vs 未被覆盖(FN) 的 fwd20
                → 「漏掉的会不会更赚钱」

两者都报，因为含义不同：A 是盈亏，B 是机会成本。
TP 会同时出现在两个视角里（同一个事件），这是有意的。

## 必须扣市场

`03` §14.8.1 已证事件在时间上极度聚簇且与大盘同步（U 扎堆日市场 −1.90%）。
不扣市场，「底部之后涨」可能只是「大盘反弹」。同时报原始与超额（减横截面中位 fwd20）。

## 显著性

按**票**聚类：同票 fwd20 在相邻日高度重叠，行级 p 值虚高。用票内均值 + 符号翻转置换。

用法：
    python scripts/diagnostics/51_error_cost.py
    python scripts/diagnostics/51_error_cost.py --seed-dir artifacts/models/stage_keypoint/<dir>
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import labels as lb  # noqa: E402
from config import pipeline as cfg  # noqa: E402

m49 = import_module("scripts.diagnostics.49_event_accuracy")
load_pred, load_truth = m49.load_pred, m49.load_truth
nms_pick, nearest_dists, budget_k = m49.nms_pick, m49.nearest_dists, m49.budget_k

ART = cfg.ROOT / "artifacts" / "models" / "stage_keypoint"
KP = cfg.LABELS_DIR / "keypoint"
OUT = cfg.META_DIR / "stage_keypoint_error_cost.json"
H = 20                       # 前瞻窗口（交易日）
TOL = 5                      # 命中容差（与门禁一致）
NMS = 5
MIN_AMBIG = 5                # 距真值 5~NMS 之外算「FP」；5~10 日算灰区，单列


# ---------------------------------------------------------------- 收益

def forward_return(start: str, end: str, h: int = H) -> pd.DataFrame:
    """个股 fwd_h 收益 + 同期横截面中位（市场）→ 超额。

    `fwd = close[t+h]/close[t] - 1`，按 code 分组 shift；末尾 h 天自然缺失（右删失），
    不做任何填充——填充会把「不知道」变成「0 收益」，直接污染 FN 那一侧。
    """
    parts = []
    for y in range(int(start[:4]), int(end[:4]) + 1):
        p = cfg.CLEAN_DIR / f"daily_{y}.parquet"
        if p.exists():
            parts.append(pd.read_parquet(p, columns=["code", "date", "close"]))
    if not parts:
        raise SystemExit(f"clean 缺失: {cfg.CLEAN_DIR}")
    d = pd.concat(parts, ignore_index=True)
    d = d.drop_duplicates(["code", "date"], keep="last").sort_values(["code", "date"])
    g = d.groupby("code")["close"]
    d["fwd"] = g.shift(-h) / d["close"] - 1.0
    # 极端值（退市/重组/数据错）截断到 ±200%，避免单点主导均值
    d.loc[d["fwd"].abs() > 2.0, "fwd"] = np.nan
    d = d[(d["date"] >= start) & (d["date"] <= end)]
    mkt = d.groupby("date")["fwd"].median()
    d["mkt"] = d["date"].map(mkt)
    d["excess"] = d["fwd"] - d["mkt"]
    return d[["code", "date", "fwd", "mkt", "excess"]]


# ---------------------------------------------------------------- 显著性

def clustered_diff(df: pd.DataFrame, col: str, mask_a, mask_b,
                   n_boot: int = 2000, seed: int = 0) -> dict:
    """按票聚类的两组均值差 + 符号翻转置换 p 值（与 47 的 clustered_diff 同构）。"""
    a = df.loc[mask_a, ["code", col]].dropna()
    b = df.loc[mask_b, ["code", col]].dropna()
    if a.empty or b.empty:
        return {"n_a": 0, "n_b": 0}
    ga = a.groupby("code")[col].mean()
    gb = b.groupby("code")[col].mean()
    common = ga.index.intersection(gb.index)
    if len(common) < 10:
        return {"n_a": int(len(a)), "n_b": int(len(b)), "n_stocks": int(len(common))}
    d = (ga.loc[common] - gb.loc[common]).to_numpy(dtype=float)
    obs = float(d.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_boot, len(d)))
    null = (signs * d).mean(axis=1)
    p = float((np.abs(null) >= abs(obs)).mean())
    return {
        "n_a": int(len(a)), "n_b": int(len(b)), "n_stocks": int(len(common)),
        "mean_a": round(float(a[col].mean()), 5),
        "mean_b": round(float(b[col].mean()), 5),
        "mean_a_per_stock": round(float(ga.mean()), 5),
        "mean_b_per_stock": round(float(gb.mean()), 5),
        "diff_per_stock": round(obs, 5),
        "p": round(p, 4),
        "p_naive_row_level": None,
    }


# ---------------------------------------------------------------- 主流程

def one_scale(df: pd.DataFrame, scale: str) -> dict:
    """票内 α=1.0 提名，切出 TP / FP / FN，比较 fwd 与 excess。

    位置 → 收益的取法：`df` 已按 (code, date) 排序，故每票的行内序号（`_pos`）唯一
    标识一行。提名返回的正是行内序号，直接 merge 即可，不必回查全局 index。
    """
    cu = f"c{scale}"
    out: dict = {}
    for cls, name in ((1, "U"), (2, "D")):
        col = f"p{scale}_{name}"
        rec_pred, rec_true = [], []
        for code, g in df.groupby("code", sort=False):
            lab = g[cu].to_numpy()
            t_idx = np.flatnonzero(lab == cls)
            if len(t_idx) == 0:
                continue
            score = g[col].to_numpy(dtype=np.float64)
            p_idx = nms_pick(score, budget_k(len(g), 1.0, len(t_idx)))
            if len(p_idx) == 0:
                continue
            d_pred = np.abs(nearest_dists(p_idx, t_idx))   # A 视角：提名到最近真值
            d_true = np.abs(nearest_dists(t_idx, p_idx))   # B 视角：真值到最近提名
            rec_pred.append(pd.DataFrame({
                "code": code, "_pos": p_idx,
                "kind": np.where(d_pred <= TOL, "TP",
                                 np.where(d_pred <= 2 * TOL, "FP_near", "FP_far")),
            }))
            rec_true.append(pd.DataFrame({
                "code": code, "_pos": t_idx,
                "kind": np.where(d_true <= TOL, "covered", "missed"),
            }))
        if not rec_pred:
            continue
        want = ["code", "_pos", "fwd", "excess"]
        P = pd.concat(rec_pred, ignore_index=True).merge(df[want], on=["code", "_pos"],
                                                        how="left")
        T = pd.concat(rec_true, ignore_index=True).merge(df[want], on=["code", "_pos"],
                                                        how="left")

        def agg(D):
            return {k: {"n": int(len(g)),
                        "fwd_mean": round(float(g["fwd"].mean()), 5),
                        "excess_mean": round(float(g["excess"].mean()), 5),
                        "excess_median": round(float(g["excess"].median()), 5),
                        "excess_winrate": round(float((g["excess"] > 0).mean()), 4)}
                    for k, g in D.dropna(subset=["excess"]).groupby("kind")}

        out[name] = {
            "A_decision_view": agg(P),
            "B_coverage_view": agg(T),
            # 误判的代价：TP − FP（超额，按票聚类）
            "cost_of_FP": clustered_diff(P, "excess", P["kind"] == "TP",
                                         P["kind"].str.startswith("FP")),
            # 漏判的代价：missed − covered。**正值 = 漏掉的更赚 = 漏判很贵**
            "cost_of_FN": clustered_diff(T, "excess", T["kind"] == "missed",
                                         T["kind"] == "covered"),
        }
    return out


def eval_seed(d: Path) -> dict:
    print(f"\n[artifact] {d.name}")
    pred = load_pred(d)
    truth = load_truth()
    df = pred.merge(truth, on=["code", "date"], how="left")
    del pred, truth
    df = df.sort_values(["code", "date"]).reset_index(drop=True)
    d0, d1 = str(df.date.min())[:10], str(df.date.max())[:10]
    print(f"  {len(df):,} 行 / {df.code.nunique()} 票 / {d0}~{d1}")

    print(f"  [fwd] 取 {d0}~{d1} 的 fwd{H}")
    fr = forward_return(d0, d1, H)
    fr["code"] = fr["code"].astype(str)
    df["code"] = df["code"].astype(str)
    df = df.merge(fr, on=["code", "date"], how="left")
    df = df.sort_values(["code", "date"]).reset_index(drop=True)
    # 行内序号：`one_scale` 里 nms_pick 返回的就是这个序
    df["_pos"] = df.groupby("code").cumcount()
    cov = float(df["fwd"].notna().mean())
    print(f"  [fwd] 覆盖率 {cov:.1%}（末尾 {H} 日右删失，正常）")

    rep = {"artifact": d.name, "horizon": H, "tol": TOL, "nms": NMS,
           "fwd_coverage": round(cov, 4),
           "all_rows_excess_mean": round(float(df["excess"].mean()), 5)}
    for s in lb.KEYPOINT_SCALES:
        r = one_scale(df, s)
        rep[s] = r
        print(f"  [{s}] 尺度")
        for nm in ("U", "D"):
            if nm not in r:
                continue
            x = r[nm]
            a = x["A_decision_view"]
            b = x["B_coverage_view"]
            print(f"    {nm} 决策视角（模型指的地方，超额收益）:")
            for k in ("TP", "FP_near", "FP_far"):
                if k in a:
                    print(f"      {k:8s} n={a[k]['n']:>7,}  "
                          f"超额 {a[k]['excess_mean']:+.5f}  胜率 {a[k]['excess_winrate']:.1%}")
            print(f"    {nm} 覆盖视角（真值事件，超额收益）:")
            for k in ("covered", "missed"):
                if k in b:
                    print(f"      {k:8s} n={b[k]['n']:>7,}  "
                          f"超额 {b[k]['excess_mean']:+.5f}  胜率 {b[k]['excess_winrate']:.1%}")
            cf = x["cost_of_FP"]
            cn = x["cost_of_FN"]
            print(f"    误判代价 TP−FP = {cf.get('diff_per_stock')} (p={cf.get('p')})")
            print(f"    漏判代价 (missed−covered) = {cn.get('diff_per_stock')} (p={cn.get('p')})")
    return rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-dir", nargs="*", default=None, dest="seed_dir")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    dirs = ([Path(p) for p in a.seed_dir] if a.seed_dir
            else [m49.latest_dir()])
    out = {"seeds": {}}
    for d in dirs:
        out["seeds"][d.name] = eval_seed(d)
    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[write] {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
