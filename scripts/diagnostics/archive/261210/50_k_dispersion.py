"""`k` 在股票间的散布诊断（`03` §14.7.4 待决问题 1）。

## 问题

逐日事件占比极不均匀：`cS` 的 U 占比中位 1.27%、最高 67.7%。有天三分之二的票同时「见底」。
需要确认这是**真实的市场级同步下跌**，还是**标定方式造成的机械联动**。

## 机制

阈值 `θ_k = clip(k_k · ATR20/close)`，其中 `ATR20/close` 是**每票自己的**相对波动率，
而 `k_k` 是**全市场共用的一个标量**（S=1.2969 / M=2.2109 / L=3.5516），
由 `33_calibrate_keypoint_scale.py` 用「289 票 pooled gap 中位数 ≈ T」二分得到。

pooled 标定意味着：**每只票自己的枢轴密度并不等于目标 T**。
高波动票在同一 `k` 下 θ 更大、枢轴更稀；低波动票枢轴更密。
若这个偏差很大，那么「某票今天见底」里混入了大量「该票波动率落在分布哪一端」的信息，
且同一 `k` 的放大/缩小会被 `ATR20` 的横截面同步性放大成日历上的扎堆。

## 四项检查

    A. 逐票最优 k 的散布   每票单独二分求 `median_gap = T` 的 k，看分布宽度
    B. 偏差方向            pooled k 下每票实际 gap 中位 vs 目标 T，按波动率分位看
    C. 逐日事件占比 vs 市场收益   扎堆日是不是大盘暴跌日（真实市场效应）
    D. 反事实：逐票 k      用每票自己的 k 重建标签，看扎堆是否消失

A/B 便宜（单票 zigzag），C 中等（读面板），D 贵（重建标签），默认只跑 A/B/C。
`--with-d` 打开 D。

用法：
    python scripts/diagnostics/50_k_dispersion.py
    python scripts/diagnostics/50_k_dispersion.py --stocks 600 --with-d
"""
from __future__ import annotations

import argparse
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
from core.labels.keypoints import saturated_mask, zigzag_pivots  # noqa: E402

_cal = import_module("scripts.pipeline.33_calibrate_keypoint_scale")
_load, _prep, _pivot_gaps = _cal._load, _cal._prep, _cal._pivot_gaps

META = cfg.META_DIR
KP = cfg.LABELS_DIR / "keypoint"
OUT = META / "keypoint_k_dispersion.json"
CALIB = META / "keypoint_scale_calib.json"


# ---------------------------------------------------------------- A. 逐票 k

def per_stock_k(stocks: list[tuple[str, np.ndarray, np.ndarray]],
                target: float, min_span: int, bisect: int = 14) -> dict:
    """每票单独二分求「该票 gap 中位 ≈ target」的 k，返回 {code: k}。

    单票样本少（约 n/T 个 gap），中位可能跳变，所以二分后保留**最接近**的 k，
    并把落空（找不到 3 个以上枢轴）的票单列。
    """
    out: dict[str, float] = {}
    fail: list[str] = []
    for code, nav, base, _d in stocks:
        lo, hi = lb.KEYPOINT_SCALE_K_MIN, lb.KEYPOINT_SCALE_K_MAX
        best_k, best_err = None, np.inf
        for _ in range(bisect):
            mid = 0.5 * (lo + hi)
            gaps, _p = _pivot_gaps(nav, base, mid, lb.KEYPOINT_MIN_AMP, min_span)
            if len(gaps) == 0:
                hi = mid          # 枢轴太少 → 降 k 增密
                continue
            med = float(np.median(gaps))
            err = abs(med - target)
            if err < best_err:
                best_k, best_err = mid, err
            if med > target:
                hi = mid
            else:
                lo = mid
        if best_k is None:
            fail.append(code)
        else:
            out[code] = float(best_k)
    return {"k": out, "fail": fail}


def _spread(v: np.ndarray) -> dict:
    if len(v) == 0:
        return {"n": 0}
    return {
        "n": int(len(v)),
        "min": round(float(np.min(v)), 4),
        "p10": round(float(np.percentile(v, 10)), 4),
        "p25": round(float(np.percentile(v, 25)), 4),
        "median": round(float(np.median(v)), 4),
        "p75": round(float(np.percentile(v, 75)), 4),
        "p90": round(float(np.percentile(v, 90)), 4),
        "max": round(float(np.max(v)), 4),
        # 变异系数：>0.5 说明「一个全局 k」代表不了总体
        "cv": round(float(np.std(v) / np.mean(v)), 4) if np.mean(v) > 0 else None,
        # p90/p10：最松与最紧票的实际反走要求差几倍
        "p90_over_p10": (round(float(np.percentile(v, 90) / np.percentile(v, 10)), 2)
                         if np.percentile(v, 10) > 0 else None),
    }


# ---------------------------------------------------------------- B. 偏差方向

def density_bias(stocks: list[tuple[str, np.ndarray, np.ndarray]],
                 k_fixed: float, target: float, min_span: int) -> dict:
    """固定全局 k 下，每票实际 gap 中位与目标的偏离，按自身波动率分层。

    若「低波动票 gap 明显偏短、高波动票偏长」，说明 pooled k 把波动率的横截面差异
    转成了「谁更容易出事件」，即 `k` 参与了排序——这是机械联动的直接证据。
    """
    rows = []
    for code, nav, base, _d in stocks:
        b = float(np.nanmedian(base)) if np.isfinite(base).any() else np.nan
        gaps, _p = _pivot_gaps(nav, base, k_fixed, lb.KEYPOINT_MIN_AMP, min_span)
        med = float(np.median(gaps)) if len(gaps) else np.nan
        rows.append({"code": code, "base_med": b, "gap_med": med,
                     "n_gaps": len(gaps), "n_days": len(nav)})
    d = pd.DataFrame(rows).dropna()
    if d.empty:
        return {}
    d["ratio"] = d["gap_med"] / target
    # 按波动率五等分
    d["q"] = pd.qcut(d["base_med"], 5, labels=False, duplicates="drop")
    tab = []
    for q, g in d.groupby("q"):
        tab.append({
            "vol_quintile": int(q) + 1,
            "n": int(len(g)),
            "base_med_mean": round(float(g["base_med"].mean()), 5),
            "gap_med_mean": round(float(g["gap_med"].mean()), 2),
            "ratio_to_target": round(float(g["ratio"].mean()), 3),
            "events_per_100d": round(float(100.0 / g["gap_med"].mean()), 2),
        })
    # 相关系数：波动率越高，实际 gap 越短还是越长
    corr = float(np.corrcoef(np.log(d["base_med"]), np.log(d["gap_med"]))[0, 1])
    return {
        "target": target,
        "k_fixed": round(float(k_fixed), 4),
        "by_vol_quintile": tab,
        "corr_log_base_log_gap": round(corr, 4),
        # >0：高波动票 gap 更长（事件更稀）；<0：高波动票事件更密
        "gap_mean": round(float(d["gap_med"].mean()), 2),
        "gap_median": round(float(np.median(d["gap_med"])), 2),
        "share_beyond_2x": round(float((d["ratio"] > 2).mean()), 4),
        "share_below_half": round(float((d["ratio"] < 0.5).mean()), 4),
    }


# ---------------------------------------------------------------- C. 扎堆 vs 市场

def market_return(start: str, end: str) -> pd.Series:
    """等权市场日收益（横截面中位）：`clean/daily_*.parquet` 的 close 现算。

    用中位而不是均值：均值被新股与极端值带偏，中位更接近「今天大盘怎么样」。
    面板（`labels/keypoint/*`）不含价格列，所以必须回 clean 取。
    """
    parts = []
    for y in range(int(start[:4]), int(end[:4]) + 1):
        p = cfg.CLEAN_DIR / f"daily_{y}.parquet"
        if p.exists():
            parts.append(pd.read_parquet(p, columns=["code", "date", "close"]))
    if not parts:
        return pd.Series(dtype=float)
    d = pd.concat(parts, ignore_index=True)
    d = d[(d["date"] >= start) & (d["date"] <= end)]
    d = d.sort_values(["code", "date"])
    d["ret1"] = d.groupby("code")["close"].pct_change()
    d = d[np.isfinite(d["ret1"]) & (d["ret1"].abs() < 0.35)]
    return d.groupby("date")["ret1"].median()


def clustering_vs_market(seed_df: pd.DataFrame, scale: str,
                         mkt: pd.Series) -> dict:
    """逐日事件占比 与 当日横截面中位收益 的关系。

    若「事件占比高的日子 = 全市场大跌日」，扎堆是真实的市场同步，不是算法伪影。
    """
    cu = f"c{scale}"
    g = seed_df.groupby("date")
    rows = []
    for dt, x in g:
        lab = x[cu].to_numpy()
        rows.append({"date": dt,
                     "u": float((lab == 1).mean()),
                     "d": float((lab == 2).mean()),
                     "n": len(lab)})
    d = pd.DataFrame(rows)
    d["mkt_ret"] = d["date"].map(mkt)
    d = d.dropna(subset=["mkt_ret"])
    if d.empty:
        return {}
    out = {"n_days": int(len(d))}
    for cls in ("u", "d"):
        r = float(np.corrcoef(d[cls], d["mkt_ret"])[0, 1])
        # 情绪分层：市场收益五等分下的平均事件占比
        q = pd.qcut(d["mkt_ret"], 5, labels=False, duplicates="drop")
        tab = [{"ret_quintile": int(k) + 1, "mean_ret": round(float(v["mkt_ret"].mean()), 5),
                "mean_rate": round(float(v[cls].mean()), 5), "n_days": int(len(v))}
               for k, v in d.groupby(q)]
        out[cls] = {"corr_with_mkt_ret": round(r, 4), "by_mkt_ret_quintile": tab}
    # 「扎堆日」定义：事件占比 > p90。这些日子的市场收益均值 vs 平常日
    for cls in ("u", "d"):
        thr = float(np.percentile(d[cls], 90))
        hot = d[d[cls] >= thr]
        cold = d[d[cls] < thr]
        out[f"{cls}_hot_vs_cold"] = {
            "hot_threshold": round(thr, 4),
            "n_hot_days": int(len(hot)),
            "hot_mean_mkt_ret": round(float(hot["mkt_ret"].mean()), 5),
            "cold_mean_mkt_ret": round(float(cold["mkt_ret"].mean()), 5),
            "diff": round(float(hot["mkt_ret"].mean() - cold["mkt_ret"].mean()), 5),
        }
    return out


# ---------------------------------------------------------------- D. 反事实

def counterfactual(stocks: list, kfix: float, ks: dict, target: float,
                   min_span: int) -> dict:
    """**同一批票**上比较「固定 k」与「逐票 k」的逐日事件密度离散度。

    为什么要自比而不回面板：`stocks` 是 train 期抽样的几百票，val 面板是另一批票，
    交集小到无法比较。反事实只需回答「换个 k 口径，扎堆会不会消失」，
    在自己这批票上跑两遍 zigzag 最干净（每票 O(n)，几百票秒级）。

    读法：
      std_ratio < 1   逐票 k 让密度更均匀 → 固定 k 是扎堆的贡献者
      std_ratio ≈ 1   换口径也不变 → 扎堆来自价格本身的同步性
    """
    rows = []
    for code, nav, base, dates in stocks:
        k1 = kfix
        k2 = ks.get(str(code), kfix)
        for tag, kk in (("fixed", k1), ("perstock", k2)):
            thr = np.clip(kk * base, lb.KEYPOINT_THR_MIN, lb.KEYPOINT_THR_MAX)
            sat = saturated_mask(thr)
            piv = zigzag_pivots(nav, thr)
            if len(piv):
                piv = piv[~sat[piv]]
            n = len(nav)
            u = np.zeros(n, dtype=bool)
            d = np.zeros(n, dtype=bool)
            for i in piv:
                i = int(i)
                if i <= 0 or i >= n:
                    continue
                if nav[i] <= nav[max(0, i - 1)]:
                    u[i] = True
                else:
                    d[i] = True
            rows.append(pd.DataFrame({"date": dates, "k": tag,
                                      "u": u.astype(float), "d": d.astype(float)}))
    if not rows:
        return {}
    e = pd.concat(rows, ignore_index=True)
    per_day = e.groupby(["k", "date"])[["u", "d"]].mean().unstack(0)
    out = {"n_stocks": int(len(stocks)), "n_days": int(per_day.shape[0]),
           "note": "同一批票、同一段日期；只比离散度，不比绝对水平"}
    for cls in ("u", "d"):
        f = per_day[(cls, "fixed")].to_numpy()
        p = per_day[(cls, "perstock")].to_numpy()
        out[cls] = {
            "fixed_mean": round(float(f.mean()), 5),
            "fixed_std": round(float(f.std()), 5),
            "fixed_max": round(float(f.max()), 5),
            "fixed_p90": round(float(np.percentile(f, 90)), 5),
            "perstock_mean": round(float(p.mean()), 5),
            "perstock_std": round(float(p.std()), 5),
            "perstock_max": round(float(p.max()), 5),
            "perstock_p90": round(float(np.percentile(p, 90)), 5),
            "std_ratio": round(float(p.std() / f.std()), 3) if f.std() > 0 else None,
            # 离散度归一化：std / mean，排除「逐票 k 让整体更稀」这一干扰
            "cv_fixed": round(float(f.std() / f.mean()), 3) if f.mean() > 0 else None,
            "cv_perstock": round(float(p.std() / p.mean()), 3) if p.mean() > 0 else None,
            "corr_with_fixed": round(float(np.corrcoef(f, p)[0, 1]), 4),
        }
    return out


# ---------------------------------------------------------------- 主流程

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stocks", type=int, default=400)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--train-end", default="2022-12-31")
    ap.add_argument("--with-d", action="store_true", dest="with_d")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()

    calib = json.loads(CALIB.read_text(encoding="utf-8"))
    kfix = calib["k"]
    print(f"[calib] 全局 k = {kfix}")
    print(f"[calib] pooled 标定：只保证「全体票混在一起的 gap 中位 ≈ T」，"
          f"不保证每票各自的密度")

    df = _load(a.train_end, a.stocks, a.seed)
    codes = df["code"].unique()
    print(f"[load] {len(df):,} 行 / {len(codes)} 票 / {df.date.min()}~{df.date.max()}")

    stocks = []
    for code, g in df.groupby("code", sort=False):
        g = g.sort_values("date")
        nav, base = _prep(g)
        ok = np.isfinite(nav) & np.isfinite(base)
        if ok.sum() < 300:
            continue
        stocks.append((str(code), nav, base, g["date"].to_numpy()))
    print(f"[prep] 可用 {len(stocks)} 票")

    rep: dict = {"config": {"stocks": a.stocks, "seed": a.seed,
                            "train_end": a.train_end, "k_fixed": kfix}}

    # A + B：逐尺度
    for s in lb.KEYPOINT_SCALES:
        target = lb.SCALE_T[s]
        ms = lb.KEYPOINT_MIN_SPAN[s]
        print(f"\n[{s}] target gap = {target} 日, k_fixed = {kfix[s]}")
        pk = per_stock_k(stocks, target, ms)
        v = np.array(list(pk["k"].values()))
        sp = _spread(v)
        print(f"  逐票最优 k: median {sp.get('median')} p10 {sp.get('p10')} "
              f"p90 {sp.get('p90')} CV {sp.get('cv')} p90/p10 {sp.get('p90_over_p10')}x"
              f"（标定失败 {len(pk['fail'])} 票）")
        bias = density_bias(stocks, kfix[s], target, ms)
        print(f"  固定 k 下每票实际 gap 中位 / 目标 = "
              f"{bias.get('gap_median')} 日（均值 {bias.get('gap_mean')}）")
        print(f"    偏离 >2x 的票 {bias.get('share_beyond_2x'):.1%}，"
              f"<0.5x 的票 {bias.get('share_below_half'):.1%}")
        print(f"    波动率五分位 → 事件每百日在 {bias['by_vol_quintile'][0]['events_per_100d']}"
              f" ~ {bias['by_vol_quintile'][-1]['events_per_100d']} 之间"
              f"（corr(log vol, log gap) = {bias.get('corr_log_base_log_gap')}）")
        rep[s] = {
            "target_gap": target, "k_fixed": kfix[s],
            "per_stock_k": sp,
            "per_stock_k_values": {c: round(float(x), 4) for c, x in pk["k"].items()},
            "n_fail": len(pk["fail"]),
            "density_bias_at_fixed_k": bias,
        }

    # C：扎堆 vs 市场收益（读 val 面板 + clean 价格）
    fs = sorted(KP.glob("keypoint_val_batch*.parquet"))
    if fs:
        tv = pd.concat([pd.read_parquet(f, columns=["code", "date", "cS", "cM", "cL"])
                        for f in fs], ignore_index=True)
        tv = tv.sort_values(["code", "date"]).reset_index(drop=True)
        d0, d1 = str(tv.date.min())[:10], str(tv.date.max())[:10]
        print(f"\n[market] 取 {d0}~{d1} 等权中位收益")
        mkt = market_return(d0, d1)
        print(f"[market] {len(mkt)} 个交易日，均值 {mkt.mean():+.5f}")
        rep["clustering"] = {"market_ret_mean": round(float(mkt.mean()), 5),
                             "n_market_days": int(len(mkt))}
        for s in lb.KEYPOINT_SCALES:
            c = clustering_vs_market(tv, s, mkt)
            rep["clustering"][s] = c
            if c:
                print(f"\n[{s}] 扎堆 vs 市场收益（{c['n_days']} 日）")
                for cls in ("u", "d"):
                    print(f"  {cls.upper()}: corr(占比, 市场收益) = "
                          f"{c[cls]['corr_with_mkt_ret']}")
                    hc = c[f"{cls}_hot_vs_cold"]
                    print(f"    扎堆日(p90 以上, {hc['n_hot_days']} 天) 市场收益 "
                          f"{hc['hot_mean_mkt_ret']:+.4f} vs 平常日 "
                          f"{hc['cold_mean_mkt_ret']:+.4f} 差 {hc['diff']:+.4f}")

    # D：反事实（可选，贵）
    if a.with_d:
        print("\n[D] 逐票 k 反事实（同一批票，train 期自比）")
        rep["counterfactual"] = {}
        for s in lb.KEYPOINT_SCALES:
            ks = rep[s]["per_stock_k_values"]
            r = counterfactual(stocks, kfix[s], ks, lb.SCALE_T[s],
                               lb.KEYPOINT_MIN_SPAN[s])
            rep["counterfactual"][s] = r
            if r:
                for cls, nm in (("u", "U"), ("d", "D")):
                    x = r[cls]
                    print(f"  [{s}-{nm}] 固定 k: mean {x['fixed_mean']:.4f} std {x['fixed_std']:.4f} "
                          f"CV {x['cv_fixed']} max {x['fixed_max']:.4f}")
                    print(f"           逐票 k: mean {x['perstock_mean']:.4f} "
                          f"std {x['perstock_std']:.4f} CV {x['cv_perstock']} "
                          f"max {x['perstock_max']:.4f}  (std 比 {x['std_ratio']}, "
                          f"相关 {x['corr_with_fixed']})")

    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[write] {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
