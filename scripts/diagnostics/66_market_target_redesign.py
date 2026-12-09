"""market 目标重设计实证：回答「大盘收益能否表牛熊」与「软分类能量分数是否可行」。

四个候选目标（全部用 labels_causal 的因果 energy 重算，杜绝前视）：
  T0 旧 upper_tail：旧 labels 的 energy_label，上尾分位均值（对比基线）
  T1 因果 upper_tail：同上但用因果 energy
  T2 因果 positive_share：P(因果 energy > 0)，天然 [0,1]
  T3 因果能量软分位：当日全市场因果 energy 的 80% 分位映射到 [0,1]（train bounds）

三个诊断量：
  ① 标签自相关 lag1 / 有效独立样本（424 天窗口）
  ② regime R²：HS300 MA120 牛熊二值能解释标签多少方差
  ③ 用途单调性：按目标分五档，看**次日**事件池 fwd5 是否单调（market 的真实用途是择时）

同时直接回答「大盘收益能否表牛熊」：
  - 牛熊切分（MA120）与未来大盘收益的关系
  - 用当日大盘收益/MA120 偏离作为连续 regime 变量，对事件池 fwd5 的解释力

产出：data/_meta/market_target_redesign.json
"""
from __future__ import annotations

import sys
import json
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from config import pipeline as cfg
from core.labels.market import market_playability
from core.eval.portfolio import half_year_regime

VAL_CUT = "2024-10-08"
YEARS = (2023, 2024)


def load_regime():
    mk = pd.read_parquet(cfg.CLEAN_DIR / "market_daily.parquet",
                         columns=["date", "idx_sh_000300_close", "mkt_ret_ew"])
    mk = mk.sort_values("date").reset_index(drop=True)
    mk["date"] = mk["date"].astype(str)
    mk["ma"] = mk["idx_sh_000300_close"].rolling(120, min_periods=120).mean()
    mk["regime"] = (mk["idx_sh_000300_close"] > mk["ma"]).astype(int)
    mk.loc[mk["ma"].isna(), "regime"] = -1
    mk["dev"] = mk["idx_sh_000300_close"] / mk["ma"] - 1.0
    return mk[["date", "regime", "dev", "mkt_ret_ew"]].copy()


def main():
    reg = load_regime()
    # 事件池逐日 fwd5（因果标签的 can_enter 池）
    cls = []
    for y in YEARS:
        d = pd.read_parquet(cfg.DATA_DIR / "labels_causal" / f"labels_causal_{y}.parquet",
                            columns=["date", "code", "can_enter"])
        d["date"] = d["date"].astype(str)
        cls.append(d[d.can_enter == 1])
    cls = pd.concat(cls)
    px = []
    for y in YEARS:
        d = pd.read_parquet(cfg.CLEAN_DIR / f"daily_{y}.parquet",
                            columns=["code", "date", "nav", "is_new", "is_outlier",
                                     "is_suspended"]).sort_values(["code", "date"])
        bad = (d.is_new.fillna(False) | d.is_outlier.fillna(False)
               | d.is_suspended.fillna(True)).to_numpy(bool)
        nav = np.where(bad, np.nan, d.nav.to_numpy(float))
        base, tgt = np.roll(nav, -1), np.roll(nav, -6)
        ok = np.isfinite(base) & np.isfinite(tgt) & (base > 0)
        f = np.full(len(d), np.nan)
        f[ok] = np.clip(tgt[ok] / base[ok] - 1, -0.6, 0.6)
        px.append(pd.DataFrame({"date": d.date.astype(str).to_numpy(),
                                "code": d.code.astype(str).to_numpy(), "f5": f}))
    px = pd.concat(px, ignore_index=True)
    ev = cls.merge(px, on=["date", "code"], how="inner").dropna(subset=["f5"])
    pool_day = ev.groupby("date").f5.mean().rename("pool_f5").reset_index()
    pool_day["next_pool_f5"] = pool_day["pool_f5"].shift(-1)

    # 四个目标
    def energy_src(kind):
        fs = []
        for y in range(2009, 2025):
            d = cfg.LABELS_DIR / f"labels_{y}.parquet"
            p = cfg.DATA_DIR / "labels_causal" / f"labels_causal_{y}.parquet"
            if kind == "old":
                if d.exists():
                    fs.append(pd.read_parquet(d, columns=["date", "energy_label"]))
            else:
                if p.exists():
                    fs.append(pd.read_parquet(p, columns=["date", "energy_label"]))
        return pd.concat(fs, ignore_index=True).assign(date=lambda x: x.date.astype(str))

    old = market_playability(energy_src("old"), mode="upper_tail").rename("T0").reset_index()
    old["date"] = old["date"].astype(str)
    causal = energy_src("causal")
    cand = {
        "T1_causal_upper_tail": market_playability(causal, mode="upper_tail"),
        "T2_causal_positive_share": market_playability(causal, mode="positive_share"),
    }
    # T3 因果能量 80% 分位（train bounds 仿射到 [0,1]，用训练期分位防前视）
    g = causal[np.isfinite(causal.energy_label)].groupby("date").energy_label
    t3 = g.quantile(0.8).rename("T3")
    tr_end = "2022-12-31"
    lo, hi = float(t3.loc[:tr_end].min()), float(t3.loc[:tr_end].max())
    cand["T3_causal_q80_soft"] = ((t3 - lo) / (hi - lo)).clip(0, 1)

    out = {"window": [min(pool_day.date), VAL_CUT], "targets": {}}
    for name, s in [("T0_old_upper_tail", old.set_index("date")["T0"])] + list(cand.items()):
        s = pd.to_numeric(s, errors="coerce").dropna()
        s = s.loc[(s.index >= "2023-01-01") & (s.index <= VAL_CUT)]
        d = s.rename("y").reset_index().merge(reg[["date", "regime", "dev"]], on="date", how="inner")
        d = d.merge(pool_day[["date", "next_pool_f5"]], on="date", how="left").dropna()
        if len(d) < 50:
            out["targets"][name] = {"n": int(len(d))}
            continue
        v = d["y"].to_numpy(float)
        ac1 = float(np.corrcoef(v[:-1], v[1:])[0, 1])
        bull, bear = d[d.regime == 1]["y"], d[d.regime == 0]["y"]
        gm = d["y"].mean()
        ss_b = (len(bull) * (bull.mean()-gm)**2 + len(bear) * (bear.mean()-gm)**2)
        ss_t = float(((d["y"]-gm)**2).sum())
        r2 = ss_b / ss_t if ss_t > 0 else np.nan
        # 五档 → 次日池收益（真实用途）
        d["q"] = pd.qcut(d["y"].rank(method="first"), 5, labels=False, duplicates="drop")
        quint = d.groupby("q").agg(y=("y", "mean"), nxt=("next_pool_f5", "mean"),
                                   n=("date", "size")).reset_index()
        rho = float(d["y"].corr(d["next_pool_f5"], method="spearman"))
        out["targets"][name] = {
            "n": int(len(d)), "std": round(float(d["y"].std()), 5),
            "range": [round(float(d["y"].min()), 5), round(float(d["y"].max()), 5)],
            "lag1": round(ac1, 4), "eff_n": round(len(v)*(1-ac1)/(1+ac1), 1),
            "bull_mean": round(float(bull.mean()), 5), "bear_mean": round(float(bear.mean()), 5),
            "regime_r2": round(float(r2), 4),
            "spearman_with_next_pool_f5": round(rho, 4),
            "quintiles": [{"q": int(q.q), "target": round(float(q.y), 5),
                           "next_pool_f5": round(float(q.nxt), 5), "n": int(q.n)}
                          for q in quint.itertuples()]}

    # 大盘收益 vs 牛熊：MA120 偏离度与未来池收益
    dr = pool_day.merge(reg[["date", "regime", "dev", "mkt_ret_ew"]], on="date", how="left").dropna()
    out["regime_dev"] = {
        "spearman_dev_vs_same_day_pool_f5": round(float(dr["dev"].corr(dr["pool_f5"], method="spearman")), 4),
        "spearman_dev_vs_next_day_pool_f5": round(float(dr["dev"].corr(dr["next_pool_f5"], method="spearman")), 4),
        "bull_pool_f5": round(float(dr[dr.regime == 1]["pool_f5"].mean()), 5),
        "bear_pool_f5": round(float(dr[dr.regime == 0]["pool_f5"].mean()), 5),
        "note": "dev = HS300/MA120−1；若与池收益无关，说明大盘收益位置不能表牛熊赚钱效应",
    }
    p = cfg.META_DIR / "market_target_redesign.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(f"-> {p}")


if __name__ == "__main__":
    main()
