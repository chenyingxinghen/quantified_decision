"""层级错配诊断：market 为什么在没有 regime 可学时仍"自检通过"，industry 为什么只在中低位有效。

回答两问：
  A market：推理窗口内的牛熊分段数量 / 标签在 regime 间的方差 / 有效独立样本
  B industry：行业分数对「行业均值收益」的预测力 vs 对「个股收益」的预测力
              + 行业内 R²（行业层能解释多少个股收益方差）+ Top5 的行业分散度

产出：data/_meta/level_mismatch.json
不训练、不改标签，只读产物与面板。
"""
from __future__ import annotations

import sys
import json
import importlib.util
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from config import pipeline as cfg
from core.eval.portfolio import COST_RT, assemble, half_year_regime
from core.labels.market import market_playability

YEARS = (2023, 2024)
VAL_CUT = "2024-10-08"


def _m60():
    spec = importlib.util.spec_from_file_location(
        "m60", Path(__file__).resolve().parents[2] / "scripts/eval/60_combo_backtest.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def regime_frame() -> pd.DataFrame:
    mk = pd.read_parquet(cfg.CLEAN_DIR / "market_daily.parquet",
                         columns=["date", "idx_sh_000300_close"])
    mk = mk.sort_values("date").reset_index(drop=True)
    reg = half_year_regime(mk)
    reg["date"] = reg["date"].astype(str)
    return reg


def a_market(reg: pd.DataFrame) -> dict:
    """market 的可学性：regime 分段数 + 标签在 regime 间的方差 + 有效样本。"""
    r = reg[(reg["date"] >= "2023-01-01") & (reg["date"] <= VAL_CUT)].copy()
    r = r.sort_values("date").reset_index(drop=True)

    # regime 段数（连续同 regime 算一段）
    sw = (r["regime"] != r["regime"].shift()).cumsum()
    seg = r.groupby(sw).agg(regime=("regime", "first"), n=("date", "size"),
                            start=("date", "first"), end=("date", "last"))
    segs = seg.to_dict("records")

    lab = market_playability(
        pd.concat([pd.read_parquet(cfg.LABELS_DIR / f"labels_{y}.parquet",
                                   columns=["date", "energy_label"]) for y in YEARS])
        .assign(date=lambda d: d["date"].astype(str)),
        mode="upper_tail")
    ldf = lab.reset_index()
    ldf.columns = ["date", "upper_tail"]
    ldf["date"] = ldf["date"].astype(str)
    ldf["upper_tail"] = pd.to_numeric(ldf["upper_tail"], errors="coerce")
    m = ldf.merge(r[["date", "regime"]], on="date", how="inner").dropna()
    v = m["upper_tail"].to_numpy(float)
    ac1 = float(np.corrcoef(v[:-1], v[1:])[0, 1])

    def stat(g):
        x = g["upper_tail"].to_numpy(float)
        return {"n": int(len(x)), "mean": float(x.mean()), "std": float(x.std()),
                "p10": float(np.percentile(x, 10)), "p90": float(np.percentile(x, 90))}

    bull = m[m["regime"] == 1]
    bear = m[m["regime"] == 0]
    # 两 regime 均值差 / 合并 std = 可被 regime 解释的标准差比例
    pooled = float(m["upper_tail"].std())
    gap = float(bull["upper_tail"].mean() - bear["upper_tail"].mean())
    # AUC 式判别力：用 regime 解释标签的 R²（二值单变量）
    ss_between = (len(bull) * (bull["upper_tail"].mean() - m["upper_tail"].mean()) ** 2
                  + len(bear) * (bear["upper_tail"].mean() - m["upper_tail"].mean()) ** 2)
    ss_total = float(((m["upper_tail"] - m["upper_tail"].mean()) ** 2).sum())
    return {"n_days": int(len(m)),
            "regime": {"bull": stat(bull), "bear": stat(bear)},
            "regime_segments": segs,
            "n_segments": int(len(segs)),
            "mean_gap_bull_minus_bear": gap,
            "mean_gap_in_pooled_std": gap / pooled if pooled > 0 else float("nan"),
            "regime_r2_on_label": float(ss_between / ss_total) if ss_total > 0 else float("nan"),
            "label_lag1_autocorr": ac1,
            "label_eff_n": float(len(v) * (1 - ac1) / (1 + ac1)),
            "label_std": pooled}


def b_industry(seed: int = 7) -> dict:
    """industry 的层级错配：行业均值可预测 ≠ 个股可选。"""
    m60 = _m60()
    ind = m60.build_industry_scores(seed).rename(columns={"score": "ind_score"})
    ci = m60.build_code_industry()                 # [date, code, industry]

    lab = pd.concat([pd.read_parquet(cfg.LABELS_DIR / f"labels_{y}.parquet",
                                     columns=["date", "code", "event_observed", "is_censored",
                                              "event_return", "event_return_resid", "hold_days"])
                     for y in YEARS]).assign(date=lambda d: d["date"].astype(str),
                                             code=lambda d: d["code"].astype(str))
    ev = lab[(lab["event_observed"] == 1) & (lab["is_censored"] == 0)]
    ev = ev[(ev["date"] >= "2023-01-01") & (ev["date"] <= VAL_CUT)]
    ev = ev.merge(ci, on=["date", "code"], how="left")

    # ---- 1) 行业层：行业均值收益 vs 行业分数（这才是 industry 的原始任务）
    ind_day = ev.groupby(["date", "industry"]).agg(
        ret=("event_return", "mean"), resid=("event_return_resid", "mean"),
        n=("code", "size")).reset_index()
    ind_day = ind_day[ind_day["n"] >= 5]
    j = ind_day.merge(ind, on=["date", "industry"], how="inner")
    # 逐日行业内横截面相关（行业层自己的 IC）
    per_day = j.groupby("date").apply(
        lambda g: pd.Series({
            "ic_ret": g["ind_score"].corr(g["ret"], method="spearman"),
            "ic_resid": g["ind_score"].corr(g["resid"], method="spearman")})
        if len(g) >= 10 else pd.Series({"ic_ret": np.nan, "ic_resid": np.nan}))
    per_day = per_day.dropna()
    # 行业分数五分位 → 行业均值收益（跨日 pooled，注意日间不可比只作参考）
    j["q"] = j.groupby("date")["ind_score"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 5, labels=False, duplicates="drop"))
    q_ind = j.groupby("q").agg(ind_mean_ret=("ret", "mean"),
                               ind_mean_resid=("resid", "mean"), n=("ret", "size")).round(4)

    # ---- 2) 个股层：行业哑变量对同日个股收益的解释力（eta²）
    s = ev.merge(ind, on=["date", "industry"], how="inner")

    def eta2(g):
        if len(g) < 20:
            return np.nan
        y = g["event_return"].to_numpy(float)
        gm = y.mean()
        sst = ((y - gm) ** 2).sum()
        if sst <= 0:
            return np.nan
        ssb = sum(len(sub) * (sub["event_return"].mean() - gm) ** 2
                  for _, sub in g.groupby("industry"))
        return float(ssb / sst)
    eta = s.groupby("date").apply(eta2).dropna()

    # "剔除底 20% 行业"的实际成本：被剔除组的 event_return
    def daily_cut(g, frac=0.20):
        n = max(1, int(round(len(g) * frac)))
        bad = set(g.nsmallest(n, "ind_score")["industry"])
        keep = g[~g["industry"].isin(bad)]
        drop = g[g["industry"].isin(bad)]
        return pd.Series({"keep_ret": keep["event_return"].mean(),
                          "drop_ret": drop["event_return"].mean(),
                          "keep_n": len(keep), "drop_n": len(drop),
                          "n_ind": g["industry"].nunique()})
    cut = s.groupby("date").apply(daily_cut)
    cut = cut[cut["keep_n"] > 0]

    return {"industry_layer_ic": {
                "n_days": int(len(per_day)),
                "spearman_ind_score_vs_ind_mean_ret": float(per_day["ic_ret"].mean()),
                "positive_share_vs_ret": float((per_day["ic_ret"] > 0).mean()),
                "spearman_ind_score_vs_ind_mean_resid": float(per_day["ic_resid"].mean()),
                "positive_share_vs_resid": float((per_day["ic_resid"] > 0).mean())},
            "industry_quintiles": [{k: (round(v, 4) if isinstance(v, float) else int(v))
                                    for k, v in q.items()} for q in q_ind.reset_index().to_dict("records")],
            "stock_level_eta2_industry": {
                "n_days": int(len(eta)),
                "mean": float(eta.mean()), "median": float(eta.median()),
                "p10": float(np.percentile(eta, 10)), "p90": float(np.percentile(eta, 90))},
            "bottom20_exclusion_cost": {
                "keep_ret": float(cut["keep_ret"].mean()),
                "drop_ret": float(cut["drop_ret"].mean()),
                "gap": float(cut["keep_ret"].mean() - cut["drop_ret"].mean()),
                "avg_industries_per_day": float(cut["n_ind"].mean())}}


def c_top5_spread(seed: int = 7) -> dict:
    """Top5 组合实际覆盖多少个行业（行业观点可表达性）。"""
    m60 = _m60()
    from core.data.panels import RANK_EXTRA_COLS, load_event_fields, load_rank_panel, rank_pool_columns
    from core.models.artifact import load_bundle
    panel = load_rank_panel(YEARS, feature_cols=rank_pool_columns(), only_events=True,
                            extra_cols=RANK_EXTRA_COLS)
    b = load_bundle(m60._latest("rank_gbdt", seed))
    X = b["norm"].transform(panel[b["features"]].to_numpy(float))
    sc = pd.DataFrame({"date": panel["date"].astype(str), "code": panel["code"].astype(str),
                       "rank": b["booster"].predict(X)})
    ev = load_event_fields(YEARS).assign(date=lambda d: d["date"].astype(str),
                                         code=lambda d: d["code"].astype(str))
    ci = m60.build_code_industry()
    d = sc.merge(ev[["date", "code", "event_return", "hold_days"]], on=["date", "code"], how="inner")
    d = d.merge(ci, on=["date", "code"], how="left")
    d = d[np.isfinite(d["event_return"])]
    d = d[(d["date"] >= "2023-01-01") & (d["date"] <= VAL_CUT)]
    top = d.sort_values(["date", "rank"], ascending=[True, False]).groupby("date").head(5)
    spread = top.groupby("date")["industry"].nunique()
    # Top5 的行业 eta²（池极小，只作对照）
    return {"days": int(len(spread)), "mean_distinct_industries": float(spread.mean()),
            "median": float(spread.median()),
            "share_days_ge4": float((spread >= 4).mean()),
            "share_days_le2": float((spread <= 2).mean())}


def d_industry_pool_bias(seed: int = 7) -> dict:
    """industry 分数对「全样本行业 fwd5」与「事件池行业 fwd5」的相关性对比。

    若前者为正、后者为负 ⇒ 模型没错，是事件池（zigzag 段幅捕获）奖励了与
    行业超额目标相反的东西（高波弹性 vs 稳健超额）。
    """
    m60 = _m60()
    ind = m60.build_industry_scores(seed).rename(columns={"score": "ind_score"})
    ci = m60.build_code_industry()

    rows = []
    for y in YEARS:
        d = pd.read_parquet(cfg.CLEAN_DIR / f"daily_{y}.parquet",
                            columns=["code", "date", "nav", "is_new", "is_outlier",
                                     "is_suspended"]).sort_values(["code", "date"])
        bad = (d["is_new"].fillna(False) | d["is_outlier"].fillna(False)
               | d["is_suspended"].fillna(True)).to_numpy(bool)
        nav = np.where(bad, np.nan, d["nav"].to_numpy(float))
        base, tgt = np.roll(nav, -1), np.roll(nav, -6)
        ok = np.isfinite(base) & np.isfinite(tgt) & (base > 0)
        f5 = np.full(len(d), np.nan)
        f5[ok] = tgt[ok] / base[ok] - 1.0
        rows.append(pd.DataFrame({"date": d["date"].astype(str).to_numpy(),
                                  "code": d["code"].astype(str).to_numpy(),
                                  "f5": np.clip(f5, -0.6, 0.6)}))
    px = pd.concat(rows, ignore_index=True)

    lab = pd.concat([pd.read_parquet(cfg.LABELS_DIR / f"labels_{y}.parquet",
                                     columns=["date", "code", "event_observed", "is_censored"])
                     for y in YEARS]).assign(date=lambda d: d["date"].astype(str),
                                             code=lambda d: d["code"].astype(str))
    lab["in_event"] = ((lab["event_observed"] == 1) & (lab["is_censored"] == 0)).astype(int)
    lab = lab[["date", "code", "in_event"]]

    m = px.merge(lab, on=["date", "code"], how="left").merge(ci, on=["date", "code"], how="left")
    m = m[(m["date"] >= "2023-01-01") & (m["date"] <= VAL_CUT)]
    m = m[np.isfinite(m["f5"]) & m["industry"].notna()]

    # 全部个股 vs 仅事件池，按 (date, industry) 取均值
    allg = m.groupby(["date", "industry"]).agg(all_f5=("f5", "mean"), n=("f5", "size")).reset_index()
    evg = m[m["in_event"] == 1].groupby(["date", "industry"]).agg(
        ev_f5=("f5", "mean"), n_ev=("f5", "size")).reset_index()
    j = allg.merge(evg, on=["date", "industry"], how="inner").merge(ind, on=["date", "industry"])
    j = j[(j["n"] >= 10) & (j["n_ev"] >= 5)]

    per = j.groupby("date").apply(lambda g: pd.Series({
        "ic_all": g["ind_score"].corr(g["all_f5"], method="spearman"),
        "ic_ev": g["ind_score"].corr(g["ev_f5"], method="spearman"),
        "dif_all_minus_ev": g["all_f5"].mean() - g["ev_f5"].mean(),
    }) if len(g) >= 10 else pd.Series({"ic_all": np.nan, "ic_ev": np.nan,
                                        "dif_all_minus_ev": np.nan})).dropna()
    return {"n_days": int(len(per)),
            "ic_ind_score_vs_all_stock_fwd5": float(per["ic_all"].mean()),
            "positive_share_all": float((per["ic_all"] > 0).mean()),
            "ic_ind_score_vs_event_pool_fwd5": float(per["ic_ev"].mean()),
            "positive_share_ev": float((per["ic_ev"] > 0).mean()),
            "note": "all = 该行业全部可交易个股的 fwd5 均值；ev = 仅事件池个股的 fwd5 均值"}


def main() -> None:
    reg = regime_frame()
    out = {}
    print("[A] market 可学性 ...")
    out["market"] = a_market(reg)
    print("[B] industry 层级错配 ...")
    out["industry"] = b_industry()
    print("[B2] industry 事件池偏差 ...")
    out["industry_pool_bias"] = d_industry_pool_bias()
    print("[C] Top5 行业分散度 ...")
    out["top5_industry_spread"] = c_top5_spread()
    cfg.META_DIR.mkdir(parents=True, exist_ok=True)
    p = cfg.META_DIR / "level_mismatch.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"-> {p}")
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
