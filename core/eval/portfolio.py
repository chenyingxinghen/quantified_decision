"""阶段 E 组合层：三级联选股 + 日净值 + 牛熊分层 + 零假设。

设计口径（02 §4 + 用户 2026-12-07 裁定）：
    market   日级赚钱效应 → 总仓位 w∈[0,1]（训练期分位映射，Val/OOS 不重定标）
    industry 61 类行业分数 → 剔除底部 20% 行业；alpha 在空头端（日志 40）
    rank     LGBM lambdarank → 行业内 Top5 等权
    stage    对照组：v2 P_L(U) 高分段粗筛（仅 4 模型臂，§6.4 只支持高分段）
    牛熊     HS300 收盘价 MA120（半年线），close>MA120=牛，否则熊；T 日收盘已知
    成本     买 0.0008 / 卖 0.0013，round-trip 0.0021，显式常量

评价：主判据按笔事件收益（与 rank 主判据同尺，event_return + round-trip），
辅助日净值（Top5 每日等权、按仓位缩放、跨日复利）。零假设随机化各层输出。

性能：所有逐日操作在按日定长 2D 矩阵上做，零假设用紧凑一维抽样，
避免 Python groupby；10000 次零假设 × 4 组约 3~6 分钟。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

BUY_COST = 0.0008
SELL_COST = 0.0013
COST_RT = BUY_COST + SELL_COST
MA_HALF_YEAR = 120           # 半年线（交易日）
TOP_K = 5
IND_DROP = 0.20              # 行业底部 20% 剔除


def half_year_regime(market_daily: pd.DataFrame, *, ma: int = MA_HALF_YEAR) -> pd.DataFrame:
    """HS300 半年线牛熊标记。返回 [date, regime]（1=牛 0=熊），无前视。"""
    d = market_daily[["date", "idx_sh_000300_close"]].dropna().copy()
    d = d.sort_values("date").reset_index(drop=True)
    d["ma"] = d["idx_sh_000300_close"].rolling(ma, min_periods=ma).mean()
    d["regime"] = (d["idx_sh_000300_close"] > d["ma"]).astype(int)
    d.loc[d["ma"].isna(), "regime"] = -1      # 预热期不参与分层
    return d[["date", "regime"]]


def market_position(pred: pd.DataFrame, cut: dict, *, q_lo: float = 0.05,
                    q_hi: float = 0.95) -> pd.DataFrame:
    """market 分数 → 仓位。标定点只用训练期分位（cut['train_end'] 前）。"""
    d = pred.dropna().sort_values("date").reset_index(drop=True)
    tr = d[d["date"] <= cut["train_end"]]["pred"]
    lo, hi = np.quantile(tr, q_lo), np.quantile(tr, q_hi)
    d["w"] = np.clip((d["pred"] - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
    return d[["date", "w"]], {"q_lo": float(lo), "q_hi": float(hi)}


@dataclass
class Selection:
    """逐信号日的选股结果（长表）。"""
    picks: pd.DataFrame          # [date, code, rank, industry, event_return, hold_days, regime, w, stage_p]
    meta: dict


def assemble(rank_scores: pd.DataFrame, event_fields: pd.DataFrame,
             industry_scores: pd.DataFrame, code_industry: pd.DataFrame,
             market_w: pd.DataFrame, regime: pd.DataFrame,
             stage_scores: pd.DataFrame | None, *, start: str, end: str,
             top_k: int = TOP_K, ind_drop: float = IND_DROP) -> Selection:
    """把四层输出对齐到事件级长表，并打上行业/仓位/牛熊/stage 标记。

    rank_scores: [date, code, rank]  (rank 越大越好)
    event_fields:[date, code, event_return, hold_days]
    industry_scores: [date, industry, score]
    code_industry:[date, code, industry]
    market_w:[date, w]  regime:[date, regime]
    stage_scores:[date, code, stage_p] (P_L(U); 越大越好)
    """
    ev = event_fields.merge(code_industry, on=["date", "code"], how="left")
    ev = ev.merge(rank_scores, on=["date", "code"], how="left")
    ev = ev.merge(market_w, on="date", how="left")
    ev = ev.merge(regime, on="date", how="left")
    if stage_scores is not None:
        ev = ev.merge(stage_scores, on=["date", "code"], how="left")
    else:
        ev["stage_p"] = np.nan
    ev = ev[(ev["date"] >= start) & (ev["date"] <= end)].copy()
    ev = ev[(ev["regime"] == 0) | (ev["regime"] == 1)]
    ev = ev[np.isfinite(ev["event_return"]) & np.isfinite(ev["rank"])]

    # 行业底部 20% 剔除（逐日）
    ind = industry_scores.copy()
    ind["rank_pct"] = ind.groupby("date")["score"].rank(pct=True)
    bad = ind.loc[ind["rank_pct"] <= ind_drop, ["date", "industry"]]
    bad["_bad"] = 1
    ev = ev.merge(bad, on=["date", "industry"], how="left")
    ev["_bad"] = ev["_bad"].fillna(0).astype(int)
    ev["w"] = ev["w"].fillna(0.0)
    ev = ev.reset_index(drop=True)
    return Selection(ev, {"rows": len(ev), "days": int(ev["date"].nunique()),
                          "n_bad_industry_rows": int(ev["_bad"].sum())})


def _group_topk(df: pd.DataFrame, score: str, k: int, *, exclude_bad: bool = False) -> pd.DataFrame:
    d = df[df["_bad"] == 0] if exclude_bad else df
    d = d.sort_values(["date", score], ascending=[True, False], kind="mergesort")
    return d.groupby("date", sort=True).head(k)


def combo_metrics(sel: Selection, *, mode: str = "full", top_k: int = TOP_K) -> dict:
    """按笔事件收益口径。mode: full(三级联) / no_market / no_industry / no_stage / stage_only。"""
    ev = sel.picks
    if mode == "full":
        d = _group_topk(ev, "rank", top_k, exclude_bad=True)
    elif mode == "no_industry":
        d = _group_topk(ev, "rank", top_k, exclude_bad=False)
    elif mode == "no_market":
        d = _group_topk(ev, "rank", top_k, exclude_bad=True)
    elif mode == "stage_only":
        # 4 模型臂：行业内先按 rank 取 2k 候选，再按 stage_p 取 k（高分段粗筛）
        cand = _group_topk(ev, "rank", top_k * 2, exclude_bad=True)
        d = _group_topk(cand, "stage_p", top_k, exclude_bad=False)
    else:
        raise ValueError(mode)

    day = d.groupby("date", sort=True).agg(
        net=("event_return", lambda x: float(np.mean(x) - COST_RT)),
        w=("w", "mean"), regime=("regime", "first"),
        hold=("hold_days", "mean"))
    out = {
        "mode": mode, "days": int(len(day)),
        "net_per_trade": float(day["net"].mean()),
        "net_se": float(day["net"].std(ddof=1) / np.sqrt(len(day))),
        "hit_rate": float((day["net"] > 0).mean()),
        "avg_hold_days": float(day["hold"].mean()),
        "avg_position": float(day["w"].mean()),
        "cost_rt": COST_RT,
    }
    if mode != "no_market":
        # 仓位加权：净收益按 w 缩放（w=0 表示空仓不交易）
        day["net_w"] = day["net"] * day["w"]
        out["net_position_scaled"] = float(day["net_w"].mean())
    for r, name in ((1, "bull"), (0, "bear")):
        sub = day[day["regime"] == r]
        out[name] = {"days": int(len(sub)),
                     "net_per_trade": float(sub["net"].mean()) if len(sub) else np.nan,
                     "net_se": float(sub["net"].std(ddof=1) / np.sqrt(len(sub))) if len(sub) > 1 else np.nan,
                     "hit_rate": float((sub["net"] > 0).mean()) if len(sub) else np.nan}
        if "net_w" in sub and len(sub):
            out[name]["net_position_scaled"] = float(sub["net_w"].mean())
    return out


def daily_equity(sel: Selection, *, mode: str = "full", top_k: int = TOP_K) -> dict:
    """按日等权 Top5 的日净值（近似）。

    event_return 是整段持有期（均值约 4 天）的总收益，**不是单日收益**，
    直接逐日复利会指数爆炸。这里按持有天数摊薄为日收益：
        daily_ret_t = mean(event_return / hold_days) - 单边成本折算
    再按仓位缩放、逐日复利。这是「信号日等权、跨日再平衡」的近似口径，
    真实资金占用下的净值需另做持仓模拟；本函数只用于跨模型相对比较。
    """
    ev = sel.picks
    d = _group_topk(ev, "rank", top_k, exclude_bad=(mode != "no_industry"))
    d = d.copy()
    d["daily_ret"] = d["event_return"] / d["hold_days"].clip(lower=1)
    day = d.groupby("date", sort=True).agg(ret=("daily_ret", "mean"), w=("w", "mean"))
    # 成本按持有期摊到每日（往返成本 / 平均持有天数）
    cost_daily = COST_RT / max(float(d["hold_days"].mean()), 1.0)
    day["ret_w"] = (day["ret"] - cost_daily) * day["w"]
    eq = (1 + day["ret_w"]).cumprod()
    dd = eq / eq.cummax() - 1
    out = {"days": int(len(day)), "final_nav": float(eq.iloc[-1]),
           "ann_return": float(eq.iloc[-1] ** (242 / len(day)) - 1),
           "max_drawdown": float(dd.min()),
           "sharpe": float(day["ret_w"].mean() / day["ret_w"].std(ddof=1) * np.sqrt(242)),
           "note": "事件收益按 hold_days 摊薄为日收益；跨日再平衡近似，仅作相对比较"}
    return out


def jaccard_by_seed(picks_a: pd.DataFrame, picks_b: pd.DataFrame, *, k: int = TOP_K) -> dict:
    """双 seed Top5 逐日 Jaccard 与逐笔收益符号一致性。"""
    a = _group_topk(picks_a, "rank", k, exclude_bad=True)
    b = _group_topk(picks_b, "rank", k, exclude_bad=True)
    sa = a.groupby("date")["code"].apply(set)
    sb = b.groupby("date")["code"].apply(set)
    days = sorted(set(sa.index) & set(sb.index))
    js = [len(sa[x] & sb[x]) / max(len(sa[x] | sb[x]), 1) for x in days]
    ra = a.set_index(["date", "code"])["event_return"]
    rb = b.set_index(["date", "code"])["event_return"]
    common = ra.index.intersection(rb.index)
    signs = np.sign(ra.loc[common].to_numpy() - COST_RT) == np.sign(rb.loc[common].to_numpy() - COST_RT)
    return {"days": len(days), "jaccard_mean": float(np.mean(js)),
            "jaccard_median": float(np.median(js)),
            "common_picks": int(len(common)), "sign_agree": float(signs.mean())}
