"""四路直训点时输入：逐键对齐，原行业逐日聚合，序列不重复落盘。"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from config import models as mcfg, pipeline as cfg
from core.data.calendar import trading_calendar
from core.data.panels import rank_pool_columns
from core.models.norm import NormStats
from scripts.experiments.return_path_joint_protocol import (
    DEV, FEATURE_SHA, HISTORY, KEY, MAX_BARS, MAX_DAILY, NORM_BLOCK, NORM_ROWS,
    PATH_UNIT, TARGET_SCALE, TOP_K, TRAIN, Window,
)
from scripts.experiments.return_path_labels import BAR_COLUMNS, HORIZON, build_return_paths, return_columns

MARKET = tuple(mcfg.MARKET_BASE_FEATURES + mcfg.MARKET_EXTRA_FEATURES)
STAGE = ("close_ret", "adjusted_gap", "intraday_ret", "high_low_range", "log_volume",
         "log_amount", "log_turnover", "observed")
INDUSTRY = ("equal_ret", "ret_pop_std", "up_share", "amount_share", "mean_log_turnover",
            "log_count", "mean_range", "observed")
ASOF = ("ind_asof_date", "fin_pub_date", "lim_asof_date")
BARS = (*BAR_COLUMNS, "high", "low", "pctChg", "volume", "amount", "turnover_rate",
        "industry_name", *ASOF, "limit_is_rebuilt")


def dev_file(path: Path) -> Path:
    if cfg.DATA_DIR != cfg.ACTIVE_DATA_DIR or path.resolve() != path or not path.is_relative_to(cfg.ACTIVE_DATA_DIR):
        raise ValueError("只允许读取现役 data/ 的开发期文件")
    return path


def feature_columns() -> list[str]:
    dev_file(cfg.META_DIR / "feature_whitelist.csv")
    cols = rank_pool_columns()
    if len(cols) != 49 or hashlib.sha256("\n".join(cols).encode()).hexdigest() != FEATURE_SHA or len(MARKET) != 17:
        raise ValueError("白名单或市场输入的维度/顺序和预登记不一致")
    return cols


def read_shards(root: Path, pattern: str, cols, lo: str, hi: str) -> pd.DataFrame:
    if not TRAIN.warm <= lo <= hi <= cfg.SPLIT["val_end"]:
        raise ValueError("只允许读取本轮开发期的有界日历范围")
    frames = [pd.read_parquet(dev_file(root / f"{pattern}_{yr}.parquet"), columns=list(cols),
                              filters=[("date", ">=", lo), ("date", "<=", hi)])
              for yr in range(int(lo[:4]), int(hi[:4]) + 1)]
    result = frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)
    if not 0 < len(result) <= MAX_BARS or not result["date"].between(lo, hi).all():
        raise ValueError(f"{pattern} 的日期或规模越界")
    return result


def _nonnegative_log(a):
    return np.log1p(np.where(np.isfinite(a) & (a >= 0), a, np.nan))


def stage_values(bars):
    op, hi, lo, close, pct, vol, amt, turn = [
        bars[c].to_numpy(dtype=np.float64, na_value=np.nan)
        for c in ("open", "high", "low", "close", "pctChg", "volume", "amount", "turnover_rate")]
    valid = bars["is_suspended"].eq(0).fillna(False).to_numpy(dtype=bool, copy=True)
    for a in (op, hi, lo, close):
        valid &= np.isfinite(a) & (a > 0)
    valid &= (hi >= lo) & np.isfinite(pct) & (pct > -100)
    r = pct / 100
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        x = np.column_stack((r, (1 + r) * op / close - 1, close / op - 1, hi / lo - 1,
                             _nonnegative_log(vol), _nonnegative_log(amt), _nonnegative_log(turn)))
    valid &= np.isfinite(x[:, :4]).all(axis=1)
    x[~np.isfinite(x)] = np.nan
    return x, valid, np.where(np.isfinite(amt) & (amt >= 0), amt, np.nan)


def dense_history(day, entity, values, entities, axis):
    """按实体×市场日只存一次；缺日全零且末列掩码为 0。"""
    bank = np.zeros((entities, axis, values.shape[1] + 1), dtype=np.float32)
    bank[entity, day, :-1] = values
    bank[entity, day, -1] = 1
    return bank


def industry_history(days, ids, stage, amount, valid, industries, axis_days):
    a = pd.DataFrame({"day": days[valid], "industry": ids[valid], "r": stage[valid, 0],
                      "turn": stage[valid, 6], "range": stage[valid, 3], "amount": amount[valid]})
    market_amount = a.groupby("day")["amount"].sum(min_count=1)
    a = a.loc[a["industry"].ge(0)].copy()
    a["r2"], a["up"] = a["r"] ** 2, a["r"].gt(0)
    by = a.groupby(["day", "industry"], sort=True)
    r = by.agg(ret=("r", "mean"), r2=("r2", "mean"), up=("up", "mean"), turn=("turn", "mean"),
               count=("r", "size"), hl=("range", "mean"))
    day = r.index.get_level_values("day").to_numpy(dtype=np.int64)
    entity = r.index.get_level_values("industry").to_numpy(dtype=np.int64)
    denom = market_amount.reindex(day).to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        share = by["amount"].sum(min_count=1).to_numpy(dtype=float) / np.where(denom > 0, denom, np.nan)
    vals = np.column_stack((r["ret"], np.sqrt(np.maximum(0, r["r2"] - r["ret"] ** 2)), r["up"],
                            share, r["turn"], np.log1p(r["count"]), r["hl"]))
    return dense_history(day, entity, vals, industries, axis_days)


@dataclass
class RawWindow:
    keys: pd.DataFrame
    parts: list[slice]
    dates: pd.Index
    axis: pd.Index
    rank: np.ndarray
    stage: np.ndarray
    industry: np.ndarray
    market: np.ndarray
    stock_ids: np.ndarray
    industry_ids: np.ndarray

    def local_day(self, i: int) -> int:
        return HISTORY - 1 + i

    def coverage(self) -> dict:
        return {"days": len(self.parts), "rows": len(self.keys), "first": self.dates[0], "last": self.dates[-1],
                "axis_days": len(self.axis), "market_first": self.axis[0],
                "observed_stock_days": int(self.stage[..., -1].sum()),
                "observed_industry_days": int(self.industry[..., -1].sum()),
                "unknown_industry_candidates": int((self.industry_ids < 0).sum()),
                "groups_max": max(len(set(self.industry_ids[s]) - {-1}) for s in self.parts),
                "max_daily_rows": int(max(s.stop - s.start for s in self.parts))}


def build_inputs(bars, snapshots, market, calendar, start: str, cols) -> RawWindow:
    axis = pd.Index(calendar)
    if len(axis) < HISTORY or axis.hasnans or not axis.is_unique or not axis.is_monotonic_increasing:
        raise ValueError("历史市场日历必须严格递增且覆盖暖机")
    dates = axis[HISTORY - 1:]
    if dates[0] < start:
        raise ValueError("信号日前恰保留 59 日暖机数据")
    for f in (bars, snapshots):
        if f.duplicated(KEY).any() or f[KEY].isna().any().any():
            raise ValueError("股票日键缺失或重复")
    day = axis.get_indexer(bars["date"])
    market_index = market.set_index("date")
    if not market_index.index.is_unique:
        raise ValueError("市场日期键重复")
    market_aligned = market_index.reindex(axis)[list(MARKET)]
    market_x = market_aligned.to_numpy(dtype=np.float32, copy=True)
    if (day < 0).any() or not np.isfinite(market_x).any(axis=1).all():
        raise ValueError("行情轴错位或市场面板缺一整日")
    market_x[~np.isfinite(market_x)] = np.nan
    names = bars["industry_name"].astype("string").str.strip().replace("", pd.NA)
    values = bars["ind_asof_date"].astype("string")
    if (names.notna() & ~values.str.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}").fillna(False)).any():
        raise ValueError("有行业名但没有有效的行业时点")
    for col in ASOF:
        if bars[col].astype("string").gt(bars["date"]).fillna(False).any():
            raise ValueError(f"发现未来 {col}")
    if not bars["limit_is_rebuilt"].eq(0).fillna(False).all():
        raise ValueError("不能混入按未来整段重建的限价")
    stock, stocks = pd.factorize(bars["code"], sort=True)
    ind, industries = pd.factorize(names, sort=True)
    tradable = bars["is_tradable"].eq(1).fillna(False).to_numpy(dtype=bool)
    take = tradable & (day >= HISTORY - 1)
    candidate = bars.loc[take, KEY].copy()
    candidate["_stock"], candidate["_industry"] = stock[take], ind[take]
    a = (candidate.merge(snapshots[[*KEY, *cols]], on=KEY, validate="one_to_one")
         .sort_values(KEY, kind="stable", ignore_index=True))
    idx = dates.get_indexer(a["date"])
    if (idx < 0).any() or not a["code"].str.fullmatch(r"[0-9]{6}").fillna(False).all():
        raise ValueError("候选日历或六位证券键不符")
    n = np.bincount(idx, minlength=len(dates))
    if (n < TOP_K).any() or (n > MAX_DAILY).any():
        raise ValueError("候选未覆盖每个信号日或单日规模越界")
    edges = np.r_[0, n.cumsum()]
    parts = [slice(a, b) for a, b in zip(edges[:-1], edges[1:], strict=True)]
    x, valid, amount = stage_values(bars)
    stage = dense_history(day[valid], stock[valid], x[valid], len(stocks), len(axis))
    ibank = industry_history(day, ind, x, amount, valid & tradable, len(industries), len(axis))
    rank = a[list(cols)].to_numpy(dtype=np.float32, copy=True)
    rank[~np.isfinite(rank)] = np.nan
    return RawWindow(a[KEY], parts, dates, axis, rank, stage, ibank, market_x,
                     a["_stock"].to_numpy(copy=True), a["_industry"].to_numpy(copy=True))


def load_window(w: Window, cols, *, prefix: bool = False):
    if w not in (TRAIN, *DEV) or w.end > cfg.SPLIT["val_end"] or (w == TRAIN and w.end > cfg.SPLIT["train_end"]):
        raise ValueError("日期不属于预登记的训练或开发比较")
    dev_file(cfg.CLEAN_DIR / "market_daily.parquet")
    cal = trading_calendar()
    cal = cal[(cal >= w.warm) & (cal <= w.end)]
    if (len(cal) != w.days + HISTORY - 1 or cal[0] != w.warm
            or not cal[HISTORY - 2] < w.start <= cal[HISTORY - 1]):
        raise ValueError(f"{w.name} 暖机日历不符")
    bars = read_shards(cfg.CLEAN_DIR, "daily", BARS, w.warm, w.end)
    features = read_shards(cfg.FEATURES_DIR, "features", [*KEY, *cols], w.start, w.end)
    market = pd.read_parquet(dev_file(cfg.MARKET_FEATURE_PANEL), columns=["date", *MARKET],
                             filters=[("date", ">=", w.warm), ("date", "<=", w.end)])
    if len(bars) != w.bars or len(market) != len(cal):
        raise ValueError(f"{w.name} 行情行数或市场日轴漂移")
    raw = build_inputs(bars, features, market, cal, w.start, cols)
    if len(raw.keys) != w.rows or len(raw.parts) != w.days:
        raise ValueError(f"{w.name} 候选覆盖与只读预检不符")
    first = None
    if prefix:
        day = raw.dates[0]
        first = build_inputs(bars.loc[bars["date"].le(day)].reset_index(drop=True), features.loc[features["date"].eq(day)],
                             market.loc[market["date"].le(day)], cal[:HISTORY], w.start, cols)
        if not first.keys.equals(raw.keys.iloc[raw.parts[0]].reset_index(drop=True)):
            raise AssertionError("截断未来改变首日候选")
    return raw, first, bars[list(BAR_COLUMNS)]


def aligned_paths(raw: RawWindow, bars, window: Window) -> np.ndarray:
    labels = build_return_paths(bars, raw.axis, start=window.start, end=window.end, label_end=window.end)
    panel = raw.keys.merge(labels, on=KEY, how="left", validate="one_to_one", indicator=True)
    if not panel["_merge"].eq("both").all() or not panel[KEY].equals(raw.keys):
        raise AssertionError("标签不是候选键的保序左连接")
    truth = panel[return_columns()].to_numpy(dtype=np.float64)
    for h in range(1, HORIZON + 1):
        if np.isfinite(truth[raw.parts[-h - 1].start:, h - 1]).any():
            raise AssertionError("标签越过本窗口的成熟截止日")
    return truth


@dataclass
class Targets:
    q: np.ndarray
    y: np.ndarray
    mask: np.ndarray
    steps: list[int]


def make_targets(raw: RawWindow, truth: np.ndarray) -> Targets:
    valid = np.isfinite(truth)
    terminal = valid[:, -1]
    r7 = pd.Series(truth[:, -1]).where(terminal)
    pct = r7.groupby(raw.keys["date"], sort=False).rank(pct=True).to_numpy()
    q = np.where(terminal, np.exp(TARGET_SCALE * (pct - 1.0)), 0).astype(np.float32)
    steps = []
    for i, s in enumerate(raw.parts):
        count = int(terminal[s].sum())
        if 0 < count < TOP_K:
            raise ValueError("有 R_7 的训练日不足 5 个成熟标签")
        if count:
            q[s] /= q[s].sum()
        if valid[s].any():
            steps.append(i)
    return Targets(q, np.where(valid, truth / PATH_UNIT, 0).astype(np.float32), valid, steps)


def fit_norms(raw: RawWindow, target: Targets) -> dict[str, NormStats]:
    if not target.steps or not target.mask[:, -1].any():
        raise ValueError("无成熟训练样本")
    last = raw.local_day(target.steps[-1]) + 1
    stage = raw.stage[:, :last]
    industry = raw.industry[:, :last]
    pools = {"rank": raw.rank[target.mask[:, -1]], "stage": stage[stage[..., -1] > 0, :-1],
             "industry": industry[industry[..., -1] > 0, :-1], "market": raw.market[:last]}
    out = {}
    for name, a in pools.items():
        if len(a) > NORM_ROWS:
            a = a[np.linspace(0, len(a) - 1, NORM_ROWS, dtype=np.int64)]
        if not len(a) or not np.isfinite(a).any(axis=0).all():
            raise ValueError(f"归一化缺少有效训练数据：{name}")
        out[name] = NormStats.fit(a)
    return out


def normalize_bank(x, n: NormStats) -> np.ndarray:
    out = np.zeros_like(x)
    known = x[..., -1] > 0
    out[known, :-1] = n.transform(x[known, :-1], block=NORM_BLOCK)
    out[..., -1] = known
    return out


class DeviceWindow:
    """小型紧凑时间库只搬一次；每一步只 gather 当前日的完整截面。"""
    def __init__(self, raw: RawWindow, norms: dict[str, NormStats], device):
        self.raw = raw
        self.rank = torch.as_tensor(norms["rank"].transform(raw.rank, block=NORM_BLOCK), device=device)
        self.stage = torch.as_tensor(normalize_bank(raw.stage, norms["stage"]), device=device)
        self.industry = torch.as_tensor(normalize_bank(raw.industry, norms["industry"]), device=device)
        self.market = torch.as_tensor(norms["market"].transform(raw.market, block=NORM_BLOCK), device=device)
        self.stock = torch.as_tensor(raw.stock_ids[:, None], device=device)
        self.idx = torch.arange(len(raw.axis), device=device)
        self.groups = []
        local_member = np.empty_like(raw.industry_ids)
        for s in raw.parts:
            v = raw.industry_ids[s]
            known = v >= 0
            groups = np.unique(v[known])
            local_member[s] = np.where(known, np.searchsorted(groups, v), len(groups))
            self.groups.append(torch.as_tensor(groups[:, None], device=device))
        self.member = torch.as_tensor(local_member, device=device)

    def inputs(self, i: int, arm: str):
        s = self.raw.parts[i]
        if arm == "rank":
            return (self.rank[s],)
        d = self.raw.local_day(i)
        history = self.idx[d - HISTORY + 1:d + 1]
        return (self.rank[s], self.stage[self.stock[s], history], self.industry[self.groups[i], history],
                self.member[s], self.market[d - HISTORY + 1:d + 1])
