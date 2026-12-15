"""构建交易块（共动聚类）——标签层 R2 基准与 L1 题材层的前置。

设计依据：01 §1.2「不用 434 行政行业手工聚合，改用收益共动性数据驱动聚类」。

做法（严格 as-of，无前视）：
1. 行业等权日收益：按 (date, industry_name) 对 is_tradable=1 的 pctChg 取等权均值。
2. 每周最后一个交易日，用**截至该日**的过去 60 日行业收益：
   - 先对市场等权收益做窗口内 OLS，取**残差**（剥离市场共同成分）；
   - 对残差相关矩阵做 **complete linkage** 聚类，阈值 **0.25**（残差相关）。
   - 2026-12-03 修订（两次）：原 single linkage + 原始收益相关 0.85 有链式效应——
     实测 2019 年最大块吃掉 61/82 行业（74%）、2015 年 62/75（83%），块收益退化为
     市场收益、β_blk 不可识别。改用 complete 后仍过碎（行业收益被市场因子支配，
     complete 高阈值下几乎每行业一块，块大小中位 1）。最终改为**剥离市场后对残差聚类**：
     2020 年残差相关中位 0.006、p90 0.23，阈值 0.25 下块数 30~40、最大块 8~12%、
     块大小中位 2~3，符合设计预期。
3. **单块上限**：若某块行业数 > 25% 当日有效行业，对该块子矩阵递归再切（complete），
   防止个别窗口再次退化为大块。
4. 该周算出的归属 **从下一个交易日才开始生效**，直到下一次更新（避免周内前视）。
5. 块等权收益 = 块内各行业等权收益的均值。
6. 个股块归属 = 其行政行业（as-of）所属的块（简化版：行业→块继承给成分股）。

输出：
- data/blocks/industry_block.parquet  （date, industry_name, block_id）
- data/blocks/block_ret.parquet       （date, block_id, ret, n_ind）
- data/_meta/blocks_report.json

说明：行业→块继承是设计允许的简化（01 §1.2 原文为"个股按与块净值相关归属"，
本版先用行政行业继承，显著更省且同样因果；个股级细分留作后续 S1 升级项）。

用法： python scripts/pipeline/build_blocks.py [--years 2024] [--corr 0.85]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import pipeline as cfg  # noqa: E402
from core.data import io as common  # noqa: E402

LOG = common.get_logger("blocks", "build_blocks.log")
LOOKBACK = 60
MIN_OBS = 40          # 相关计算所需最少重叠交易日


def load_industry_returns(years: list[str]) -> pd.DataFrame:
    """行业等权日收益矩阵：index=date, columns=industry_name。"""
    frames = []
    for y in years:
        p = cfg.CLEAN_DIR / f"daily_{y}.parquet"
        d = pd.read_parquet(p, columns=["date", "industry_name", "pctChg", "is_tradable"])
        d = d[(d["is_tradable"] == 1) & d["industry_name"].notna() & d["pctChg"].notna()]
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d["ret"] = d["pctChg"] / 100.0
    g = d.groupby(["date", "industry_name"], sort=False)["ret"].mean().unstack("industry_name")
    return g.sort_index()


def load_market_returns() -> pd.Series:
    mk = pd.read_parquet(cfg.CLEAN_DIR / "market_daily.parquet",
                         columns=["date", "mkt_ret_ew"]).set_index("date")["mkt_ret_ew"]
    return mk


def residualize(win: pd.DataFrame, mkt: pd.Series) -> pd.DataFrame:
    """窗口内逐行业对市场做 OLS，返回残差矩阵（只用窗口内数据，因果）。"""
    mm = mkt.reindex(win.index).to_numpy(dtype="float64")
    mm = np.where(np.isfinite(mm), mm, 0.0)
    R = win.to_numpy(dtype="float64")
    out = np.full_like(R, np.nan)
    for j in range(R.shape[1]):
        y = R[:, j]
        ok = np.isfinite(y)
        if ok.sum() < MIN_OBS:
            continue
        x, z = mm[ok], y[ok]
        xc, zc = x - x.mean(), z - z.mean()
        denom = float(xc @ xc)
        b = float(xc @ zc) / denom if denom > 0 else 0.0
        out[ok, j] = zc - b * xc
    return pd.DataFrame(out, index=win.index, columns=win.columns)


def _hclust_labels(corr: np.ndarray, corr_thr: float, method: str) -> np.ndarray:
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    c = np.nan_to_num(corr, nan=0.0)
    np.fill_diagonal(c, 1.0)
    dist = np.clip(1.0 - (c + c.T) / 2.0, 0.0, None)
    np.fill_diagonal(dist, 0.0)
    z = linkage(squareform(dist, checks=False), method=method)
    return fcluster(z, t=1.0 - corr_thr, criterion="distance")


def cluster_one(corr: np.ndarray, industries: list[str], corr_thr: float = 0.85,
                method: str = "complete", max_share: float = 0.25) -> dict:
    """层次聚类 + 单块上限。返回 industry→block_id（局部编号）。

    对超过 `max_share × 行业数` 的块递归再切（同一 method），避免退化大块。
    """
    c = np.nan_to_num(corr, nan=0.0)
    np.fill_diagonal(c, 1.0)
    lab = _hclust_labels(c, corr_thr, method)
    max_size = max(2, int(np.ceil(max_share * len(industries))))

    # 递归切超限块
    def _split(idx: np.ndarray) -> list[np.ndarray]:
        if len(idx) <= max_size:
            return [idx]
        sub = c[np.ix_(idx, idx)]
        n_sub = min(len(idx), max(2, int(np.ceil(len(idx) / max_size))))
        from scipy.cluster.hierarchy import fcluster, linkage
        from scipy.spatial.distance import squareform
        d = np.clip(1.0 - (sub + sub.T) / 2.0, 0.0, None)
        np.fill_diagonal(d, 0.0)
        z = linkage(squareform(d, checks=False), method="complete")
        sl = fcluster(z, t=n_sub, criterion="maxclust")
        out: list[np.ndarray] = []
        for j in np.unique(sl):
            out.extend(_split(idx[sl == j]))
        return out

    groups: list[np.ndarray] = []
    for l in np.unique(lab):
        groups.extend(_split(np.flatnonzero(lab == l)))

    mapping: dict[str, int] = {}
    for gid, members in enumerate(groups, start=1):
        for i in members:
            mapping[industries[i]] = gid
    return mapping


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="*", default=None)
    ap.add_argument("--corr", type=float, default=0.25,
                    help="残差相关聚类阈值（剥离市场后）")
    ap.add_argument("--method", default="complete", choices=["single", "average", "complete"],
                    help="层次聚类连接方式（默认 complete，避免链式大块）")
    ap.add_argument("--max-share", type=float, default=0.25,
                    help="单块行业数上限占当日有效行业的比例")
    ap.add_argument("--no-demean", action="store_true",
                    help="不剥离市场因子（默认剥离）")
    args = ap.parse_args()

    t0 = time.time()
    cfg.BLOCKS_DIR.mkdir(parents=True, exist_ok=True)
    all_years = sorted(f.stem.split("_")[1] for f in cfg.CLEAN_DIR.glob("daily_*.parquet"))
    years = args.years or all_years

    ind_ret = load_industry_returns(years)
    mkt = load_market_returns()
    demean = not args.no_demean
    LOG.info("行业等权收益 %d 日 × %d 行业，%s ~ %s；剥离市场=%s",
             ind_ret.shape[0], ind_ret.shape[1], ind_ret.index.min(), ind_ret.index.max(), demean)

    # 每周最后一个交易日作为聚类点
    dates = pd.Index(ind_ret.index.astype(str))
    wk = pd.to_datetime(dates).to_period("W")
    week_last = pd.Series(dates, index=wk).groupby(level=0).last()

    rows = []
    n_blocks_hist = []
    max_block_hist = []
    within_hist = []
    n_ind_hist = []
    prev_map: dict[str, int] = {}      # 上一周 industry -> block_id（跨周继承，保证 ID 连续）
    next_id = 0
    for wend in week_last.values:
        idx = dates.get_loc(wend)
        if idx < LOOKBACK - 1:
            continue
        win = ind_ret.iloc[idx - LOOKBACK + 1: idx + 1]
        win = win.loc[:, win.notna().sum() >= MIN_OBS]
        if win.shape[1] < 2:
            continue
        feat = residualize(win, mkt) if demean else win
        corr = feat.corr(min_periods=MIN_OBS).to_numpy()
        raw = cluster_one(corr, list(win.columns), args.corr,
                          method=args.method, max_share=args.max_share)
        sizes = pd.Series(list(raw.values())).value_counts()
        max_block_hist.append(int(sizes.max()))
        n_ind_hist.append(int(win.shape[1]))
        labels = np.array([raw[i] for i in win.columns])
        within = []
        for l in np.unique(labels):
            pos = np.flatnonzero(labels == l)
            if len(pos) > 1:
                sub = corr[np.ix_(pos, pos)]
                within.append(sub[np.triu_indices(len(pos), 1)].mean())
        within_hist.append(float(np.mean(within)) if within else np.nan)

        # ---- 跨周 ID 继承：每个新块按与上周行业重叠度继承旧 ID；无重叠则分配新 ID ----
        if not prev_map:
            aligned = {ind: lab for ind, lab in raw.items()}
            next_id = max(aligned.values()) + 1
        else:
            groups: dict[int, list[str]] = {}
            for ind, lab in raw.items():
                groups.setdefault(lab, []).append(ind)
            aligned, used = {}, set()
            for lab, inds in sorted(groups.items(), key=lambda x: -len(x[1])):
                votes = {}
                for i in inds:
                    if i in prev_map:
                        votes[prev_map[i]] = votes.get(prev_map[i], 0) + 1
                chosen = None
                if votes:
                    best = max(votes.items(), key=lambda x: x[1])[0]
                    if best not in used:
                        chosen = best
                if chosen is None:
                    while next_id in used or next_id in set(prev_map.values()):
                        next_id += 1
                    chosen = next_id
                    next_id += 1
                for i in inds:
                    aligned[i] = chosen
                used.add(chosen)
        prev_map = aligned
        n_blocks_hist.append(len(set(aligned.values())))
        # 生效日 = 下一个交易日；若已是最后一日则无后续
        if idx + 1 < len(dates):
            eff = dates[idx + 1]
            for ind, b in aligned.items():
                rows.append({"date": eff, "industry_name": ind, "block_id": b})

    ib = pd.DataFrame(rows)
    if ib.empty:
        LOG.error("无块归属产出")
        return 1
    ib = ib.sort_values(["date", "industry_name"]).reset_index(drop=True)
    LOG.info("块归属 %d 行，覆盖 %d 个生效日；块数 中位=%.0f 最小=%d 最大=%d",
             len(ib), ib["date"].nunique(), np.median(n_blocks_hist),
             min(n_blocks_hist), max(n_blocks_hist))

    # 块等权收益：按 date × block 求行业收益均值
    ind_long = ind_ret.stack(future_stack=True).rename("ret").reset_index()
    ind_long.columns = ["date", "industry_name", "ret"]
    ind_long["date"] = ind_long["date"].astype(str)
    merged = ind_long.merge(ib, on=["date", "industry_name"], how="left")
    # 归属只在块表覆盖日存在；其余日子按前向填充（as-of）
    ib_full = ib.copy()
    all_dates = pd.Index(sorted(ind_long["date"].unique()))
    # 前向填充 industry→block 映射
    map_wide = ib_full.pivot_table(index="date", columns="industry_name",
                                   values="block_id", aggfunc="first")
    map_wide = map_wide.reindex(all_dates).ffill()
    ind_long["block_id"] = map_wide.stack(future_stack=True).reindex(
        pd.MultiIndex.from_arrays([ind_long["date"], ind_long["industry_name"]])).to_numpy()
    ind_long = ind_long.dropna(subset=["block_id"])
    br = ind_long.groupby(["date", "block_id"], sort=True)["ret"].agg(["mean", "count"])
    br = br.reset_index().rename(columns={"mean": "ret", "count": "n_ind"})

    ib.to_parquet(cfg.BLOCKS_DIR / "industry_block.parquet",
                  engine="pyarrow", compression="zstd", index=False)
    br.to_parquet(cfg.BLOCKS_DIR / "block_ret.parquet",
                  engine="pyarrow", compression="zstd", index=False)

    # 稳定性：相邻生效日之间行业归属变动比例
    eff_dates = sorted(ib["date"].unique())
    chg = []
    for a, b in zip(eff_dates[:-1], eff_dates[1:]):
        ma = ib[ib.date == a].set_index("industry_name")["block_id"]
        mb = ib[ib.date == b].set_index("industry_name")["block_id"]
        common_idx = ma.index.intersection(mb.index)
        if len(common_idx):
            # 用"同块内其他行业集合"判断更稳：这里用块标签重编号后的纯度近似
            same = (ma[common_idx] == mb[common_idx]).mean()
            chg.append(float(same))
    report = {
        "years": years, "corr_threshold": args.corr, "lookback": LOOKBACK,
        "linkage": args.method, "max_share": args.max_share, "demean_market": demean,
        "n_industries": int(ind_ret.shape[1]),
        "n_dates": int(ind_ret.shape[0]),
        "n_block_rows": int(len(ib)), "n_effective_dates": int(len(eff_dates)),
        "blocks_median": float(np.median(n_blocks_hist)),
        "blocks_min": int(min(n_blocks_hist)), "blocks_max": int(max(n_blocks_hist)),
        "max_block_industries_median": float(np.median(max_block_hist)),
        "max_block_share_median": float(np.median(
            np.array(max_block_hist) / np.array(n_ind_hist))) if n_ind_hist else None,
        "within_corr_median": float(np.nanmedian(within_hist)) if within_hist else None,
        "adjacent_label_same_rate_median": float(np.median(chg)) if chg else None,
        "note": f"{args.method} linkage, {'市场残差' if demean else '原始收益'}相关, "
                f"阈值 {args.corr}, 单块上限 {args.max_share:.0%}；"
                "归属下一交易日生效；个股按行政行业继承块",
        "elapsed_s": round(time.time() - t0, 1),
    }
    (cfg.META_DIR / "blocks_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    common.write_manifest("blocks", report)
    LOG.info("完成：%d 块归属行 / %d 生效日 / 块数中位 %.0f，耗时 %.1fs",
             len(ib), len(eff_dates), np.median(n_blocks_hist), time.time() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
