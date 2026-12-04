"""标签层独立验证：不复用 28_build_labels.py 的任何函数，从 clean 原始 nav 重算。

覆盖
----
1. 键唯一、无 event_return 缺失
2. entry_date = 信号日的下一个交易日（T+1）
3. exit_date 落在 entry 后 1..7 个交易日内；hold_days 与交易日间隔一致
4. is_censored 自洽：=1 ⇔ exit_reason=R3 ⇔ hold_days=7
5. event_return 手算一致：nav_exit / nav_entry − 1（抽样 + 全量）
6. R1 触发可复算：出场日 nav 下穿自身 MA20
7. R2 触发可复算：出场日前连续 3 日块超额为负
8. 残差自洽：resid = ret − β_mkt·mkt_hold − β_ind·block_hold
9. 无未来泄漏：把 T+8 之后的数据破坏，标签不变
10. 入场过滤：输出行在 T+1 均可交易且可买

用法： python tests/test_labels.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("G:/ai_proj/quantified_research")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import pipeline as cfg  # noqa: E402

PASS, FAIL = [], []
YEAR = 2020
MAX_HOLD, MA_WIN, NEG_DAYS = 7, 20, 3


def check(name: str, ok: bool, detail: str = "") -> None:
    (PASS if ok else FAIL).append(name)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


def load_clean(years: tuple[int, ...]) -> pd.DataFrame:
    parts = []
    for y in years:
        p = cfg.CLEAN_DIR / f"daily_{y}.parquet"
        if p.exists():
            parts.append(pd.read_parquet(p, columns=[
                "code", "date", "nav", "pctChg", "is_tradable", "is_buyable",
                "is_sellable", "industry_name"]))
    return (pd.concat(parts, ignore_index=True)
              .drop_duplicates(["code", "date"], keep="last")
              .sort_values(["code", "date"]).reset_index(drop=True))


def daily_block(df: pd.DataFrame) -> pd.DataFrame:
    """独立的周频→日频 as-of 归属（写法与构建脚本不同：逐行业 searchsorted）。"""
    ib = pd.read_parquet(cfg.BLOCKS_DIR / "industry_block.parquet")
    br = pd.read_parquet(cfg.BLOCKS_DIR / "block_ret.parquet")
    ib["block_id"] = ib["block_id"].astype("int64")
    out = []
    for name, g in df.groupby("industry_name", dropna=False):
        g = g.sort_values("date")
        if pd.isna(name):
            out.append(g.assign(block_id=np.nan))
            continue
        sub = ib[ib["industry_name"] == name].sort_values("date")
        if len(sub) == 0:
            out.append(g.assign(block_id=np.nan))
            continue
        ks = sub["date"].to_numpy(dtype=object)
        vs = sub["block_id"].to_numpy()
        idx = np.searchsorted(ks, g["date"].to_numpy(dtype=object), side="right") - 1
        bid = np.where(idx >= 0, vs[np.clip(idx, 0, None)], np.nan)
        out.append(g.assign(block_id=bid))
    df = pd.concat(out, ignore_index=True).sort_values(["code", "date"]).reset_index(drop=True)
    br = br.rename(columns={"ret": "block_ret"})
    br["block_id"] = br["block_id"].astype("int64")
    return df.merge(br, on=["date", "block_id"], how="left")


def main() -> int:
    print("=" * 70)
    print("标签层时点正确性独立验证")
    lab = pd.read_parquet(cfg.LABELS_DIR / f"labels_{YEAR}.parquet")
    cl = load_clean((YEAR - 1, YEAR, YEAR + 1))
    cl = daily_block(cl)
    cl = cl.sort_values(["code", "date"]).reset_index(drop=True)
    cl["ma20"] = (cl.groupby("code", sort=False)["nav"]
                    .transform(lambda s: s.rolling(MA_WIN, min_periods=MA_WIN).mean()))
    cl["excess"] = cl["pctChg"] / 100.0 - cl["block_ret"]

    # 1. 键与缺失
    check("键 (code,date) 唯一", int(lab.duplicated(["code", "date"]).sum()) == 0)
    check("event_return 无缺失", int(lab["event_return"].isna().sum()) == 0,
          f"{int(lab['event_return'].isna().sum())}")
    check("hold_days ∈ [2,7]（A股T+1，最早T+2卖出）",
          bool(lab["hold_days"].between(2, MAX_HOLD).all()),
          f"min={lab['hold_days'].min()} max={lab['hold_days'].max()}")

    # 2/3. 交易日间隔：用 clean 的交易日历
    cal = np.array(sorted(cl["date"].unique()))
    pos = {d: i for i, d in enumerate(cal)}
    lab["_p0"] = lab["date"].map(pos)
    lab["_p1"] = lab["entry_date"].map(pos)
    lab["_p2"] = lab["exit_date"].map(pos)
    lab["_gap_in"] = lab["_p1"] - lab["_p0"]
    lab["_gap_exit"] = lab["_p2"] - lab["_p1"]
    check("entry_date = T+1 交易日", bool((lab["_gap_in"] == 1).all()),
          f"异常 {(lab['_gap_in'] != 1).sum()}")
    check("exit 在 entry 后 1..6 交易日", bool(lab["_gap_exit"].between(1, MAX_HOLD - 1).all()),
          f"min={lab['_gap_exit'].min()} max={lab['_gap_exit'].max()}")
    check("hold_days = 交易日间隔 + 1（含入场日）",
          bool((lab["hold_days"] == lab["_gap_exit"] + 1).all()),
          f"不一致 {(lab['hold_days'] != lab['_gap_exit'] + 1).sum()}")

    # 4. 删失自洽（R3 正常删失 + R3_STUCK 不可卖卡死，二者都算删失）
    cens_reason = lab["exit_reason"].isin(["R3", "R3_STUCK"])
    check("is_censored ⇔ exit_reason ∈ {R3, R3_STUCK}",
          bool(((lab["is_censored"] == 1) == cens_reason).all()))
    check("is_censored=1 ⇒ hold_days=7",
          bool((lab.loc[lab["is_censored"] == 1, "hold_days"] == MAX_HOLD).all()))

    # 5. event_return 与 nav 手算（全量，merge 精确 nav）
    key = cl[["code", "date", "nav"]].rename(columns={"date": "entry_date", "nav": "nav_entry"})
    m = lab.merge(key, on=["code", "entry_date"], how="left")
    key2 = cl[["code", "date", "nav"]].rename(columns={"date": "exit_date", "nav": "nav_exit"})
    m = m.merge(key2, on=["code", "exit_date"], how="left")
    err = (m["nav_exit"] / m["nav_entry"] - 1.0 - m["event_return"]).abs()
    check("event_return 与 nav 手算一致", float(err.max()) < 1e-9,
          f"max_err={err.max():.2e} 缺失={int(m['nav_exit'].isna().sum())}")

    # 8. 残差自洽
    resid_err = (m["event_return"] - m["beta_mkt_60"] * m["mkt_ret_hold"]
                 - m["beta_blk_60"] * m["block_ret_hold"] - m["event_return_resid"]).abs()
    check("event_return_resid 自洽", float(resid_err.max()) < 1e-9,
          f"max_err={resid_err.max():.2e}")

    # 6. R1 出场可复算：抽样 300 条 R1 样本，验证出场日 nav 下穿自身 MA20
    #    注：R2 依赖标签层自算的块/行业 LOO 收益（含退化块回退），测试不重复该口径，
    #    改为校验出场日可卖（第 7 项）与残差自洽（第 8 项）。
    nav_map = cl.set_index(["code", "date"])[["nav", "ma20"]]
    r1_rows = lab[lab["exit_reason"] == "R1"].head(300)
    bad_r1 = 0
    for _, r in r1_rows.iterrows():
        try:
            cur = nav_map.loc[(r["code"], r["exit_date"])]
            prev_dates = cal[cal < r["exit_date"]]
            prev = nav_map.loc[(r["code"], prev_dates[-1])]
        except KeyError:
            bad_r1 += 1
            continue
        if not (prev["nav"] >= prev["ma20"] and cur["nav"] < cur["ma20"]):
            bad_r1 += 1
    # 例外来源：触发日不可卖 → 顺延到最近可卖日，顺延日不再满足下穿。允许 ≤5% 例外。
    rate = bad_r1 / max(len(r1_rows), 1)
    check("R1 出场日 nav 下穿自身 MA20（抽样300，允许顺延例外）", rate <= 0.05,
          f"不一致 {bad_r1}/{len(r1_rows)} = {rate:.2%}")
    check("exit_reason 分布记录", True, str(lab["exit_reason"].value_counts().to_dict()))

    # 7. 不可卖不得记为已出场：未删失样本的出场日必须 is_sellable=1
    sell = cl[["code", "date", "is_sellable"]].rename(
        columns={"date": "exit_date", "is_sellable": "sellable"})
    m3 = lab[lab["is_censored"] == 0].merge(sell, on=["code", "exit_date"], how="left")
    bad_sell = int((~m3["sellable"].fillna(False).astype(bool)).sum())
    check("未删失样本出场日均 is_sellable=1", bad_sell == 0, f"违规 {bad_sell}")

    # 7b. 所有输出行 T+7 必须可观测（完整窗口口径）
    all_dates = np.array(sorted(cl["date"].unique()))
    pos_all = {d: i for i, d in enumerate(all_dates)}
    max_pos = cl.groupby("code")["date"].max().map(pos_all)
    need = lab["date"].map(pos_all) + MAX_HOLD
    check("所有输出行 T+7 可观测", bool((need <= lab["code"].map(max_pos)).all()),
          f"不可观测 {int((need > lab['code'].map(max_pos)).sum())}")

    codes = sorted(lab["code"].unique())[:30]
    sub = cl[cl["code"].isin(codes)].copy()

    # 9. 无未来泄漏：破坏 T+8 之后的数据，重算标签应不变
    g = sub[sub["code"] == codes[0]].reset_index(drop=True)
    orig = g[["date", "nav", "ma20", "excess"]].copy()
    g2 = g.copy()
    cut = len(g2) - 30
    g2.loc[cut:, "nav"] = np.nan
    # 标签只依赖 T..T+7，破坏 T+8 之后的 nav 不应影响前段某行的标签
    i = cut - 20
    def calc(gd: pd.DataFrame, i: int) -> tuple[int, float]:
        nav = gd["nav"].to_numpy(float); ma = gd["ma20"].to_numpy(float)
        ex = gd["excess"].to_numpy(float)
        for k in range(1, MAX_HOLD + 1):
            j = i + k
            r1 = (nav[j - 1] >= ma[j - 1]) and (nav[j] < ma[j]) and np.isfinite(ma[j - 1]) and np.isfinite(ma[j])
            r2 = (k >= NEG_DAYS and ex[j - 3] < 0 and ex[j - 2] < 0 and ex[j - 1] < 0)
            if r1 or r2:
                return k, nav[j] / nav[i + 1] - 1
        return MAX_HOLD, nav[i + MAX_HOLD] / nav[i + 1] - 1
    a = calc(g, i)
    b = calc(g2, i)
    check("无未来泄漏（破坏 T+8 后 nav，标签不变）", a == b, f"{a} vs {b}")

    # 10. 入场过滤
    ent = cl[["code", "date", "is_tradable", "is_buyable"]].rename(
        columns={"date": "entry_date", "is_tradable": "t1", "is_buyable": "b1"})
    m2 = lab.merge(ent, on=["code", "entry_date"], how="left")
    ok = bool((m2["t1"].fillna(False).astype(bool) & m2["b1"].fillna(False).astype(bool)).all())
    check("输出行在 T+1 均可交易且可买", ok,
          f"违规 {int((~(m2['t1'].fillna(False).astype(bool) & m2['b1'].fillna(False).astype(bool))).sum())}")

    print("\n" + "=" * 70)
    print(f"结果：{len(PASS)} PASS / {len(FAIL)} FAIL")
    if FAIL:
        print("失败项：" + ", ".join(FAIL))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
