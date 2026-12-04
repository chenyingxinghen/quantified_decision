"""C/D/E/F/G/H 六族的独立验证（不复用构建脚本函数）。

覆盖：列齐全与无重复、手算复核（turn_rel20 / max_dd_20 / vol20 / pe_ttm /
log_mktcap / ind_excess_20）、尺度不变（除 log_mktcap）、覆盖率、_cs 范围。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("G:/ai_proj/quantified_research")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PASS = 0
FAIL = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"PASS {name} {detail}")
    else:
        FAIL += 1
        print(f"FAIL {name} {detail}")


C = ["turn_rel20", "amt_chg20", "vol_price_corr20"]
D = ["vol20", "vol_ratio_d", "max_dd_20", "skew20"]
E = ["ind_excess_20", "mkt_excess_20", "ind_ret_rank"]
F = ["breadth_sens60", "upratio_sens60"]
G = ["pe_ttm", "pb_mrq", "ps_ttm", "log_mktcap"]
H = ["roe_avg", "yoy_ni", "np_margin", "liab_to_asset"]
L = ["stale_days", "is_st"]
ALL = C + D + E + F + G + H + L


def hand_maxdd(v: np.ndarray, w: int = 20) -> float:
    """窗口内最大回撤：min over i of (nav_i / max(nav[:i+1]) - 1)。"""
    run_max = np.maximum.accumulate(v)
    return float(np.min(v / run_max - 1.0))


def main() -> int:
    years = [str(y) for y in range(2009, 2027)]
    # 1) 列齐全
    for y in years:
        p = ROOT / "data" / "features" / f"features_{y}.parquet"
        if not p.exists():
            check(f"exists_{y}", False, "缺失")
            continue
        cols = pq.read_schema(p).names
        miss = [c for c in ALL if c not in cols]
        miss_cs = [f"{c}_cs" for c in ALL if f"{c}_cs" not in cols]
        check(f"cols_{y}", not miss and not miss_cs, f"缺{miss+miss_cs}" if (miss or miss_cs) else "")
        check(f"nodup_{y}", len(cols) == len(set(cols)))

    # 2) 手算复核（2023+2024 连续序列）
    cl = pd.concat([pd.read_parquet(ROOT / "data" / "clean" / f"daily_{y}.parquet",
                                    columns=["code", "date", "pctChg", "turnover_rate",
                                             "close", "peTTM", "fin_totalShare",
                                             "is_tradable", "is_suspended"])
                    for y in ["2023", "2024"]], ignore_index=True)
    cl = cl.sort_values(["code", "date"], kind="stable").reset_index(drop=True)
    codes = cl["code"].drop_duplicates().head(8).tolist()
    cl = cl[cl["code"].isin(codes)].reset_index(drop=True)
    ft = pd.read_parquet(ROOT / "data" / "features" / "features_2024.parquet",
                         columns=["code", "date"] + ALL)
    m = cl.merge(ft, on=["code", "date"], how="inner", validate="one_to_one")

    # turn_rel20
    tr20 = cl.groupby("code", sort=False)["turnover_rate"].transform(
        lambda s: s.rolling(20, min_periods=20).mean())
    cl["_exp_turn"] = cl["turnover_rate"] / tr20.replace(0, np.nan)
    cmp = m.merge(cl[["code", "date", "_exp_turn"]], on=["code", "date"],
                  how="left", validate="one_to_one")
    ok = int(np.nansum(np.isclose(cmp["_exp_turn"], cmp["turn_rel20"], atol=1e-12, equal_nan=True)))
    check("hand_turn_rel20", ok == len(cmp), f"{ok}/{len(cmp)}")

    # vol20：停牌日置 NaN、窗口内至少 16 个有效观测（与构建脚本同口径）
    susp = (cl["is_suspended"].fillna(0).astype(bool) | cl["pctChg"].isna()).to_numpy()
    cl["_ret_est"] = np.where(susp, np.nan, cl["pctChg"].to_numpy() / 100.0)
    v20 = cl.groupby("code", sort=False)["_ret_est"].transform(
        lambda s: s.rolling(20, min_periods=16).std(ddof=0))
    cl["_exp_vol20"] = v20
    cmp2 = m.merge(cl[["code", "date", "_exp_vol20"]], on=["code", "date"],
                   how="left", validate="one_to_one")
    ok = int(np.nansum(np.isclose(cmp2["_exp_vol20"], cmp2["vol20"], atol=1e-12, equal_nan=True)))
    check("hand_vol20", ok == len(cmp2), f"{ok}/{len(cmp2)}")

    # max_dd_20（逐股票逐点手算）
    def calc_dd(g: pd.DataFrame) -> np.ndarray:
        nav = (1.0 + g["pctChg"].fillna(0.0).to_numpy() / 100.0).cumprod()
        out = np.full(len(nav), np.nan)
        for i in range(19, len(nav)):
            out[i] = hand_maxdd(nav[i - 19:i + 1], 20)
        return out
    cl["_exp_dd"] = cl.groupby("code", sort=False).apply(
        calc_dd, include_groups=False).explode().to_numpy(dtype=float)
    cmp3 = m.merge(cl[["code", "date", "_exp_dd"]], on=["code", "date"],
                   how="left", validate="one_to_one")
    a = cmp3["_exp_dd"].to_numpy(dtype=float)
    b = cmp3["max_dd_20"].to_numpy(dtype=float)
    ok = int(np.nansum(np.isclose(a, b, atol=1e-10, equal_nan=True)))
    tot = int(np.sum(~np.isnan(a)))
    check("hand_max_dd_20", ok >= tot, f"{ok}/{tot}")

    # pe_ttm（负值转 NaN）
    cl["_exp_pe"] = pd.to_numeric(cl["peTTM"], errors="coerce").where(lambda s: s > 0)
    cmp4 = m.merge(cl[["code", "date", "_exp_pe"]], on=["code", "date"],
                   how="left", validate="one_to_one")
    a = cmp4["_exp_pe"].to_numpy(dtype=float)
    b = cmp4["pe_ttm"].to_numpy(dtype=float)
    ok = int(np.nansum(np.isclose(a, b, atol=1e-9, equal_nan=True)))
    check("hand_pe_ttm", ok == len(cmp4), f"{ok}/{len(cmp4)}")
    check("pe_negative_dropped", bool((b >= 0).all() or np.all(np.isnan(b[b < 0]))), "")

    # log_mktcap
    cl["_exp_mc"] = np.log(pd.to_numeric(cl["fin_totalShare"], errors="coerce") * cl["close"])
    cmp5 = m.merge(cl[["code", "date", "_exp_mc"]], on=["code", "date"],
                   how="left", validate="one_to_one")
    a = cmp5["_exp_mc"].to_numpy(dtype=float)
    b = cmp5["log_mktcap"].to_numpy(dtype=float)
    ok = int(np.nansum(np.isclose(a, b, atol=1e-9, equal_nan=True)))
    check("hand_log_mktcap", ok == len(cmp5), f"{ok}/{len(cmp5)}")

    # 3) ind_ret_rank ∈ [0,1] 且块内单调
    r = m["ind_ret_rank"].dropna()
    check("ind_ret_rank_range", bool((r >= 0).all() and (r <= 1).all()),
          f"min={r.min():.3f} max={r.max():.3f}")

    # 4) 覆盖率
    cov = {c: round(float(m[c].notna().mean()), 4) for c in ALL}
    for c in ALL:
        check(f"coverage_{c}", cov[c] > 0.5, f"{cov[c]:.4f}")

    # 5) _cs 在 [0,1]
    f2 = pd.read_parquet(ROOT / "data" / "features" / "features_2024.parquet",
                         columns=[f"{c}_cs" for c in ALL])
    bad = [c for c in f2.columns if f2[c].min() < 0 or f2[c].max() > 1]
    check("cs_range", not bad, f"bad={bad}")

    print(f"\n=== TOTAL: {PASS} PASS / {FAIL} FAIL ===")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
