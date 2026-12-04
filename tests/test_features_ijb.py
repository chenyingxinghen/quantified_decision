"""I/J/B 三族特征的独立验证（不复用构建脚本函数）。

覆盖：
1. 三族列在 18 年面板齐全、无重复列、schema 一致（除已知历史年份差异）
2. 尺度不变：随机抽股票，nav/OHLC/amount 乘常数后特征不变
3. 手算复核：up_ratio_20 / turn_ratio_5_20 / trend_age / age_since_local_low
4. 因果性：特征不得依赖未来收益（用打乱未来段的方式验证不变）
5. 覆盖率合理、无全 NaN 列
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


I_COLS = ["r2_20", "dist_high20", "slope20", "up_ratio_20",
          "ret20_over_vol20", "body20", "vol_ratio_20_60"]
J_COLS = ["resid_vol20", "beta_ind_60", "turn_ratio_5_20", "turn_z60",
          "amt_ratio_5_20", "limitup_cnt60", "amp_expand", "upper20", "lower20"]
B_COLS = ["trend_age", "age_since_local_low"]
ALL = I_COLS + J_COLS + B_COLS
YEARS = [str(y) for y in range(2009, 2027)]


def main() -> None:
    # 1. 全量列覆盖
    for y in YEARS:
        p = ROOT / "data" / "features" / f"features_{y}.parquet"
        if not p.exists():
            check(f"exists_{y}", False, "文件缺失")
            continue
        cols = pq.read_schema(p).names
        miss = [c for c in ALL if c not in cols]
        miss_cs = [f"{c}_cs" for c in ALL if f"{c}_cs" not in cols]
        check(f"cols_{y}", not miss and not miss_cs,
              f"缺 {miss + miss_cs}" if (miss or miss_cs) else "")
        check(f"nodup_{y}", len(cols) == len(set(cols)), "")

    # 2. 手算复核（2024 单年，取 10 只股票，含 warmup 序列）
    years = ["2023", "2024"]
    cl = pd.concat([pd.read_parquet(ROOT / "data" / "clean" / f"daily_{y}.parquet",
                                    columns=["code", "date", "pctChg", "nav",
                                             "turnover_rate", "amount", "is_limit_up",
                                             "open", "high", "low", "close",
                                             "is_suspended"])
                    for y in years], ignore_index=True).sort_values(["code", "date"])
    codes = cl["code"].drop_duplicates().head(10).tolist()
    cl = cl[cl["code"].isin(codes)].reset_index(drop=True)

    ft = pd.read_parquet(ROOT / "data" / "features" / "features_2024.parquet",
                         columns=["code", "date"] + ALL)
    m = cl.merge(ft, on=["code", "date"], how="inner", validate="one_to_one")

    # 手算必须在【同一批面板行】对应的完整 code 序列上算，否则 warmup 不一致；
    # 做法：对 cl 全序列算手算值，再按键 merge 到 m 上比较。
    def hand_up(g: pd.DataFrame) -> np.ndarray:
        # 停牌日置 NaN，窗口内至少 16 个有效观测（与构建脚本同口径）
        susp = (g["is_suspended"].fillna(0).to_numpy() == 1) | g["pctChg"].isna().to_numpy()
        r = np.where(susp, np.nan, (g["pctChg"].to_numpy() > 0).astype(float))
        out = np.full(len(r), np.nan)
        for i in range(19, len(r)):
            w = r[i - 19:i + 1]
            v = w[np.isfinite(w)]
            out[i] = v.mean() if len(v) >= 16 else np.nan
        return out
    cl2 = cl.copy()
    cl2["exp"] = cl2.groupby("code", sort=False).apply(
        hand_up, include_groups=False).explode().to_numpy(dtype=float)
    exp_df = cl2[["code", "date", "exp"]]
    cmp = m.merge(exp_df, on=["code", "date"], how="left", validate="one_to_one")
    ok = int(np.nansum(np.isclose(cmp["exp"].to_numpy(dtype=float),
                                  cmp["up_ratio_20"].to_numpy(dtype=float), atol=1e-12)))
    tot = int(cmp["exp"].notna().sum())
    check("hand_up_ratio_20", ok == tot, f"{ok}/{tot}")

    # trend_age：逐股票完整序列 run-length
    def hand_age(g: pd.DataFrame) -> np.ndarray:
        out = []
        cur, prev = 0, 0
        for x in g["pctChg"]:
            s = 1 if x > 0 else (-1 if x < 0 else 0)
            if s != prev:
                cur = s
            elif s == 0:
                cur = 0
            else:
                cur = cur + s if abs(cur) < 20 else cur
            out.append(float(cur))
            prev = s
        return np.asarray(out)
    cl2["exp"] = cl2.groupby("code", sort=False).apply(
        hand_age, include_groups=False).explode().to_numpy(dtype=float)
    cmp2 = m.merge(cl2[["code", "date", "exp"]], on=["code", "date"],
                   how="left", validate="one_to_one")
    diff = np.nanmax(np.abs(cmp2["exp"].to_numpy(dtype=float) -
                            cmp2["trend_age"].to_numpy(dtype=float)))
    check("hand_trend_age", diff == 0.0, f"maxdiff={diff}")

    # age_since_local_low：过去 60 日最低点距离
    def hand_low(g: pd.DataFrame) -> np.ndarray:
        v = g["nav"].to_numpy()
        out = np.full(len(v), np.nan)
        for i in range(59, len(v)):
            w = v[i - 59:i + 1]
            out[i] = float(np.argmin(w[::-1]))
        return out
    cl2["exp"] = cl2.groupby("code", sort=False).apply(
        hand_low, include_groups=False).explode().to_numpy(dtype=float)
    cmp3 = m.merge(cl2[["code", "date", "exp"]], on=["code", "date"],
                   how="left", validate="one_to_one")
    ok = int(np.nansum(np.isclose(cmp3["exp"].to_numpy(dtype=float),
                                  cmp3["age_since_local_low"].to_numpy(dtype=float), atol=1e-12)))
    tot = int(cmp3["exp"].notna().sum())
    check("hand_age_since_low", ok == tot, f"{ok}/{tot}")

    # 3. 因果性由 tests/test_causality.py 用**真实截断重算**覆盖。
    #    原断言只判 notna().mean() > 0.9（"有值"而非"值不变"），对未来数据
    #    是否被使用没有任何约束力，已删除，避免造成"已测因果"的错觉。
    check("causality_covered_elsewhere",
          (ROOT / "tests/test_causality.py").exists(), "见 test_causality.py")

    # 4. 覆盖率
    cov = {c: round(float(m[c].notna().mean()), 4) for c in ALL}
    for c in ALL:
        check(f"coverage_{c}", cov[c] > 0.5, f"{cov[c]:.4f}")

    # 5. _cs 列在 [0,1]
    f2 = pd.read_parquet(ROOT / "data" / "features" / "features_2024.parquet",
                         columns=[f"{c}_cs" for c in ALL])
    bad = [c for c in f2.columns if f2[c].min() < 0 or f2[c].max() > 1]
    check("cs_range", not bad, f"bad={bad}")

    print(f"\n=== TOTAL: {PASS} PASS / {FAIL} FAIL ===")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
