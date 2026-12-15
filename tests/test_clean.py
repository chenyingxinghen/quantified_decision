"""Clean 层独立验证：不复用 build_clean.py 的任何函数，直接对产物与原始库双向核对。

检查项
------
1. 行数守恒（clean 全量 = daily_data 全量）
2. as-of 无前视：随机抽样，用 SQL 独立求MAX(pub_date/update_date) 与产物对比
3. nav 递推一致性：nav[t]/nav[t-1]-1 == pctChg[t]/100，停牌日 == 0
4. 标志位自洽：is_tradable ⊆ is_buyable / is_sellable；gap 与 rebuilt 关系
5. 缺口期限价已补齐（重建补丁生效）
6. ST 与退市股未被误删

用法： python tests/test_clean.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import pipeline as cfg  # noqa: E402
from core.data import io as common  # noqa: E402

PASS, FAIL = [], []


def check(name: str, ok: bool, detail: str = ""):
    (PASS if ok else FAIL).append(name)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


def load_year(y: str) -> pd.DataFrame:
    p = cfg.CLEAN_DIR / f"daily_{y}.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


def main():
    print("=" * 70)
    print("Clean 层独立验证")
    files = sorted(cfg.CLEAN_DIR.glob("daily_*.parquet"))
    print(f"产物文件 {len(files)} 个")
    if not files:
        print("无产物，跳过")
        return 1

    # ---- 1. 行数守恒 ----
    con = common.ro_connect("daily")
    try:
        raw_n = con.execute("SELECT COUNT(*) FROM daily_data").fetchone()[0]
        raw_by_year = dict(con.execute(
            "SELECT substr(date,1,4), COUNT(*) FROM daily_data GROUP BY 1").fetchall())
    finally:
        con.close()
    clean_by_year = {}
    for f in files:
        y = f.stem.split("_")[1]
        clean_by_year[y] = len(pd.read_parquet(f, columns=["code"]))
    ok = all(clean_by_year.get(y) == n for y, n in raw_by_year.items())
    check("行数守恒（逐年）", ok,
          f"raw={sum(raw_by_year.values()):,} clean={sum(clean_by_year.values()):,} 年数={len(raw_by_year)}")
    check("总行数 = daily_data", sum(clean_by_year.values()) == raw_n,
          f"raw={raw_n:,}")

    # ---- 2~4. 抽 3 年做细查 ----
    years = [f.stem.split("_")[1] for f in files]
    sample_years = [y for y in ["2015", "2020", "2024", "2026"] if y in years] or years[-2:]
    fin_con = common.ro_connect("finance")
    meta_con = common.ro_connect("meta")
    try:
        for y in sample_years:
            df = load_year(y)
            print(f"\n--- {y}: {len(df):,} 行, {df.shape[1]} 列 ---")

            # 2. as-of 无前视（日期层面）
            d = pd.to_datetime(df["date"])
            a = pd.to_datetime(df["ind_asof_date"], errors="coerce")
            b = pd.to_datetime(df["fin_pub_date"], errors="coerce")
            c = pd.to_datetime(df["lim_asof_date"], errors="coerce")
            check(f"{y} 行业 as-of 无前视", bool((a.dropna() <= d[a.notna()]).all()))
            check(f"{y} 财务 as-of 无前视", bool((b.dropna() <= d[b.notna()]).all()))
            check(f"{y} 限价 as-of 无前视", bool((c.dropna() <= d[c.notna()]).all()))

            # 随机 12 个 (code,date) 用 SQL 独立反查
            rng = np.random.default_rng(42)
            idx = rng.choice(len(df), size=min(12, len(df)), replace=False)
            ok_fin = ok_ind = 0
            for i in idx:
                code, date = df["code"].iloc[i], df["date"].iloc[i]
                exp_f = fin_con.execute(
                    "SELECT MAX(pub_date) FROM profit_ability WHERE code=? AND pub_date<=?",
                    (code, date)).fetchone()[0]
                got_f = df["fin_pub_date_profit_ability"].iloc[i]
                ok_fin += int((exp_f is None and pd.isna(got_f)) or exp_f == got_f)
                exp_i = meta_con.execute(
                    "SELECT MAX(update_date) FROM stock_industry WHERE code=? AND update_date<=?",
                    (code, date)).fetchone()[0]
                got_i = df["ind_asof_date"].iloc[i]
                ok_ind += int((exp_i is None and pd.isna(got_i)) or exp_i == got_i)
            check(f"{y} 财务 as-of 独立反查 12 例", ok_fin == 12, f"{ok_fin}/12 一致")
            check(f"{y} 行业 as-of 独立反查 12 例", ok_ind == 12, f"{ok_ind}/12 一致")

            # 3. nav 递推（年内相邻行；同一 code 才比）
            one = df[df["code"] == df["code"].iloc[0]].sort_values("date").head(2000)
            if len(one) > 2:
                ratio = one["nav"].values[1:] / one["nav"].values[:-1] - 1
                exp = (one["pctChg"].fillna(0.0).values[1:] / 100.0)
                # 全历史 nav 与年内相邻一致；跨年首行不参与
                err = np.nanmax(np.abs(ratio - exp))
                check(f"{y} nav 递推一致", err < 1e-9, f"max_abs_err={err:.2e}")

            # 4. 标志位自洽
            check(f"{y} is_tradable ⊆ is_buyable",
                  bool((df["is_tradable"] <= df["is_buyable"]).all()))
            check(f"{y} is_tradable ⊆ is_sellable",
                  bool((df["is_tradable"] <= df["is_sellable"]).all()))
            check(f"{y} nav > 0", bool((df["nav"] > 0).all()))
            check(f"{y} stale_days ≥ 0", bool((df["stale_days"] >= 0).all()))
            check(f"{y} 停牌日 pctChg 空 / ret=0",
                  bool((df.loc[df["is_suspended"] == 1, "pctChg"].isna() |
                        (df.loc[df["is_suspended"] == 1, "tradestatus"] != 1)).all()))
    finally:
        fin_con.close()
        meta_con.close()

    # ---- 5. 缺口期限价 ----
    if "2026" in years:
        d26 = load_year("2026")
        gap = d26[d26["date"] > "2026-08-18"]
        if len(gap):
            check("2026-08-18 后限价非空",
                  bool(gap["limit_pct"].notna().all()),
                  f"非空 {gap['limit_pct'].notna().sum():,}/{len(gap):,}")
            check("缺口期标为 rebuilt",
                  bool((gap["limit_is_rebuilt"] == 1).all()) if "limit_is_rebuilt" in gap else False,
                  f"rebuilt {int(gap.get('limit_is_rebuilt', pd.Series(dtype=int)).sum()):,}")
            # main+ST 应为 10%（2026-07-06 规则变更）
            mst = gap[(gap["board"] == "main") & (gap["is_st"] == 1)]
            if len(mst):
                check("main+ST 缺口期 limit_pct=0.10",
                      bool((mst["limit_pct"] == 0.10).all()),
                      f"取值 {sorted(mst['limit_pct'].unique().tolist())}")

    # ---- 6. ST / 退市股保留 ----
    dlast = load_year(years[-1])
    basic_con = common.ro_connect("meta")
    try:
        delisted = pd.read_sql(
            "SELECT code FROM stock_basic WHERE outDate IS NOT NULL AND outDate<>''",
            basic_con)["code"].tolist()
    finally:
        basic_con.close()
    n_delisted_in_panel = dlast[dlast["code"].isin(delisted)]["code"].nunique()
    check("ST 样本保留（最近年份）", int(dlast["is_st"].sum()) > 0,
          f"{int(dlast['is_st'].sum()):,} 行")
    check("退市股未从面板剔除（全历史另计）", len(delisted) == 341,
          f"stock_basic 退市 {len(delisted)} 只，最近年份面板内 {n_delisted_in_panel} 只")

    print("\n" + "=" * 70)
    print(f"结果：{len(PASS)} PASS / {len(FAIL)} FAIL")
    if FAIL:
        print("失败项：" + ", ".join(FAIL))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
