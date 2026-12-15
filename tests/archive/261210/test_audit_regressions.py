"""本轮审计问题的回归测试：每一项都对应一个已修复的真实缺陷。

覆盖
----
1. A′ 行业 beta 不得超过合理量级（行业切换不得产生 1e6 级系数）
2. E 相对位置必须基于**当前**交易块重算（与 clean+blocks 独立复算一致）
3. K 族时序位置在早期年份必须有截面覆盖（不得因 min_periods 塌陷）
4. 财务点时口径：选中报告期不得落后于当日已知最新期
5. Stage 1 评估池 = T 日全候选池（不得按删失剔除），且 purge 按信号日截断
6. 标签 T+7 窗口不跨 split

用法： python tests/test_audit_regressions.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import scripts
scripts.__path__.append(str(ROOT / 'scripts/pipeline/archive/261210'))

from config import pipeline as cfg  # noqa: E402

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


def main() -> int:
    # ---------- 1. A′ beta 量级 ----------
    f12 = pd.read_parquet(cfg.FEATURES_DIR / "features_2012.parquet",
                          columns=["code", "date", "beta_ind_60"])
    mx = float(f12["beta_ind_60"].abs().max())
    check("beta_ind_2012_max_lt10", mx < 10, f"max={mx:.2f}")
    row = f12[(f12["code"] == "600645") & (f12["date"] == "2012-12-31")]
    v = float(row["beta_ind_60"].iloc[0]) if len(row) else np.nan
    check("beta_ind_600645_switch_day", np.isfinite(v) and abs(v) < 5, f"beta={v:.3f}")

    # ---------- 2. E 族与当前交易块一致 ----------
    feat = pd.read_parquet(cfg.FEATURES_DIR / "features_2024.parquet",
                           columns=["code", "date", "ind_excess_20"])
    clean = pd.read_parquet(cfg.CLEAN_DIR / "daily_2024.parquet",
                            columns=["code", "date", "nav", "industry_name",
                                     "pctChg", "is_tradable"])
    d = feat.merge(clean, on=["code", "date"], how="left")
    d = d.sort_values(["code", "date"], kind="stable").reset_index(drop=True)
    d["date_s"] = d["date"].astype(str)
    d["ret20"] = d.groupby("code")["nav"].transform(lambda s: s / s.shift(20) - 1.0)
    # 块 20 日收益 = 行业内等权 20 日收益 再按当日块归属取均值（与构建脚本一致）
    ind = clean[(clean["is_tradable"] == 1) & clean["industry_name"].notna()]
    ind = ind.assign(date_s=ind["date"].astype(str), ret=ind["pctChg"] / 100.0)
    ind20 = (ind.groupby(["date_s", "industry_name"])["ret"].mean().unstack()
               .sort_index())
    ind20 = ((1 + ind20).rolling(20, min_periods=20).apply(np.prod, raw=True) - 1.0)
    ib = pd.read_parquet(cfg.BLOCKS_DIR / "industry_block.parquet")
    ib["date_s"] = ib["date"].astype(str)
    cal = sorted(ind20.index)
    wide = (ib.pivot_table(index="date_s", columns="industry_name", values="block_id",
                           aggfunc="first").reindex(cal).ffill())
    long20 = ind20.stack().rename("r20").reset_index()
    long20.columns = ["date_s", "industry_name", "r20"]
    mp = wide.stack().rename("block_id").reset_index()
    mp.columns = ["date_s", "industry_name", "block_id"]
    mm = long20.merge(mp, on=["date_s", "industry_name"], how="left")
    blk20 = mm.groupby(["date_s", "block_id"])["r20"].mean().rename("blk20").reset_index()
    d = d.merge(mp, on=["date_s", "industry_name"], how="left")
    d = d.merge(blk20, on=["date_s", "block_id"], how="left")
    d["_exp"] = d["ret20"] - d["blk20"]
    ok = d.dropna(subset=["ind_excess_20", "_exp"])
    mx = float((ok["ind_excess_20"] - ok["_exp"]).abs().max())
    check("E_uses_current_blocks", mx < 1e-9, f"max_diff={mx:.2e} n={len(ok)}")

    # ---------- 3. K 族早期覆盖 ----------
    for y, th in (("2010", 500), ("2011", 500)):
        k = pd.read_parquet(cfg.FEATURES_DIR / f"features_{y}.parquet",
                            columns=["date", "ts_pos_turn_250"])
        med = float(k.dropna(subset=["ts_pos_turn_250"]).groupby("date").size().median() or 0)
        check(f"K_turn_coverage_{y}", med >= th, f"median={med:.0f}")

    # ---------- 4. 财务点时口径 ----------
    c = pd.read_parquet(cfg.CLEAN_DIR / "daily_2024.parquet",
                        columns=["code", "date", "fin_stat_date", "is_tradable"])
    c = c[c["is_tradable"] == 1].copy()
    c["date_dt"] = pd.to_datetime(c["date"])
    c["fin_stat_dt"] = pd.to_datetime(c["fin_stat_date"], errors="coerce")
    bad = 0
    import sqlite3
    con = sqlite3.connect(f"file:{cfg.DATABASE_DIR / 'stock_finance.db'}?mode=ro", uri=True)
    try:
        f = pd.read_sql("SELECT code, pub_date, stat_date FROM profit_ability", con)
    finally:
        con.close()
    f["pub_dt"] = pd.to_datetime(f["pub_date"], errors="coerce")
    f["stat_dt"] = pd.to_datetime(f["stat_date"], errors="coerce")
    f = f.dropna(subset=["pub_dt", "stat_dt"])
    g = (f.sort_values(["code", "stat_dt", "pub_dt"])
          .drop_duplicates(["code", "stat_dt"], keep="first")
          .sort_values(["code", "pub_dt"]))
    g["best"] = g.groupby("code")["stat_dt"].cummax()
    g = g[["code", "pub_dt", "best"]].sort_values("pub_dt")
    m = pd.merge_asof(c.sort_values("date_dt"), g, left_on="date_dt",
                      right_on="pub_dt", by="code", direction="backward")
    bad = int((m["fin_stat_dt"].notna() & m["best"].notna() &
               (m["fin_stat_dt"] < m["best"])).sum())
    check("finance_latest_period", bad == 0, f"滞后样本={bad}")

    # ---------- 5/6. 评估池与 purge ----------
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "ab29", ROOT / "scripts/pipeline/archive/261210/29_ablation_delta_k.py")
    m29 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m29)
    lab = pd.read_parquet(cfg.LABELS_DIR / "labels_2024.parquet",
                          columns=["code", "date", "is_censored", "exit_date"])
    per_all = lab.groupby("date").size().median()
    va = m29.load_panel([2024], ["ret_5_cs"], sample=False, seed=7,
                        split_end="2024-12-31", eval_pool=True)
    per_va = va.groupby("date").size().median()
    check("eval_pool_full_cross_section", per_va >= per_all * 0.95,
          f"labels={per_all:.0f} eval={per_va:.0f}")
    cutoff = m29.purge_cutoff("2024-12-31")
    check("purge_by_signal_date", str(va["date"].max()) <= cutoff,
          f"max_signal={va['date'].max()} cutoff={cutoff}")
    tr = m29.load_panel([2024], ["ret_5_cs"], sample=False, seed=7,
                        split_end="2024-12-31", eval_pool=False)
    check("train_pool_excludes_censored",
          bool((tr["is_censored"] == 0).all()), f"n={len(tr)}")

    print(f"\n结果：{PASS} PASS / {FAIL} FAIL")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
