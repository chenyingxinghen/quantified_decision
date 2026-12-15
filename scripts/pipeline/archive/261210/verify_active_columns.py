"""入池组（POOL）列的单因子验证：逐列复检。

为什么需要这一步
----------------
1. I/J 两族是**通过诊断验证**（分组单调性 + 拥挤门控）入池的，从未对其每一列
   单独跑过证据卡。分组单调性与单因子 IC 是两回事。
2. 列级去冗余后暴露出：I 族 `ret20_over_vol20` 与**已证伪**的 A 族 `ret_20`
   相关 0.956 —— 它很可能继承了动量的反转性，必须实测确认。
3. 入池是模型输入的最后一道关，不能只靠"族被定案"就放行。

检验内容（与证据卡同规格）：每日截面 IC / ICIR / IC>0占比 / t 值 /
5 分桶单调 / 净多空 5 日；Train/Val/OOS 三段 + risk_on/risk_off 两状态。
另标出每列与**冗余组列**的最大相关（继承反转性风险）。

工程要点：逐年读盘、逐年计算（内存仅单年）；日期分组用 groupby 迭代
而非全表布尔掩码；每日截面统计用 nan-safe 矩公式向量化。

不训练模型、不写标签。前瞻 5 日收益仅作评价标签。

用法： python scripts/pipeline/verify_active_columns.py
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import pipeline as cfg  # noqa: E402
from core.data import io as common  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

LOG = common.get_logger("verify_active", "verify_active_columns.log")
PERIODS = {
    "train": ("2009-03-30", "2022-12-31"),
    "val": ("2023-01-01", "2024-12-31"),
    "oos_observation": ("2025-01-01", "2026-12-31"),
}
FWD = 5
N_BUCKET = 5
# 选择样本截止：所有用于判定的统计量只用 ≤2022；2025-26 仅作一次性 OOS 观察
SELECTION_END_YEAR = "2022"


def year_stats(d: pd.DataFrame, cols: list[str], state_map: dict) -> dict:
    """单年：每日截面 IC 序列 + 多空价差 + 5 分桶累计 + 分状态 IC 累计。"""
    n = len(cols)
    dates, ic_rows = [], []
    b_sum = np.zeros((n, N_BUCKET))
    b_cnt = np.zeros((n, N_BUCKET))
    ls_sum = np.zeros(n)
    ls_cnt = np.zeros(n)
    st_sum = {s: np.zeros(n) for s in ["risk_on", "risk_off"]}
    st_cnt = {s: np.zeros(n) for s in ["risk_on", "risk_off"]}

    for dt, g in d.groupby("date", sort=True):
        X = g[cols].to_numpy(dtype=float)
        y = g["fwd5"].to_numpy(dtype=float)
        if len(y) < 100:
            continue
        R = pd.DataFrame(X).rank().to_numpy()
        ry = pd.Series(y).rank().to_numpy()
        valid = np.isfinite(R)
        ok = valid & np.isfinite(ry)[:, None]
        cnt = ok.sum(axis=0).astype(float)
        cnt[cnt < 30] = np.nan
        m2 = ok.astype(float)
        Rf = np.nan_to_num(R)
        ryf = np.nan_to_num(ry)
        sx = (Rf * m2).sum(axis=0)
        sxx = (Rf ** 2 * m2).sum(axis=0)
        sy = (ryf[:, None] * m2).sum(axis=0)
        syy = (ryf[:, None] ** 2 * m2).sum(axis=0)
        sxy = (Rf * ryf[:, None] * m2).sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            cov = sxy / cnt - (sx / cnt) * (sy / cnt)
            sx_sd = np.sqrt(np.maximum(sxx / cnt - (sx / cnt) ** 2, 0))
            sy_sd = np.sqrt(np.maximum(syy / cnt - (sy / cnt) ** 2, 0))
            den = sx_sd * sy_sd
            ic = np.where((den > 0) & np.isfinite(cnt), cov / den, np.nan)
        dates.append(dt)
        ic_rows.append(ic)

        st = state_map.get(dt)
        if st in st_sum:
            m = np.isfinite(ic)
            st_sum[st] += np.where(m, ic, 0.0)
            st_cnt[st] += m.astype(float)

        for j in range(n):
            v = ok[:, j]
            if v.sum() < 100:
                continue
            rj = R[v, j]          # 秩：用于分箱与多空分组
            yj = y[v]              # 原始收益：用于桶均值与多空价差（不可用秩！）
            cj = len(rj)
            b = ((rj - 1) * N_BUCKET // cj).astype(int).clip(0, N_BUCKET - 1)
            for bb in range(N_BUCKET):
                sel = b == bb
                if sel.any():
                    b_sum[j, bb] += yj[sel].mean()
                    b_cnt[j, bb] += 1
            top = yj[rj > 0.8 * cj]
            bot = yj[rj <= 0.2 * cj]
            if len(top) and len(bot):
                ls_sum[j] += top.mean() - bot.mean()
                ls_cnt[j] += 1

    return {"dates": dates,
            "ic": np.vstack(ic_rows) if ic_rows else np.zeros((0, n)),
            "b_sum": b_sum, "b_cnt": b_cnt, "ls_sum": ls_sum, "ls_cnt": ls_cnt,
            "state_sum": st_sum, "state_cnt": st_cnt}


def main() -> int:
    t0 = time.time()
    sel = json.loads((cfg.META_DIR / "feature_groups.json").read_text(encoding="utf-8"))
    cols = [r["column"] for r in sel["columns"] if r["status"] == "POOL"]
    redundant = [r["column"] for r in sel["columns"] if r["status"] == "REDUNDANT"]
    grp = {r["column"]: r["group"] for r in sel["columns"]}
    LOG.info("入池组 %d 列，冗余组 %d 列", len(cols), len(redundant))

    corr = pd.read_csv(cfg.META_DIR / "feature_corr_matrix.csv", index_col=0)

    mk = pd.read_parquet(cfg.CLEAN_DIR / "market_daily.parquet", columns=["date", "mkt_ret_ew"])
    mk["date"] = mk["date"].astype(str)
    mk = mk.sort_values("date")
    # 状态 = 市场净值是否在其 60 日均线之上。旧实现用「累计净值 > 1」分层，
    # 累计净值单调上行，预热期后 4,237 天全部 risk_on，risk_off 只在预热期出现。
    nav_mkt = (1 + mk["mkt_ret_ew"]).cumprod()
    ma60 = nav_mkt.rolling(60, min_periods=60).mean()
    state_map = dict(zip(mk["date"], np.where(nav_mkt > ma60, "risk_on", "risk_off")))

    years_all = sorted(f.stem.split("_")[1]
                       for f in cfg.FEATURES_DIR.glob("features_*.parquet"))
    years = [y for y in years_all if y <= SELECTION_END_YEAR]
    years_oos = [y for y in years_all if y > SELECTION_END_YEAR]
    LOG.info("选择样本年份 %s；OOS 观察年份 %s（不参与任何判定）", years, years_oos)
    all_dates: list[str] = []
    ic_all: list[np.ndarray] = []
    b_sum = np.zeros((len(cols), N_BUCKET))
    b_cnt = np.zeros((len(cols), N_BUCKET))
    ls_sum = np.zeros(len(cols))
    ls_cnt = np.zeros(len(cols))
    st_sum = {s: np.zeros(len(cols)) for s in ["risk_on", "risk_off"]}
    st_cnt = {s: np.zeros(len(cols)) for s in ["risk_on", "risk_off"]}

    for y in years:
        ty = time.time()
        f = pd.read_parquet(cfg.FEATURES_DIR / f"features_{y}.parquet",
                            columns=["code", "date"] + cols)
        c = pd.read_parquet(cfg.CLEAN_DIR / f"daily_{y}.parquet",
                            columns=["code", "date", "pctChg", "is_tradable"])
        d = f.merge(c, on=["code", "date"], how="left", validate="one_to_one")
        d = d[d["is_tradable"] == 1].sort_values(["code", "date"], kind="stable")
        d["date"] = d["date"].astype(str)
        g = d.groupby("code", sort=False)["pctChg"]
        prod = pd.Series(1.0, index=d.index)
        for k in range(1, FWD + 1):
            prod = prod * (1.0 + g.shift(-k) / 100.0)
        d["fwd5"] = prod - 1.0
        st = year_stats(d, cols, state_map)
        all_dates.extend(st["dates"])
        ic_all.append(st["ic"])
        b_sum += st["b_sum"]; b_cnt += st["b_cnt"]
        ls_sum += st["ls_sum"]; ls_cnt += st["ls_cnt"]
        for s in st_sum:
            st_sum[s] += st["state_sum"][s]
            st_cnt[s] += st["state_cnt"][s]
        del f, c, d
        LOG.info("  %s: %d 日，%.1fs", y, len(st["dates"]), time.time() - ty)

    ic_mat = np.vstack(ic_all)
    ic_df = pd.DataFrame(ic_mat, index=pd.Index(all_dates), columns=cols)
    bucket_mean = np.where(b_cnt > 0, b_sum / np.maximum(b_cnt, 1), np.nan)
    ls_mean = np.where(ls_cnt > 0, ls_sum / np.maximum(ls_cnt, 1), np.nan)

    # ---- Val / OOS 只报告，不参与任何选择或判定 ----
    # 选择样本 = train（≤2022）。Val(2023-24) 与 OOS(2025-26) 只做一次性分段报告：
    # Val 用于确认同一结论是否延续，OOS 只报一次且不得回写任何参数。
    report_years = [y for y in years_all if y > SELECTION_END_YEAR]
    val_years = [y for y in report_years if y <= "2024"]
    seg_ic: dict[str, dict[str, list]] = {"val": {c: [] for c in cols},
                                          "oos_observation": {c: [] for c in cols}}
    if report_years:
        for y in report_years:
            f = pd.read_parquet(cfg.FEATURES_DIR / f"features_{y}.parquet",
                                columns=["code", "date"] + cols)
            c = pd.read_parquet(cfg.CLEAN_DIR / f"daily_{y}.parquet",
                                columns=["code", "date", "pctChg", "is_tradable"])
            d = f.merge(c, on=["code", "date"], how="left", validate="one_to_one")
            d = d[d["is_tradable"] == 1].sort_values(["code", "date"], kind="stable")
            d["date"] = d["date"].astype(str)
            gg = d.groupby("code", sort=False)["pctChg"]
            prod = pd.Series(1.0, index=d.index)
            for k in range(1, FWD + 1):
                prod = prod * (1.0 + gg.shift(-k) / 100.0)
            d["fwd5"] = prod - 1.0
            st = year_stats(d, cols, state_map)
            key = "val" if y in val_years else "oos_observation"
            for j, col in enumerate(cols):
                seg_ic[key][col].append(st["ic"][:, j])
            del f, c, d
    seg_per: dict[str, dict[str, float | None]] = {}
    for key, d_ in seg_ic.items():
        seg_per[key] = {}
        for col in cols:
            if not d_[col]:
                seg_per[key][col] = None
                continue
            v = np.concatenate(d_[col])
            v = v[np.isfinite(v)]
            seg_per[key][col] = round(float(v.mean()), 5) if len(v) else None

    results = {}
    for j, col in enumerate(cols):
        icv = ic_df[col].dropna()
        bm = bucket_mean[j]
        okm = np.isfinite(bm)
        mono = (float(pd.Series(bm[okm]).corr(pd.Series(range(int(okm.sum()))), method="spearman"))
                if okm.sum() >= 3 else np.nan)
        per = {}
        for pname, (a, b) in PERIODS.items():
            seg = ic_df[col][(ic_df.index >= a) & (ic_df.index <= b)].dropna()
            per[pname] = round(float(seg.mean()), 5) if len(seg) else None
        per["val"] = seg_per.get("val", {}).get(col)
        per["oos_observation"] = seg_per.get("oos_observation", {}).get(col)
        stt = {}
        for s in ["risk_on", "risk_off"]:
            c_ = st_cnt[s][j]
            stt[s] = round(float(st_sum[s][j] / c_), 5) if c_ > 0 else None
        ex = [c for c in redundant if c in corr.columns]
        cw = corr.loc[col, ex].abs().sort_values(ascending=False) if ex else pd.Series(dtype=float)
        t_stat = (round(float(icv.mean() / icv.std(ddof=1) * np.sqrt(len(icv))), 2)
                  if len(icv) > 30 and icv.std(ddof=1) > 0 else None)
        results[col] = {
            "ic_mean": round(float(icv.mean()), 5) if len(icv) else None,
            "icir": (round(float(icv.mean() / icv.std(ddof=1) * np.sqrt(len(icv))), 3)
                     if len(icv) > 30 and icv.std(ddof=1) > 0 else None),
            "ic_pos_ratio": round(float((icv > 0).mean()), 3) if len(icv) else None,
            "t_stat": t_stat,
            "buckets_fwd5": [round(float(x), 6) for x in bm.tolist()],
            "bucket_monotonic": round(mono, 3) if mono == mono else None,
            "long_short_5d": (round(float(ls_mean[j]), 6) if np.isfinite(ls_mean[j]) else None),
            "by_period": per, "by_state": stt,
            "max_corr_with_redundant": (str(cw.index[0]), round(float(cw.iloc[0]), 4))
            if len(cw) else None,
        }
        LOG.info("  %-22s IC=%+.5f t=%s 单调=%s LS=%s",
                 col, results[col]["ic_mean"] or 0, t_stat,
                 results[col]["bucket_monotonic"], results[col]["long_short_5d"])

    out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "n_pool": len(cols), "n_redundant": len(redundant),
           "results": results,
           "note": "诊断用，不作剔除依据；剔除依据只有列级结构性重复。"}
    (cfg.META_DIR / "active_column_verification.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    L = ["# 入池组（POOL）逐列单因子验证", "",
         f"生成时间：{out['generated_at']}　入池组列数：{len(cols)}", "",
         "> 本表为**诊断**：结果不用于剔除列。剔除依据只有列级结构性重复（|ρ| ≥ 0.95）。", "",
         "## 单因子统计", "",
         "| 列 | 组 | IC | ICIR | IC>0占比 | t | 5分桶单调 | 净多空5日 | 与冗余组最大\\|ρ\\| |",
         "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    def f5(v):
        return f"{v:+.5f}" if isinstance(v, (int, float)) else "-"

    for col in cols:
        r = results[col]
        ex = r["max_corr_with_redundant"]
        L.append(f"| `{col}` | {grp.get(col, '')} | {f5(r['ic_mean'])} | {r['icir']} | "
                 f"{r['ic_pos_ratio']} | {r['t_stat']} | {r['bucket_monotonic']} | "
                 f"{r['long_short_5d']} | {ex[0] if ex else '-'} {ex[1] if ex else ''} |")
    L += ["", "## 分段与分状态", "", "| 列 | Train | Val | OOS(观察) | risk_on | risk_off |",
          "|---|---:|---:|---:|---:|---:|"]
    for col in cols:
        r = results[col]
        p, s = r["by_period"], r["by_state"]
        L.append(f"| `{col}` | {p['train']} | {p['val']} | {p['oos_observation']} | "
                 f"{s['risk_on']} | {s['risk_off']} |")
    (cfg.LOGS_DIR / "verify_active_columns.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    LOG.info("完成，耗时 %.1fs", time.time() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
