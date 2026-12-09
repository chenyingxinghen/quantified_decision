"""因果性真实截断测试：截断未来数据后重算，历史段特征必须逐值不变。

为什么单独建这个文件
--------------------
原 `test_features_ijb.py` 里的 `causal_no_future` 只判 `notna().mean() > 0.9`，
即"有值"而不是"值不变"，对未来数据是否被使用毫无约束力（本轮审计已确认）。
本文件用**真正的截断重算**替代它：

  1. 取一段历史（2023 预热 + 2024），只保留若干只长历史股票；
  2. 用全量数据算一遍特征；
  3. 把 2024-06-28 之后的行全部删掉，用同一份代码重算；
  4. 比较截止日及之前的每一列，必须完全一致（浮点用 1e-10 容差）。

只要某列偷看了未来（居中窗口、全样本标准化、未来分位等），第 4 步必然失败。

覆盖族：A(05) / A′(12) / IJ(16) / B(17) / C–L(20) / K(23)。
用法： python tests/test_causality.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import pipeline as cfg  # noqa: E402

PASS = 0
FAIL = 0
CUT = "2024-06-28"
YEARS = ["2023", "2024"]
N_CODES = 40


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"PASS {name} {detail}")
    else:
        FAIL += 1
        print(f"FAIL {name} {detail}")


def load_module(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def read_clean(cols: list[str]) -> pd.DataFrame:
    frames = [pd.read_parquet(cfg.CLEAN_DIR / f"daily_{y}.parquet", columns=cols)
              for y in YEARS]
    df = pd.concat(frames, ignore_index=True)
    return df.sort_values(["code", "date"], kind="stable").reset_index(drop=True)


def pick_codes(df: pd.DataFrame, n: int = N_CODES) -> list[str]:
    """取在两年里天数最多的前 n 只，保证滚动窗口够长。"""
    cnt = df.groupby("code").size().sort_values(ascending=False)
    return cnt.head(n).index.tolist()


def compare(tag: str, full: pd.DataFrame, trunc: pd.DataFrame,
            cols: list[str], keys: tuple[str, str] = ("code", "date")) -> None:
    a = full[full["date"] <= CUT]
    b = trunc[trunc["date"] <= CUT]
    if len(a) != len(b):
        check(f"{tag}_row_align", False, f"full={len(a)} trunc={len(b)}")
        return
    ka = a[list(keys)].to_numpy()
    kb = b[list(keys)].to_numpy()
    if not (ka == kb).all():
        check(f"{tag}_key_align", False, "键顺序不一致")
        return
    for c in cols:
        va = a[c].to_numpy(dtype="float64")
        vb = b[c].to_numpy(dtype="float64")
        both_nan = np.isnan(va) & np.isnan(vb)
        diff = np.where(both_nan, 0.0, np.abs(va - vb))
        bad = int(np.nansum(diff > 1e-10)) + int((np.isnan(va) ^ np.isnan(vb)).sum())
        mx = float(np.nanmax(diff)) if len(diff) and np.isfinite(diff).any() else 0.0
        check(f"{tag}.{c}", bad == 0, f"max_diff={mx:.2e} bad={bad}")


# ---------------------------------------------------------------- 各层装配
def prep_rest(df: pd.DataFrame, m):
    """20 号脚本所需的市场宽度序列与块 20 日收益。"""
    md = pd.read_parquet(cfg.CLEAN_DIR / "market_daily.parquet",
                         columns=["date", "breadth_ma20", "up_ratio"])
    md["date"] = md["date"].astype(str)
    breadth = md.set_index("date")["breadth_ma20"]
    upratio = md.set_index("date")["up_ratio"]
    ib, blk20 = m.build_block_ret20(YEARS)
    return breadth, upratio, ib, blk20


def prep_aprime(df: pd.DataFrame, m):
    """12 号脚本所需的收益序列（市场/行业/停牌屏蔽）。"""
    mkt = m.load_market_ret()
    ind = m.load_industry_ret()
    ind_stack = ind.stack(future_stack=True)
    d = df.copy()
    d["susp"] = (d["is_suspended"].fillna(0).astype(bool) | d["pctChg"].isna()).to_numpy()
    d["ret"] = d["pctChg"].mask(d["susp"], 0.0) / 100.0
    d["rm"] = d["date"].map(mkt).fillna(0.0)
    key = pd.MultiIndex.from_arrays([d["date"], d["industry_name"]])
    d["ri"] = ind_stack.reindex(key).to_numpy()
    d["ri"] = d["ri"].fillna(0.0)
    d["ret_est"] = np.where(d["susp"], np.nan, d["ret"])
    d["rm_est"] = np.where(d["susp"], np.nan, d["rm"])
    d["ri_est"] = np.where(d["susp"], np.nan, d["ri"])
    return d


def main() -> int:
    # ---------- A 族（05）----------
    m05 = load_module("f05", "scripts/pipeline/05_build_features.py")
    d = read_clean(["code", "date", "nav"])
    codes = pick_codes(d)
    d = d[d["code"].isin(codes)].copy()
    full = m05.compute_family_a(d.copy())
    trunc = m05.compute_family_a(d[d["date"] <= CUT].copy())
    compare("A", full, trunc, [c for c in full.columns
                               if c not in ("code", "date", "nav")])

    # ---------- A′ 族（12）----------
    m12 = load_module("f12", "scripts/pipeline/12_build_features_a_prime.py")
    d = read_clean(["code", "date", "pctChg", "is_suspended", "industry_name"])
    d = d[d["code"].isin(codes)].copy()
    raw = prep_aprime(d, m12)
    full = m12.compute(raw.copy())
    # 截断后必须重新构造 ret_est 等列（截断的是原始输入，不是中间量）
    trunc = m12.compute(prep_aprime(raw[raw["date"] <= CUT].copy(), m12))
    compare("Aprime", full, trunc, m12.FEATS)

    # ---------- IJ（16）----------
    m16 = load_module("f16", "scripts/pipeline/16_build_features_ij.py")
    d = read_clean(m16.SRC_COLS)
    d = d[d["code"].isin(codes)].copy()
    full = m16.compute_new_columns(d.copy())
    trunc = m16.compute_new_columns(d[d["date"] <= CUT].copy())
    newcols = ["up_ratio_20", "ret20_over_vol20", "body20", "vol_ratio_20_60"]
    compare("IJ", full, trunc, [c for c in newcols if c in full.columns])

    # ---------- B（17）----------
    m17 = load_module("f17", "scripts/pipeline/17_build_features_b.py")
    d = read_clean(m17.SRC)
    d = d[d["code"].isin(codes)].copy()
    full = m17.compute(d.copy())
    trunc = m17.compute(d[d["date"] <= CUT].copy())
    compare("B", full, trunc, ["trend_age", "age_since_local_low"])

    # ---------- C/D/E/F/G/H/L（20）----------
    m20 = load_module("f20", "scripts/pipeline/20_build_features_rest.py")
    d = read_clean(m20.SRC)
    d = d[d["code"].isin(codes)].copy()
    breadth, upratio, ib, blk20 = prep_rest(d, m20)
    full = m20.compute(d.copy(), breadth, upratio, ib, blk20)
    trunc = m20.compute(d[d["date"] <= CUT].copy(), breadth, upratio, ib, blk20)
    compare("Rest", full, trunc, m20.ALL_NEW)

    # ---------- K（23）----------
    m23 = load_module("f23", "scripts/pipeline/23_build_features_k.py")
    d = read_clean(m23.SRC)
    d = d[d["code"].isin(codes)].copy()
    full = m23.compute(d.copy())
    trunc = m23.compute(d[d["date"] <= CUT].copy())
    compare("K", full, trunc, m23.FEATS)

    print(f"\n结果：{PASS} PASS / {FAIL} FAIL")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
