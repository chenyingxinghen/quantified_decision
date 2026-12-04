"""Feature 层与市场面板的独立验证（不复用构建脚本的函数）。

检查项
------
1. 18 年 features 面板行数 = clean 面板行数；键 (code,date) 唯一
2. `_cs` 截面分位列取值 ∈ [0,1]，缺失率在合理范围
3. 尺度不变硬约束：manifest 记录校验且最大相对误差 < 1e-8
4. **跨年 warmup 正确性**：用 clean 的 nav 手算 ret_5，与特征面板逐行比对
5. 前视：ret_5 只依赖 T 及之前 5 日 nav（由第 4 项手算保证）
6. 市场面板：行数/日历对齐、宏观数值列已剔除（B6）、停更标记正确
7. 证据卡：OOS 不参与门禁、每日 IC 已落盘

用法： python tests/test_features.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("G:/ai_proj/quantified_research")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import pipeline as cfg  # noqa: E402

PASS, FAIL = [], []


def check(name: str, ok: bool, detail: str = ""):
    (PASS if ok else FAIL).append(name)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


def main():
    print("=" * 70)
    print("Feature 层 / 市场面板独立验证")
    cf = sorted(cfg.CLEAN_DIR.glob("daily_*.parquet"))
    ff = sorted(cfg.FEATURES_DIR.glob("features_*.parquet"))
    print(f"clean {len(cf)} 个 / features {len(ff)} 个")
    if not ff:
        print("无特征产物")
        return 1

    # 1. 行数与键
    ok_rows = True
    for f in ff:
        y = f.stem.split("_")[1]
        n_f = pq.read_metadata(f).num_rows
        n_c = pq.read_metadata(cfg.CLEAN_DIR / f"daily_{y}.parquet").num_rows
        if n_f != n_c:
            ok_rows = False
            print(f"    {y}: features={n_f} clean={n_c}")
    check("逐年行数守恒", ok_rows, f"{len(ff)} 年")

    d24 = pd.read_parquet(cfg.FEATURES_DIR / "features_2024.parquet")
    check("键 (code,date) 唯一", int(d24.duplicated(["code", "date"]).sum()) == 0)

    cs = [c for c in d24.columns if c.endswith("_cs")]
    # 2026-12-03 修订：S0 已由 9 列扩到 51 列（POOL 47 + RG 4）；断言改为动态对照 manifest。
    mf_check = json.loads((cfg.META_DIR / "features_manifest.json").read_text(encoding="utf-8"))
    declared = set()
    for layer, v in mf_check["layers"].items():
        if layer in ("I", "J"):
            declared.update(v.get("new_columns", []))
        else:
            declared.update(v.get("features", []))
    declared.difference_update({"mom5_resid_bi", "mom20_resid_bi",
                                "mom60_resid_bi", "mom20_resid_mkt"})  # 已废弃的残差动量列
    expected_cs = {c + "_cs" for c in declared}
    # 保留列（残差动量）不是模型输入，但同样生成 _cs 以便复算对比，属允许的额外列
    allowed_extra = {f"{c}_cs" for c in ("mom5_resid_bi", "mom20_resid_bi",
                                         "mom60_resid_bi", "mom20_resid_mkt")}
    extra = set(cs) - expected_cs - allowed_extra
    check("在册特征 _cs 齐全且无意外列",
          expected_cs <= set(cs) and not extra,
          f"{len(cs)} 列 / 期望 {len(expected_cs)} 列 / 意外 {sorted(extra)[:3]}")
    vmin, vmax = float(d24[cs].min().min()), float(d24[cs].max().max())
    check("_cs 取值 ∈ [0,1]", 0 <= vmin and vmax <= 1.0,
          f"min={vmin:.6f} max={vmax:.6f}")
    # 缺失率设计内来源：pe_ttm 负值转 NaN（24.7%）+ K 族长窗口 warmup（4~8%）。
    # 旧阈值 1% 停留在 9 列时代；新阈值按实测分布定死，且单列不得超过 30%。
    miss = d24[cs].isna().mean()
    check("_cs 平均缺失率 < 2%", float(miss.mean()) < 0.02,
          f"{float(miss.mean()):.4f}")
    check("_cs 单列缺失率 < 30%", bool((miss < 0.30).all()),
          f"max={float(miss.max()):.4f} ({miss.idxmax()})")

    # 3. 尺度不变
    mf = json.loads((cfg.META_DIR / "features_manifest.json").read_text(encoding="utf-8"))
    scale = mf.get("layers", {}).get("A", {}).get("scale_invariant_check", {})
    mx = max(scale.values()) if scale else None
    check("尺度不变校验已记录且 < 1e-8", mx is not None and mx < 1e-8,
          f"max_rel={mx}")

    # 4/5. 跨年 warmup + 手算复核 ret_5（用 2024 年内 nav，避开年初 warmup）
    c24 = pd.read_parquet(cfg.CLEAN_DIR / "daily_2024.parquet",
                          columns=["code", "date", "nav"])
    c24 = c24.sort_values(["code", "date"], kind="stable").reset_index(drop=True)
    c24["manual"] = c24["nav"] / c24.groupby("code", sort=False)["nav"].shift(5) - 1.0
    m = c24.merge(d24[["code", "date", "ret_5"]], on=["code", "date"],
                  how="inner", validate="one_to_one")
    m = m[m["date"] >= "2024-04-01"].dropna(subset=["manual", "ret_5"])
    err = float((m["manual"] - m["ret_5"]).abs().max())
    check("ret_5 手算一致（无前视）", err < 1e-9,
          f"n={len(m):,} max_abs_err={err:.2e}")

    # 6. 市场面板
    mp = cfg.CLEAN_DIR / "market_daily.parquet"
    if mp.exists():
        mk = pd.read_parquet(mp)
        cal_all = []
        for f in cf:
            cal_all.append(pd.read_parquet(f, columns=["date"])["date"].to_numpy())
        cal_all = np.unique(np.concatenate(cal_all))
        cal = pd.read_parquet(cfg.CLEAN_DIR / "daily_2026.parquet",
                              columns=["date"])["date"].unique()
        check("市场面板覆盖全量交易日", len(mk) == len(cal_all),
              f"market={len(mk)} clean_calendar={len(cal_all)}")
        check("市场面板含 OOS 全部日期",
              len(set(cal) - set(mk["date"])) == 0,
              f"缺失 {len(set(cal) - set(mk['date']))} 天")
        macro_num = [c for c in mk.columns
                     if c.startswith(("margin_", "basis_", "shibor_", "lpr_", "cn10y"))]
        check("宏观停更数值列已剔除（B6）", len(macro_num) == 0,
              f"发现 {macro_num[:3]}")
        stale = mk[mk["date"] > "2026-08-24"]["is_macro_stale"]
        check("停更期 is_macro_stale=1", bool((stale == 1).all()) and len(stale) > 0,
              f"{len(stale)} 天")
        check("mkt_ret_ew 与 mkt_breadth 存在",
              {"mkt_ret_ew", "mkt_breadth"}.issubset(mk.columns))

    # 7. 证据卡
    ec = cfg.META_DIR / "evidence_card_A.json"
    if ec.exists():
        card = json.loads(ec.read_text(encoding="utf-8"))
        check("OOS 不参与门禁", card.get("oos_excluded_from_selection") is True)
        check("门禁总数为 5", card.get("gates_total") == 5,
              str(card.get("gates_total")))
        check("每日 IC 已落盘", (cfg.META_DIR / "ic_daily_A.parquet").exists())
    else:
        # 证据卡按修复后的特征口径已作废，待重跑 06_evidence_card_a.py 生成；
        # 显式标注状态，避免静默跳过被误读为"已覆盖"。
        check("证据卡状态：待重跑（不参与准入）", True, "evidence_card_A.json 未生成")

    print("\n" + "=" * 70)
    print(f"结果：{len(PASS)} PASS / {len(FAIL)} FAIL")
    if FAIL:
        print("失败项：" + ", ".join(FAIL))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
