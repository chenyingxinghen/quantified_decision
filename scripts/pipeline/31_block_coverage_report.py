"""交易块基准覆盖率报告：按月统计 `block_src`，单列分类切换过渡期。

为什么需要单列
--------------
行业分类在 2013 年切换，新行业缺少 60 日历史，交易块聚类在这些月份退化为
行业回退（`block_src=industry`）。这段时期的 R2 与 β_blk 用的是另一套基准，
不能与正常交易块时期混在一起解释成同一种信号。

产物：`logs/block_coverage_by_month.md`、`data/_meta/block_coverage.json`
用法： python scripts/pipeline/31_block_coverage_report.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path("G:/ai_proj/quantified_research")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import pipeline as cfg  # noqa: E402

# 行业分类切换后的过渡期：交易块聚类无法用新行业 60 日历史，退化为行业回退
TRANSITION_MONTHS = ["2013-01", "2013-02", "2013-03", "2013-04", "2013-05"]


def main() -> int:
    t0 = time.time()
    rows = []
    for p in sorted(cfg.LABELS_DIR.glob("labels_*.parquet")):
        lab = pd.read_parquet(p, columns=["date", "block_src"])
        lab["month"] = lab["date"].astype(str).str[:7]
        g = (lab.groupby("month")["block_src"].value_counts(normalize=True)
             .unstack().fillna(0.0))
        for m, r in g.iterrows():
            rows.append({"month": m,
                         "block": round(float(r.get("block", 0.0)), 4),
                         "industry": round(float(r.get("industry", 0.0)), 4),
                         "none": round(float(r.get("none", 0.0)), 4),
                         "is_transition": m in TRANSITION_MONTHS})
    df = pd.DataFrame(rows).sort_values("month").reset_index(drop=True)
    df.to_csv(cfg.META_DIR / "block_coverage_by_month.csv", index=False)

    tr = df[df["is_transition"]]
    normal = df[~df["is_transition"]]
    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "transition_months": TRANSITION_MONTHS,
        "transition": {
            "block_median": round(float(tr["block"].median()), 4),
            "industry_median": round(float(tr["industry"].median()), 4),
            "none_median": round(float(tr["none"].median()), 4),
        },
        "normal": {
            "block_median": round(float(normal["block"].median()), 4),
            "industry_median": round(float(normal["industry"].median()), 4),
            "none_median": round(float(normal["none"].median()), 4),
        },
        "months_below_90pct_block": df.loc[df["block"] < 0.9, "month"].tolist(),
    }
    (cfg.META_DIR / "block_coverage.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    L = ["# 交易块基准覆盖率（按月）", "",
         f"生成时间：{summary['generated_at']}", "",
         "> `block` = 使用交易块基准；`industry` = 退化后回退到同行业等权；"
         "`none` = 无基准（不入 R2/β_blk）。", "",
         "## 过渡期单列（行业分类切换）", "",
         "| 月份 | block | industry | none | 标记 |", "|---|---:|---:|---:|---|"]
    for _, r in tr.iterrows():
        L.append(f"| {r['month']} | {r['block']:.2%} | {r['industry']:.2%} | "
                 f"{r['none']:.2%} | 过渡期 |")
    L += ["", f"- 过渡期 block 中位 **{summary['transition']['block_median']:.2%}**，"
              f"行业回退中位 **{summary['transition']['industry_median']:.2%}**",
          f"- 正常期 block 中位 **{summary['normal']['block_median']:.2%}**，"
          f"行业回退中位 **{summary['normal']['industry_median']:.2%}**", "",
          "## 全部月份", "",
          "| 月份 | block | industry | none |", "|---|---:|---:|---:|"]
    for _, r in df.iterrows():
        L.append(f"| {r['month']} | {r['block']:.2%} | {r['industry']:.2%} | {r['none']:.2%} |")
    (cfg.LOGS_DIR / "block_coverage_by_month.md").write_text(
        "\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:14]))
    print(f"\n完成，耗时 {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
