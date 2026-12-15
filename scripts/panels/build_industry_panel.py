"""阶段 A：industry head 特征面板（date × N 类，N 由粒度决定）。

完整默认样本产物：`data/features/industry_panel_dev.parquet` 与 `data/_meta/panel_industry.json`。

粒度（`--scheme`，默认取 `config.pipeline.INDUSTRY_SCHEME`）：
  coarse  证监会二级代码聚合 61 类（默认）：截面够宽，日均 IC 的标准误从 0.018 降到 0.012
  broad   旧的 16 大类，保留对照
「未分类」与 coarse 的小类汇总「其他」（仅覆盖 96 只股票）都不进面板。

特征（29 列，全部 T 日及之前可得）：
  残差动量  resid_mom20 / resid_mom60（剔市场等权）
  长周期    mom120 / mom250
  有界重参数化  rps20/60/120/250 = mom 的逐日截面分位。与 momK 的截面秩等价，
            不是新信息；保留是因为动量族厚尾，分位形式对线性/树模型是有效的 winsorize
  趋势质量  dbcd / surge_amp / surge_days / surge_slope
  拥挤度    amt_share / turn_mean / excess_vol_pct（滚动 250 日分位）
            amt_share_chg5 / turn_rel_chg5
  情绪扩散  up_ratio_ind / limit_touch / disp_ind / high_share / low_share
  估值      ep / bp（中位数 1/peTTM、1/pbMRQ，仅取正值）
  基本面    roe_med / yoyni_med / yoyeps_med（as-of 财务中位数）
  风险      beta_ind / corr_ind（对全市场等权收益的 60 日 beta / 相关）

截面 affine 等价的列已移除（日志 39）：`rdsi / ritc / irt` 只是逐日减/除一个当日常数，
与 `up_ratio_ind / amt_share / turn_mean` 对任何模型都等价，只放大共线方差。

无前视：全部为滚动量 + as-of 财务；`industry_return` 保留供标签层算未来 h 日超额。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config import pipeline as cfg
from core.data.industry import load_industry_map
from core.data.io import get_logger
from core.data.panels import feature_panel_output
from core.features.industry_panel import INDUSTRY_FEATURES, build

LOG = get_logger("panel_industry", "panel_industry.log")

def main() -> None:
    ap = argparse.ArgumentParser(description="构造 industry head 特征面板")
    years = list(range(2009, int(cfg.SPLIT["val_end"][:4]) + 1))
    ap.add_argument("--years", nargs="+", type=int, choices=years, help="实验：只处理指定年份")
    ap.add_argument("--scheme", choices=["broad", "coarse"], default=cfg.INDUSTRY_SCHEME)
    ap.add_argument("--out", help=f"输出路径，完整默认样本写入 {cfg.INDUSTRY_FEATURE_PANEL}")
    args = ap.parse_args()
    experiment = args.years is not None or args.scheme != cfg.INDUSTRY_SCHEME
    try:
        out = feature_panel_output(cfg.INDUSTRY_FEATURE_PANEL, args.out, experiment=experiment)
    except ValueError as exc:
        ap.error(str(exc))

    t0 = time.time()
    panel, stats = build(args.years or years, args.scheme)
    out.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(out, engine="pyarrow", compression="zstd", index=False)
    LOG.info("写出 %s rows=%d sec=%.1f", out, len(panel), time.time() - t0)

    cov = {c: round(float(panel[c].notna().mean()), 4) for c in INDUSTRY_FEATURES}
    LOG.info("classes=%s coverage=%s", panel["industry"].nunique(), cov)
    if out != cfg.INDUSTRY_FEATURE_PANEL:
        return
    meta = {
        "panel": "industry", "scheme": args.scheme, "rows": int(len(panel)),
        "n_industries": int(panel["industry"].nunique()),
        "industries": sorted(panel["industry"].unique().tolist()),
        "date_min": str(panel["date"].min()), "date_max": str(panel["date"].max()),
        "features": INDUSTRY_FEATURES, "coverage": cov,
        "per_year": stats,
        "unclassified_rows_total": int(sum(s["unclassified_rows"] for s in stats)),
        "other_rows_total": int(sum(s["other_rows"] for s in stats)),
        "note": "未分类与小类汇总「其他」均不进面板；industry_return 供 core.labels.industry 算未来 h 日超额",
        "seconds": round(time.time() - t0, 1),
    }
    raw = load_industry_map(scheme=args.scheme)
    audit = {}
    for grp, g in panel.groupby("industry"):
        members = sorted({k for k, v in raw.items() if v == grp and isinstance(k, str)})
        audit[grp] = {"native_industries": len(members), "names": members,
                      "members_last_date": int(g.sort_values("date")["n_stocks"].iloc[-1])}
    cfg.META_DIR.mkdir(parents=True, exist_ok=True)
    (cfg.META_DIR / "industry_map_audit.json").write_text(
        json.dumps({"scheme": args.scheme, "groups": audit}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    (cfg.META_DIR / "panel_industry.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
