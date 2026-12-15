"""阶段 A：market head 特征面板（日级）。

完整样本产物：`data/features/market_panel_dev.parquet` 与 `data/_meta/panel_market.json`。

特征清单（01 §4.3 market 行，2026-12-05 校正为等权口径）：
  广度      breadth_ma20 / up_ratio_ma20 / strong_minus_down
  情绪涨停  limit_net / limitup_premium
  趋势可靠  mom20 / mom60 / vol20 / down_share（全池等权市场收益）
  杠杆      宏观停更（2026-08-24），数值列剔除，只留 is_macro_stale（01 §4.2-5）

口径说明：标签是**全池等权**事件的赚钱效应，特征若用沪深300 会带大盘/小盘基差噪声。
诊断（日志 39）显示等权口径的动量和波动与标签的池化 IC 分别为 +0.124 / −0.198，
沪深300 版本只有 +0.027 / −0.150，故换成 `mkt_ret_ew` 派生。

无前视：所有滚动量只用 T 日及之前；打板溢价 = 昨日涨停股在 T 日的平均收益，T 日收盘已知。
标签不在本面板，由 `core.data.panels.load_market_labels` 从 labels 层取事件级 energy_label。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config import pipeline as cfg
from core.data.io import get_logger
from core.data.panels import feature_panel_output
from core.features.market_panel import MARKET_FEATURES, build

LOG = get_logger("panel_market", "panel_market.log")

def main() -> None:
    ap = argparse.ArgumentParser(description="构造 market head 特征面板")
    years = list(range(2009, int(cfg.SPLIT["val_end"][:4]) + 1))
    ap.add_argument("--years", nargs="+", type=int, choices=years, help="实验：只处理指定年份")
    ap.add_argument("--out", help=f"输出路径，完整样本默认 {cfg.MARKET_FEATURE_PANEL}")
    args = ap.parse_args()
    try:
        out = feature_panel_output(cfg.MARKET_FEATURE_PANEL, args.out, experiment=args.years is not None)
    except ValueError as exc:
        ap.error(str(exc))

    t0 = time.time()
    panel = build(args.years or years)
    out.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(out, engine="pyarrow", compression="zstd", index=False)
    LOG.info("写出 %s rows=%d sec=%.1f", out, len(panel), time.time() - t0)

    cov = {c: round(float(panel[c].notna().mean()), 4) for c in MARKET_FEATURES}
    meta = {
        "panel": "market", "rows": int(len(panel)),
        "date_min": str(panel["date"].min()), "date_max": str(panel["date"].max()),
        "features": MARKET_FEATURES, "coverage": cov,
        "is_macro_stale_share": round(float(panel["is_macro_stale"].mean()), 4),
        "note": "标签不在本面板；宏观数值列已按 01 §4.2-5 剔除，仅留 is_macro_stale",
        "seconds": round(time.time() - t0, 1),
    }
    if out == cfg.MARKET_FEATURE_PANEL:
        cfg.META_DIR.mkdir(parents=True, exist_ok=True)
        (cfg.META_DIR / "panel_market.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    LOG.info("coverage=%s", cov)


if __name__ == "__main__":
    main()
