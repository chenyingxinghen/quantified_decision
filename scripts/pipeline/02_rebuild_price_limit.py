"""重建 price_limit_history 缺口段（落地顺序第 3 步）。

背景
----
原表只到 2026-08-18，而日线到 2026-12-02；缺口期正好落在 OOS 内。
02 §2.2 定案：从 daily_data 反推重建，**重建前显式标记、不得静默前向填充**。

方法（分段常数 + 整段证据判定，避免逐日噪声抖动）
------------------------------------------------
1. 按 (board, is_st) 分组，取原表该组最后一条已知 limit_pct 作候选。
2. 用缺口期 `pctChg`（复权收益，**不用 close/preclose-1**——除权日会产生
   683% 伪涨幅）统计：上界 p99.9、三个候选档位的触板聚集数、超限样本数。
3. 候选与证据一致则采纳；不一致则升/降到证据支持的档位，并在报告里标
   `changed=1` 交人工确认（不静默改）。
4. 逐日再校验：某日出现 > 选定限价 +1pp 且样本数 ≥3 → 标 limit_uncertain。
5. 输出 `data/clean/price_limit_extended.parquet` 与证据报告。
   **绝不写回原始库**，由 Clean 层主脚本读补丁并合并。

用法
----
    python scripts/pipeline/02_rebuild_price_limit.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("G:/ai_proj/quantified_research")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import pipeline as cfg  # noqa: E402
from scripts import common  # noqa: E402

LOG = common.get_logger("limit", "rebuild_price_limit.log")
TIERS = {"main": [0.05, 0.10], "gem": [0.10, 0.20], "star": [0.10, 0.20]}
EXCESS_TOL = 1.0       # 超过限价多少个百分点算"超限"
BAND = 0.5             # 触板聚集带的半宽（百分点）


def main():
    t0 = time.time()
    con = common.ro_connect("daily")
    try:
        lim = pd.read_sql(
            "SELECT date, board, is_st, limit_pct, n_hits, inferred "
            "FROM price_limit_history ORDER BY date", con)
        lim["date"] = lim["date"].astype(str)
        gap_start = str(lim["date"].max())
        LOG.info("原表最大日期 %s，共 %d 行", gap_start, len(lim))

        d = pd.read_sql(
            "SELECT date, code, pctChg, is_st, tradestatus FROM daily_data "
            f"WHERE date > '{gap_start}' AND tradestatus=1 AND pctChg IS NOT NULL", con)
    finally:
        con.close()

    d["is_st"] = pd.to_numeric(d["is_st"], errors="coerce").fillna(0).astype(np.int8)
    d["pctChg"] = pd.to_numeric(d["pctChg"], errors="coerce")
    d["board"] = d["code"].map(cfg.to_board)
    # 剔除 |pctChg|>25% 的数据异常（不删除原始面板，只是反推时的鲁棒化）
    d = d[d["pctChg"].abs() <= 25.0].copy()
    LOG.info("缺口期 %s ~ %s，%d 个交易日，%d 行",
             d["date"].min(), d["date"].max(), d["date"].nunique(), len(d))

    last_known = (lim.sort_values("date").groupby(["board", "is_st"], as_index=True)
                  .tail(1).set_index(["board", "is_st"])["limit_pct"].to_dict())

    # ---- 整段证据判定 ----
    decisions, evidence = {}, []
    for (b, s), g in d.groupby(["board", "is_st"]):
        cand = last_known.get((b, s))
        p = g["pctChg"]
        p999 = float(p.quantile(0.999))
        hits = {t: int(((p >= t * 100 - BAND) & (p <= t * 100 + BAND)).sum())
                for t in TIERS[b]}
        exceed = {t: int((p > t * 100 + EXCESS_TOL).sum()) for t in TIERS[b]}
        # 证据支持的最小档位：能覆盖 p99.9 且超限样本可忽略
        supported = [t for t in TIERS[b]
                     if p999 <= t * 100 + EXCESS_TOL and exceed[t] < 3]
        chosen = min(supported) if supported else max(TIERS[b])
        # 触板聚集数最高者优先（防止 p99.9 被少数异常拉高）
        if supported and len(supported) > 1:
            chosen = max(supported, key=lambda t: hits[t])
        decisions[(b, s)] = chosen
        evidence.append({
            "board": b, "is_st": int(s), "last_known": cand,
            "rebuilt": chosen, "changed": bool(cand is not None and cand != chosen),
            "p99_9_pct": round(p999, 3), "n_rows": int(len(g)),
            "hits_by_tier": {str(t): hits[t] for t in TIERS[b]},
            "exceed_by_tier": {str(t): exceed[t] for t in TIERS[b]},
        })
        flag = " ⚠ 与最后已知值不同，需人工确认" if evidence[-1]["changed"] else ""
        LOG.info("  %-5s st=%d 最后已知 %s -> 重建 %s | p99.9=%.2f%% 触板 %s%s",
                 b, s, cand, chosen, p999, hits, flag)

    # ---- 逐日生成补丁 + 不确定标记 ----
    rows, uncertain = [], []
    for (dt, b, s), g in d.groupby(["date", "board", "is_st"]):
        chosen = decisions.get((b, s))
        if chosen is None:
            continue
        p = g["pctChg"]
        n_hits = int(((p >= chosen * 100 - BAND) &
                      (p <= chosen * 100 + BAND)).sum())
        n_exc = int((p > chosen * 100 + EXCESS_TOL).sum())
        unc = int(n_exc >= 3)
        if unc:
            uncertain.append({"date": dt, "board": b, "is_st": int(s),
                              "n_exceed": n_exc, "max_pct": round(float(p.max()), 2)})
        rows.append({
            "date": dt, "board": b, "is_st": int(s),
            "limit_pct": chosen, "n_hits": n_hits,
            "inferred": 1, "limit_uncertain": unc,
            "source": "rebuilt_from_daily",
        })
    patch = pd.DataFrame(rows).sort_values(["date", "board", "is_st"]).reset_index(drop=True)

    out = cfg.CLEAN_DIR / "price_limit_extended.parquet"
    patch.to_parquet(out, engine="pyarrow", compression="zstd", index=False)

    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "gap_start": gap_start,
        "gap_end": str(d["date"].max()),
        "gap_trade_days": int(d["date"].nunique()),
        "patch_rows": int(len(patch)),
        "method": "segment-constant, evidence from pctChg (NOT close/preclose-1)",
        "evidence": evidence,
        "uncertain_days": uncertain,
        "changed_groups": [e for e in evidence if e["changed"]],
        "note": "补丁绝不写回原始库；由 01_build_clean.py 读取后合并。",
    }
    rp = cfg.META_DIR / "price_limit_rebuild_report.json"
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    LOG.info("补丁 %d 行 -> %s", len(patch), out)
    LOG.info("证据报告 -> %s", rp)
    LOG.info("与最后已知值不一致的组: %d；不确定日: %d；耗时 %.1fs",
             len(report["changed_groups"]), len(uncertain), time.time() - t0)
    if uncertain:
        LOG.warning("不确定日样例: %s", uncertain[:5])


if __name__ == "__main__":
    main()
