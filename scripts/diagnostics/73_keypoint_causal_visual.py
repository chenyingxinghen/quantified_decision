"""关键点标签 v2-causal 的 K 线可视化复核。

复用 `45_keypoint_visual.py` 的选样与绘图逻辑，只把面板切到 `keypoint_causal`、
标定切到 `keypoint_scale_calib_causal.json`，并把说明文字改成因果状态机口径。
输出自包含 HTML：K 线 + nav + S/M/L 三条色带 + 确认日圆点与段连线 + 逐日标签表。

用法：
    python scripts/diagnostics/73_keypoint_causal_visual.py
    python scripts/diagnostics/73_keypoint_causal_visual.py --codes 000001 301213 --out data/_meta/keypoint_causal_visual.html
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import labels as lb  # noqa: E402
from config import pipeline as cfg  # noqa: E402


def _load_base():
    path = Path(__file__).resolve().parent / "45_keypoint_visual.py"
    spec = importlib.util.spec_from_file_location("kp_visual_base", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _causal_template(base: str) -> str:
    s = base.replace("关键点标签 v2 — K 线复核", "关键点标签 v2-causal — K 线复核")
    s = s.replace(
        "规格 <code>docs/design/03_关键点趋势标签设计.md</code>。三尺度 zigzag：",
        "规格 <code>docs/archive/2026-12-08/05_关键点标签因果化.md</code>。因果状态机：U/D 在 t 日穿越阈值时确认，"
        "中心锚定确认日，只使用 t 及以前信息。三尺度：",
    )
    s = s.replace(
        "阈值 <code>θ_k = k_k·ATR20/close</code>，k 见每卡 meta。枢轴按<b>它开启的段</b>命名："
        "开启上升段 → <b class=\"u\">U 上升起点</b>（低点），\n"
        "开启下降段 → <b class=\"d\">D 下降起点</b>（高点）。",
        "阈值 <code>θ_k = k_k·ATR20/close</code>，k 见每卡 meta。<b>因果版</b>："
        "<b class=\"u\">U</b>=从近期低点上涨超过 θ_k，<b class=\"d\">D</b>=从近期高点下跌超过 θ_k；"
        "确认日即标签中心，不再由未来端点追认。",
    )
    return s


def main() -> int:
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--start", default="2023-01-01")
    ap.add_argument("--end", default="2024-12-31")
    ap.add_argument("--codes", nargs="*", default=None)
    ap.add_argument("--win", type=int, default=130)
    ap.add_argument("--pad-right", type=int, default=20, dest="pad_right")
    ap.add_argument("--out", default=str(ROOT / "docs" / "work_log" / "74_关键点标签v2-causal标注复核.html"))
    a = ap.parse_args()

    m = _load_base()
    m.KP_DIR = cfg.LABELS_DIR / "keypoint_causal"
    m._TEMPLATE = _causal_template(m._TEMPLATE)

    cal = json.loads((cfg.META_DIR / "keypoint_scale_calib_causal.json").read_text(encoding="utf-8"))
    ks = {s: float(cal["k"][s]) for s in lb.KEYPOINT_SCALES}

    cols = ["code", "date"] + [f"c{s}" for s in lb.KEYPOINT_SCALES]
    lab = m._load_labels(a.split, cols)
    lab = lab[(lab["date"] >= a.start) & (lab["date"] <= a.end)]
    print(f"[load] {len(lab):,} 行 / {lab['code'].nunique()} 票 / {time.time()-t0:.1f}s")

    if a.codes:
        picks = [("指定", list(a.codes))]
    else:
        picks = list(m._scan_candidates(lab).items())
    print("[scan] " + ", ".join(f"{k}: {v}" for k, v in picks))

    ohlc = m._load_ohlc(a.start, a.end)
    cards = []
    seen: set[str] = set()
    for tag, codes in picks:
        for code in codes:
            if code in seen:
                continue
            sub = lab[lab["code"] == code]
            if sub.empty:
                continue
            e = (sub["cL"] != 0).astype(int) + (sub["cS"] != 0).astype(int)
            ser = pd.Series(e.to_numpy(), index=sub["date"].to_numpy()).sort_index()
            if len(ser) > a.win:
                roll = ser.rolling(a.win).sum()
                if roll.notna().any():
                    end_i = int(np.nanargmax(roll.to_numpy()))
                    d0 = ser.index[max(0, end_i - a.win + 1)]
                    d1 = ser.index[min(len(ser) - 1, end_i + a.pad_right)]
                else:
                    d0, d1 = ser.index[0], ser.index[min(a.win - 1, len(ser) - 1)]
            else:
                d0, d1 = ser.index[0], ser.index[-1]
            card = m._slice(lab, ohlc, code, str(d0)[:10], str(d1)[:10])
            if card:
                card["tag"] = tag
                cards.append(card)
                seen.add(code)
                print(f"  {code} {tag}: {card['n']} 日 {card['date'][0]}~{card['date'][-1]}")

    if not cards:
        raise SystemExit("没有可用的示例段")

    meta = {"source": f"v2-causal {a.split} {a.start}~{a.end}", "k": ks}
    html = m._build_html(cards, ks, meta)
    Path(a.out).write_text(html, encoding="utf-8")
    print(f"[write] {a.out}  ({len(html)/1024:.0f} KB, {len(cards)} 卡, {time.time()-t0:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
