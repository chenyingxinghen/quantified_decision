"""OOS 组合层评估：rank_gbdt_causal 在隔离 OOS 目录上的一次性报告。

口径与 62_rank_combo_eval.py 完全一致，只把样本切到 OOS：
  - 模型：artifacts/models/rank_gbdt_causal 的双 seed 最新产物，不改权重；
  - 面板：QUANTIFIED_DATA_DIR 指向的隔离 OOS 目录（必须显式提供）；
  - 评价尺：labels_causal_{2025,2026}，只报一次，不调参不回填；
  - 成本/随机零假设/Top5：沿用 core.eval.ruler 的原值（COST_RT=0.0021 等）。

用法：
    QUANTIFIED_DATA_DIR=<隔离OOS目录> python scripts/eval/81_oos_rank_eval.py \
        --start 2025-01-01 --end 2026-12-08 --reps 1000
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from config import pipeline as cfg
from core.data.panels import RANK_EXTRA_COLS, rank_pool_columns, load_rank_panel
from core.eval.ruler import eval_ruler
from core.models.artifact import latest, load_bundle

SEEDS = (7, 27)
YEARS = (2025, 2026)
DEFAULT_OUT = cfg.DATA_DIR / "eval" / "rank_causal_oos.json"
DEFAULT_SCORES = cfg.DATA_DIR / "eval" / "rank_causal_oos_scores.parquet"


def _latest(seed: int) -> Path:
    p = latest("rank_gbdt_causal", seed)
    if p is None:
        raise SystemExit(f"缺少 rank_gbdt_causal seed={seed} 的产物")
    return p


def score(seed: int) -> pd.DataFrame:
    panel = load_rank_panel(YEARS, feature_cols=rank_pool_columns(),
                            only_events=False, extra_cols=RANK_EXTRA_COLS)
    b = load_bundle(_latest(seed))
    X = b["norm"].transform(panel[b["features"]].to_numpy(float))
    return pd.DataFrame({"date": panel["date"].astype(str),
                         "code": panel["code"].astype(str),
                         "seed": seed,
                         "rank": b["booster"].predict(X)})


def main() -> int:
    if not os.environ.get("QUANTIFIED_DATA_DIR"):
        raise SystemExit("必须显式设置 QUANTIFIED_DATA_DIR 指向隔离 OOS 目录")
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2025-01-01")
    ap.add_argument("--end", default="2026-12-08")
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--scores", default=str(DEFAULT_SCORES))
    a = ap.parse_args()

    out: dict = {}
    frames = []
    for seed in SEEDS:
        print(f"[score] rank_gbdt_causal seed={seed} OOS ...", flush=True)
        sc = score(seed)
        frames.append(sc)
        print(f"[eval] causal OOS {a.start}..{a.end} reps={a.reps} ...", flush=True)
        r = eval_ruler("causal", sc, reps=a.reps, years=YEARS, start=a.start, end=a.end)
        out[f"rank_gbdt_causal_s{seed}"] = r
        print(f"  days={r['days']} pool={r['pool_net']:+.4f} top5={r['top5_net']:+.4f} "
              f"excess={r['excess_vs_pool']:+.4f} p={r['p_random']:.4f}", flush=True)
        print("  quintiles:", [q["ret"] for q in r["quintiles"]], flush=True)

    out["spec"] = {"window": [a.start, a.end], "years": list(YEARS), "reps": a.reps,
                   "data_dir": str(cfg.DATA_DIR), "seeds": list(SEEDS),
                   "note": "report_once OOS; 不调参、不回填、不改现役面板"}
    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    sp = Path(a.scores)
    sp.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_parquet(sp, engine="pyarrow", compression="zstd", index=False)
    print(f"[write] {p}\n[write] {sp}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
