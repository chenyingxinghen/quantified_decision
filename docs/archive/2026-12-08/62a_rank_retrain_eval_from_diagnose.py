"""A 路验证：因果尺上三模型对照（旧 rank / 新因果 rank，2 seed）。

复用 59_causal_vs_legacy.py 的 eval_ruler，但分数来源换成指定模型。
输出：data/development/_meta/rank_retrain_eval.json
"""
from __future__ import annotations

import sys
import json
import importlib.util
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd

from config import pipeline as cfg
from core.data.panels import RANK_EXTRA_COLS, rank_pool_columns, load_rank_panel
from core.models.artifact import load_bundle

_spec = importlib.util.spec_from_file_location("m59", Path(__file__).resolve().parents[2]
                                                / "scripts/diagnose/59_causal_vs_legacy.py")
m59 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m59)


def score(model: str, seed: int) -> pd.DataFrame:
    panel = load_rank_panel((2023, 2024), feature_cols=rank_pool_columns(),
                            only_events=False, extra_cols=RANK_EXTRA_COLS)
    b = load_bundle(_latest(model, seed))
    X = b["norm"].transform(panel[b["features"]].to_numpy(float))
    return pd.DataFrame({"date": panel["date"].astype(str),
                         "code": panel["code"].astype(str),
                         "rank": b["booster"].predict(X)})


def _latest(model: str, seed: int) -> Path:
    from core.models.artifact import latest
    p = latest(model, seed)
    if p is None:
        raise SystemExit(f"缺 {model} seed={seed}")
    return p


def main() -> None:
    out = {}
    # 旧模型的分数（59 脚本里已有）
    old = score("rank_gbdt", 7)
    print("[旧 rank_gbdt] 在因果尺上 ...")
    out["rank_gbdt_s7"] = m59.eval_ruler("causal", old, reps=1000)
    for seed in (7, 27):
        sc = score("rank_gbdt_causal", seed)
        print(f"[因果 rank seed{seed}] 在因果尺上 ...")
        out[f"rank_gbdt_causal_s{seed}"] = m59.eval_ruler("causal", sc, reps=1000)
        r = out[f"rank_gbdt_causal_s{seed}"]
        print(f"  days={r['days']} pool={r['pool_net']:+.4f} top5={r['top5_net']:+.4f} "
              f"excess={r['excess_vs_pool']:+.4f} p={r['p_random']:.4f}")
        print("  quintiles:", [q["ret"] for q in r["quintiles"]])
    p = cfg.META_DIR / "rank_retrain_eval.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"-> {p}")


if __name__ == "__main__":
    main()
