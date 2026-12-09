"""现行组合层评估：rank_gbdt_causal Top5 等权在因果尺上的核验（阶段 E/F 定案）。

口径（设计 02 §4 / 日志 49-50-54）：
  - 现行组合层只有 rank_gbdt_causal Top5 等权；market/industry/stage 均不进。
  - 评价尺 = causal（已确认上行入场 + R1/R2/TRAIL 出场，纯实时）；旧尺 legacy 含前视已作废。
  - rank 分数在全样本上预测（因果池含非事件行，不能用 only_events=True 的旧池）。
  - Top5 净收益扣 COST_RT=0.0021；同日随机抽 5 零假设；rank 五分位单调性。
  - 双 seed 7/27；**核验产物另存 data/experiments/combo_verify/rank_combo_eval.json，
    不覆盖历史存档 data/_meta/rank_retrain_eval.json**（后者含 rank_gbdt_s7 旧模型对照，
    是日志 49/50 的取证数据）。59_causal_vs_legacy 同口径但对照 legacy vs causal 两尺。

本脚本是从 scripts/diagnostics/62_rank_retrain_eval.py 规范而来：
  - 入口归位到 scripts/eval/（组合层评估职责）；
  - 去掉 importlib 动态加载 59 的脆弱写法，直接 import core.eval.ruler；
  - 口径不变，产物独立另存。

性能：load_rank_panel(2023-24) + GBDT 推理秒级；eval_ruler 的零假设为
  reps×days 的逐日 rng.choice（默认 reps=1000），实测约几十秒。执行前可先 --reps 100 测速。

用法：
    python scripts/eval/62_rank_combo_eval.py --reps 1000
    python scripts/eval/62_rank_combo_eval.py --reps 100 --out <path>   # smoke
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from config import pipeline as cfg
from core.data.panels import RANK_EXTRA_COLS, rank_pool_columns, load_rank_panel
from core.models.artifact import latest, load_bundle
from core.eval.ruler import eval_ruler

SEEDS = (7, 27)
DEFAULT_OUT = (cfg.ROOT / "data" / "experiments" / "combo_verify"
               / "rank_combo_eval.json")
DEFAULT_REPS = 1000


def _latest(model: str, seed: int) -> Path:
    p = latest(model, seed)
    if p is None:
        raise SystemExit(f"缺少 {model} seed={seed} 的产物")
    return p


def score(model: str, seed: int) -> pd.DataFrame:
    """在 2023-24 全样本上预测 rank 分数（因果池含非事件行）。"""
    panel = load_rank_panel((2023, 2024), feature_cols=rank_pool_columns(),
                            only_events=False, extra_cols=RANK_EXTRA_COLS)
    b = load_bundle(_latest(model, seed))
    X = b["norm"].transform(panel[b["features"]].to_numpy(float))
    return pd.DataFrame({"date": panel["date"].astype(str),
                         "code": panel["code"].astype(str),
                         "rank": b["booster"].predict(X)})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=DEFAULT_REPS)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args()

    out: dict = {}
    for seed in SEEDS:
        print(f"[score] rank_gbdt_causal seed={seed} ...", flush=True)
        sc = score("rank_gbdt_causal", seed)
        print(f"[eval] 因果尺 reps={a.reps} ...", flush=True)
        r = eval_ruler("causal", sc, reps=a.reps)
        out[f"rank_gbdt_causal_s{seed}"] = r
        print(f"  days={r['days']} pool={r['pool_net']:+.4f} top5={r['top5_net']:+.4f} "
              f"excess={r['excess_vs_pool']:+.4f} p={r['p_random']:.4f}", flush=True)
        print("  quintiles:", [q["ret"] for q in r["quintiles"]], flush=True)

    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"[write] {p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
