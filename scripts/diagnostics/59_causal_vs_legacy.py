"""因果尺 vs 旧尺：同一 rank 模型在两种评价尺下的表现对照。

这是决定阶段 F 是否开箱的关键实验：
  旧尺（labels_{y}）      = 事后枢轴段幅捕获，含前视（日志 47 §1）
  因果尺（labels_causal_{y}）= 已确认上行入场 + R1/R2/TRAIL 出场，纯实时

对两把尺分别算：
  - 池内等权（基线）
  - rank Top5 净收益（扣 COST_RT）与 lift
  - 同日随机抽 5 的零假设（同池同预算）
  - rank 分五层的逐笔收益（看是否单调）

rank 分数用 rank_gbdt bundle 在**全样本**上预测（因果池含非事件行，
不能用 only_events=True 的旧池），二进制键对齐即可。

产出：data/_meta/causal_vs_legacy.json
"""
from __future__ import annotations

import sys
import json
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
warnings.filterwarnings("ignore")

import pandas as pd

from config import pipeline as cfg
from core.data.panels import load_rank_panel, rank_pool_columns, RANK_EXTRA_COLS
from core.models.artifact import load_bundle
from core.eval.ruler import (YEARS, VAL_CUT, COST_RT, TOP_K, REPS,
                             load_ruler, eval_ruler)  # 口径原语已抽到 core/eval/ruler.py


def rank_scores(seed: int = 7) -> pd.DataFrame:
    """全样本 rank 分数（一次预测，两个尺共用）。"""
    b = load_bundle(_latest("rank_gbdt", seed))
    panel = load_rank_panel(YEARS, feature_cols=rank_pool_columns(),
                            only_events=False, extra_cols=RANK_EXTRA_COLS)
    panel = panel.dropna(subset=["date", "code"]).reset_index(drop=True)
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
    sc = rank_scores(7)
    print(f"rank 分数 {len(sc)} 行")
    out = {"seed": 7, "top_k": TOP_K, "cost_rt": COST_RT, "val_cut": VAL_CUT}
    for kind in ("legacy", "causal"):
        print(f"[{kind}] 评估 ...")
        out[kind] = eval_ruler(kind, sc)
        r = out[kind]
        print(f"  days={r['days']} pool={r['pool_net']:+.4f} top5={r['top5_net']:+.4f} "
              f"lift={r['lift_vs_null']:.3f} p={r['p_random']:.4f}")
    # 差异分解
    out["delta_top5_net"] = out["causal"]["top5_net"] - out["legacy"]["top5_net"]
    out["delta_pool_net"] = out["causal"]["pool_net"] - out["legacy"]["pool_net"]
    p = cfg.META_DIR / "causal_vs_legacy.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"-> {p}")
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
