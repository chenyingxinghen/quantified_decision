"""统一模型评估：截面倾斜尺（选型）、因果事件尺（旧口径）、原引擎账户回放（闸门）。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.eval.model_evaluation import (
    RANK_MODEL, RANK_SEEDS, EvaluationWindow, development_path, evaluate_account, evaluate_ruler,
    evaluate_tilt, json_result, read_score_table, score_rank_bundles,
)
from core.eval.ruler import VAL_CUT
from core.eval.tilt import BLOCK_DAYS, BREADTH, BOOT_REPS, BUY_COST, LADDER, SELL_COST


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    modes = root.add_subparsers(dest="mode", required=True)
    tilt = modes.add_parser("tilt", help="截面倾斜尺：连续权重、逐日可加、成本分腿")
    account = modes.add_parser("account", help="用生产原引擎回放，比较账户净值")
    ruler = modes.add_parser("ruler", help="用因果尺检查选股，不计算账户净值")
    for cmd in (tilt, account, ruler):
        models = cmd.add_mutually_exclusive_group()
        models.add_argument("--research-rank", action="store_true", help="旧 62 的 rank_gbdt_causal 双 seed")
        models.add_argument("--bundle", action="append", type=Path, help="固定研究 Rank LightGBM 包，可重复指定")
        cmd.add_argument("--scores", type=Path, help="额外的一组 Parquet 分数（date/code/score）")
        cmd.add_argument("--score-column", help="分数列，例如旧研究导出的 rank；生产 TopK 使用 prob")
        cmd.add_argument("--seed", type=int, help="多种子 --scores 文件使用的一个 seed")
        cmd.add_argument("--coverage", choices=("full", "top-k"), help="分数文件覆盖；已知生产 TopK 自动识别")
        cmd.add_argument("--start", required=cmd is account, default="2023-01-01")
        cmd.add_argument("--end", required=cmd is account, default=VAL_CUT)
        cmd.add_argument("--out", type=Path, help="另存 JSON，拒绝覆盖（缺省仅打印）")
    tilt.add_argument("--breadth", default=",".join(str(n) for n in BREADTH),
                      help="宽度剖面的 N，逗号分隔；每档等权 TopN")
    tilt.add_argument("--ladder", type=int, default=LADDER, help="目标权重的摊入天数，固定不进搜索")
    tilt.add_argument("--no-tilt", action="store_true", help="只跑宽度剖面，不跑连续倾斜臂")
    tilt.add_argument("--buy-cost", type=float, default=BUY_COST, help="买入费率，仅用于分腿成本")
    tilt.add_argument("--sell-cost", type=float, default=SELL_COST, help="卖出费率，仅用于分腿成本")
    tilt.add_argument("--blocks", type=int, default=BLOCK_DAYS, help="自助连续块长度（交易日）")
    tilt.add_argument("--reps", type=int, default=BOOT_REPS, help="自助重复次数")
    ruler.add_argument("--pool", choices=("scored", "eligible"), default="scored",
                       help="scored=旧 62；eligible=旧跨项目全池基线/满 Top5")
    ruler.add_argument("--reps", type=int, default=1000, help="同日随机抽样重复次数")
    account.add_argument("--production-root", type=Path, default=ROOT.with_name("quantified_decision"))
    account.add_argument("--production-model", type=Path, help="可信的原项目 .pkl 或模型目录；可与研究分数同批回放")
    account.add_argument("--cache-dir", type=Path, help="覆盖原项目通用因子缓存，只读")
    account.add_argument("--min-confidence", type=float, help="原生生产策略置信度阈值，百分制")
    account.add_argument("--max-positions", required=True, type=int)
    account.add_argument("--buy-cost", required=True, type=float, help="买入费率，例如 0.005 = 0.5%%")
    account.add_argument("--sell-cost", required=True, type=float, help="卖出费率，例如 0.005 = 0.5%%")
    account.add_argument("--max-quote-rows", type=int, default=4_000_000, help="行情行数预算（含热身）")
    account.add_argument("--timeout", type=int, default=600, help="原引擎子进程墙钟预算（秒）")
    account.add_argument("--no-benchmark", action="store_true", help="跳过原等权基准；不改变账户轨迹")
    return root


def main(argv: list[str] | None = None) -> int:
    ap = parser()
    a = ap.parse_args(argv)
    try:
        window = EvaluationWindow(a.start, a.end)
        if a.scores is None and any(x is not None for x in (a.score_column, a.seed, a.coverage)):
            raise ValueError("score-column/seed/coverage 都需要 --scores")
        out = development_path(a.out) if a.out is not None else None
        if out is not None and (out.suffix.lower() != ".json" or out.exists()):
            raise ValueError("--out 必须为尚不存在的 JSON 文件")
        if a.mode == "ruler" and a.reps < 1:
            raise ValueError("reps 必须为正")
        if a.mode == "tilt" and (a.reps < 1 or a.blocks < 1 or a.ladder < 1):
            raise ValueError("reps / blocks / ladder 必须为正")
        breadth = tuple(int(x) for x in a.breadth.split(",") if x.strip()) if a.mode == "tilt" else ()
        if a.mode == "tilt" and (not breadth or any(n < 1 for n in breadth)):
            raise ValueError("--breadth 需为逗号分隔的正整数")
        if a.mode == "account" and (a.max_positions < 1 or a.max_quote_rows < 1 or a.timeout < 1
                                     or not all(0 <= c < 1 for c in (a.buy_cost, a.sell_cost))):
            raise ValueError("仓位/行数/超时必须为正；单边费率须在 [0,1) 内")
        models = []
        if a.scores is not None:
            scored = read_score_table(a.scores, window, score_column=a.score_column, seed=a.seed, coverage=a.coverage)
            pooled = a.mode == "ruler" and a.pool == "eligible"
            if scored.coverage != "full" and not pooled:
                raise ValueError("TopK 截断不能用于账户、倾斜尺或已评分全截面；只可用 ruler --pool eligible")
            models.append(scored)
        paths = a.bundle or []
        if a.research_rank:
            from core.models.artifact import latest

            for seed in RANK_SEEDS:
                path = latest(RANK_MODEL, seed)
                if path is None:
                    raise FileNotFoundError(f"缺少 {RANK_MODEL} seed={seed} 模型包")
                paths.append(path)
        if paths:
            models.extend(score_rank_bundles(paths, window))
        if a.mode == "account":
            report = evaluate_account(window, models, production_root=a.production_root,
                                      production_model=a.production_model, cache_dir=a.cache_dir,
                                      max_positions=a.max_positions, buy_cost=a.buy_cost, sell_cost=a.sell_cost,
                                      min_confidence=a.min_confidence, benchmark=not a.no_benchmark,
                                      timeout=a.timeout, max_quote_rows=a.max_quote_rows)
        elif a.mode == "tilt":
            report = evaluate_tilt(window, models, breadth=breadth, ladder=a.ladder,
                                   include_tilt=not a.no_tilt, buy_cost=a.buy_cost, sell_cost=a.sell_cost,
                                   blocks=a.blocks, reps=a.reps)
        else:
            report = evaluate_ruler(window, models, full_pool=a.pool == "eligible", reps=a.reps)
        content = json_result(report)
        if out is not None:
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("x", encoding="utf-8") as handle:
                handle.write(content + "\n")
            print(f"[write] {out}", file=sys.stderr)
        else:
            print(content)
    except (ValueError, OSError, RuntimeError) as exc:
        ap.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
