"""§26 已保存分数的收益复核。只读同窗 NN 与折外 GBDT 分数，不拟合、不加载模型。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import pipeline as cfg
from core.data.calendar import calendar_range
from core.eval import tilt
from core.eval.model_evaluation import EvaluationWindow, development_path, read_score_table
from scripts.experiments.return_path_joint_protocol import DEV, KEY, OUT, ROOT, SEEDS, sha256

DEST = OUT.parent / "nn_diagnostics"
FIT_REPORT = DEST / "pairwise_binned_gain_tilt.json"
RESULT = DEST / "pairwise_score_returns.json"
MODELS = ("gbdt_oof", "mse", "pairwise", "bins-5", "bins-10", "bins-20")
WIDTHS = (5, 20, 50, 200)
BOOT = (tilt.BLOCK_DAYS, tilt.BOOT_REPS, tilt.BOOT_SEED)


def profile(scores, returns):
    if not scores[KEY].equals(returns[KEY]):
        raise ValueError("收益与全候选分数的键或顺序不一致")
    ic = tilt._rank_ic_block(scores.assign(r1=returns['r1']), WIDTHS, *BOOT)
    summary, daily = {}, {}
    for n in (*WIDTHS, None):
        name = f"top{n}" if n else "continuous_tilt"
        s = tilt.tilt_series(scores, returns, kind="breadth" if n else "tilt", top_n=n or 0)
        fees = s['cost']
        net_active = s['active'] - fees
        summary[name] = {**tilt._arm_report(s, *BOOT), "net_active": tilt._summ(net_active, *BOOT)}
        daily[name] = pd.Series(net_active, index=s['dates'])
    return {"rank_ic": ic, "widths": summary}, daily


def run(fit_report=FIT_REPORT):
    if cfg.DATA_DIR != cfg.ACTIVE_DATA_DIR:
        raise ValueError("本轮仅核对现役开发期分数/报价")
    fit_report = development_path(fit_report)
    if fit_report.parent != DEST or fit_report.suffix != '.json':
        raise ValueError("拟合报告须位于 nn_diagnostics/ 下")
    fit = json.loads(fit_report.read_text(encoding='utf-8'))
    arms = tuple(fit['arms'])
    if (arms not in (MODELS[1:], MODELS[1:3]) or tuple(fit['seeds']) != SEEDS
            or not fit['fit_label_maturity_before_split']):
        raise ValueError("拟合报告与冻结的目标、种子或训练成熟边界不符")
    ref = development_path(OUT / "oof_scores.parquet")
    hashes = {ref: sha256(ref)}
    if hashes[ref] != json.loads((OUT / "oof_manifest.json").read_text(encoding="utf-8"))['score_sha256']:
        raise ValueError("折外 GBDT 分数与其冻结清单不符")
    report = {"protocol": "section26_saved_score_returns", "breadth": list(WIDTHS), "ladder": tilt.LADDER,
              "buy_cost": tilt.BUY_COST, "sell_cost": tilt.SELL_COST, "block_days_reps_seed": BOOT,
              "net": "gross - buy/sell costs", "net_active": "net - same-candidate equal-weight gross",
              "return_unit": "pp per trading day (means and CI); rank IC dimensionless", "windows": {}}
    for w in DEV:
        window = EvaluationWindow(w.start, w.end)
        days = calendar_range(w.start, w.end)
        if len(days) != w.days:
            raise ValueError(f"{w.name} 开发期市场日历不符")
        bars = pd.read_parquet(development_path(cfg.CLEAN_DIR / f"daily_{w.start[:4]}.parquet"),
                               columns=list(tilt.BAR_COLUMNS), filters=[('date', '>=', w.start), ('date', '<=', w.end)])
        quotes = tilt.next_open_returns(bars, days, start=w.start, end=w.end, quote_end=w.end)
        keys, returns = None, None
        rows = {}
        for seed in SEEDS:
            by_model = {}
            for name in ("gbdt_oof", *arms):
                is_ref = name == "gbdt_oof"
                source = {} if is_ref else fit['dev'][f"{name}/s{seed}"][w.name]
                path = ref if is_ref else development_path(ROOT / source['score_file'])
                if not is_ref and not path.is_relative_to(DEST):
                    raise ValueError(f"分数不在本项目的实验目录：{path}")
                if path not in hashes:
                    hashes[path] = sha256(path)
                if 'sha256' in source and hashes[path] != source['sha256']:
                    raise ValueError(f"归档分数 SHA-256 不符：{path}")
                model = read_score_table(path, window, score_column="rank" if is_ref else "score", seed=seed)
                scores = model.scores.sort_values(KEY, ignore_index=True)
                if model.coverage != "full" or len(scores) != w.rows:
                    raise ValueError(f"{name}/{seed}/{w.name} 并非完整截面")
                if keys is None:
                    keys = scores[KEY]
                    if not np.array_equal(keys['date'].unique(), days):
                        raise ValueError("分数未覆盖全部信号日")
                    returns = keys.merge(quotes, on=KEY, how="left", validate="one_to_one", indicator=True)
                    if not returns['_merge'].eq('both').all():
                        raise ValueError("T 日候选缺报价键")
                    returns = returns.drop(columns='_merge')  # 不去除未成熟与缺报价行。
                item, by_model[name] = profile(scores, returns)
                rows[f"{name}/s{seed}"] = {**item, "score_file": path.relative_to(ROOT).as_posix()}
            for name, series in by_model.items():
                diffs = {}
                for base in ("mse", "gbdt_oof"):
                    if name == base:
                        continue
                    diffs[base] = {}
                    for width, x in series.items():
                        other = by_model[base][width]
                        if not x.index.equals(other.index):
                            raise ValueError(f"{w.name}/{seed}/{name}/{width} 配对日期不同")
                        diffs[base][width] = tilt._summ((x - other).to_numpy(), *BOOT)
                rows[f"{name}/s{seed}"]["paired_net_active_minus"] = diffs
        report['windows'][w.name] = {"start": w.start, "end": w.end, "quote_end": w.end,
                                     "signal_days": w.days, "candidates": w.rows, "models": rows}
    report['score_sha256'] = {p.relative_to(ROOT).as_posix(): h for p, h in hashes.items()}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit-report', type=Path, default=FIT_REPORT, help='已含 score_file 的训练报告；绝不触发训练')
    parser.add_argument('--save-result', action='store_true')
    args = parser.parse_args()
    fit_report = development_path(args.fit_report)
    result = RESULT if fit_report == FIT_REPORT else DEST / f"{fit_report.stem}_returns.json"
    if args.save_result and result.exists():
        raise FileExistsError(f"拒绝覆盖：{result}")
    text = json.dumps(run(fit_report), ensure_ascii=False, indent=2, allow_nan=False)
    if args.save_result:
        with result.open('x', encoding='utf-8') as f:
            f.write(text + '\n')
        print(result)
    else:
        print(text)


if __name__ == '__main__':
    main()
