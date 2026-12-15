"""Compute observed daily MDE and seed stability from frozen development scores."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "data/experiments/archive/261210/nn_diagnostics/sweep39/attempt01"
OUTPUT = ROOT / "data/experiments/model_diagnostics/stage0_sweep39_widths.json"
MODELS = ("r1", "r3", "r5", "r7")
SEEDS = (7, 27)
METRICS = ("net_active", "wic1", "wic3", "wic5", "wic7", "excess1", "excess3", "excess5", "excess7")


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    folds = {}
    for year in (2021, 2022):
        folder = SOURCE / f"wf{year}"
        metrics = {}
        for model in MODELS:
            for seed in SEEDS:
                path = folder / f"{model}_s{seed}_test_daily.parquet"
                d = pd.read_parquet(path)
                for col in METRICS:
                    x = d[col].dropna().to_numpy(float)
                    if len(x) < 2:
                        continue
                    sd = float(np.std(x, ddof=1))
                    metrics.setdefault(col, []).append({"model": model, "seed": seed, "n": len(x),
                        "mean": float(x.mean()), "sd": sd,
                        "mde80": float(2.8 * sd / np.sqrt(len(x))),
                        "days_for_0_03pp": int(np.ceil((2.8 * sd / 0.0003) ** 2)) if col in ("net_active", "excess1", "excess3", "excess5", "excess7") else None})
        seed_stats = {}
        for model in MODELS:
            a, b = (pd.read_parquet(folder / f"{model}_s{seed}_test.parquet", columns=["date", "code", "score"])
                    for seed in SEEDS)
            common_scores = a.merge(b, on=["date", "code"], suffixes=("_s7", "_s27"), validate="one_to_one")
            widths = (5, 20, 50, 100)
            joint = {k: [] for k in widths}
            component = {k: [] for k in widths}
            for _, group in common_scores.groupby("date", sort=True):
                s = group.sort_values('code')[['score_s7', 'score_s27']]
                order = np.argsort(-s.to_numpy(), axis=0, kind='stable')
                ensemble = np.argsort(-s.rank(pct=True).mean(axis=1).to_numpy(), kind='stable')
                for k in widths:
                    left, right = order[:k].T
                    avg = ensemble[:k]
                    joint[k].append(len(np.intersect1d(left, right)) / len(left))
                    component[k].append(sum(len(np.intersect1d(x, avg)) for x in (left, right)) / (2 * len(avg)))
            da, db = (pd.read_parquet(folder / f"{model}_s{seed}_test_daily.parquet") for seed in SEEDS)
            common_daily = da.merge(db, on="date", suffixes=("_s7", "_s27"), validate="one_to_one")
            delta = (common_daily.net_active_s7 - common_daily.net_active_s27).dropna().to_numpy()
            se = float(delta.std(ddof=1) / np.sqrt(len(delta)))
            seed_stats[model] = {"common_candidates": len(common_scores), "days": len(joint[5]),
                "same_model_cross_seed_by_width": {str(k): float(np.mean(v)) for k, v in joint.items()},
                "ensemble_component_overlap_by_width": {str(k): float(np.mean(v)) for k, v in component.items()},
                "within_family_seed_difference_net_active_mde80_iid": 2.8 * se,
                "net_active_correlation": float(common_daily.net_active_s7.corr(common_daily.net_active_s27)),
                "net_active_abs_diff_mean": float(np.mean(np.abs(delta)))}
        folds[str(year)] = {"metrics": metrics, "same_model_cross_seed": seed_stats}
    result = {"protocol": "frozen_scores_stage0_descriptive_only", "years": [2021, 2022],
              "warning": "2021/2022 have been used for selection; not independent confirmation and no OOS read",
              "mde_rule": "80% power, two-sided normal approximation: 2.8 * daily_sd / sqrt(n); not HAC adjusted",
              "folds": folds}
    with OUTPUT.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(OUTPUT)


if __name__ == "__main__":
    main()
