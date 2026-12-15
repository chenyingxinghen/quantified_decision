"""Stage 1 Δ(k) 统计层（P0）的独立验证。

覆盖
----
1. Holm step-down 与独立的暴力实现对拍（含单调性、下界）
2. 配对 t：已知效应必须检出、纯噪声不得显著、单种子不得给结论
3. 形状判据：increasing / flat / decreasing 三态
4. 细胞枚举与预注册比较数一致；k=4 的 LOFO 背景必须与待测组互斥且并集为全集
5. 抽样口径：固定比例（不是固定条数），且各年保留率一致

用法： python tests/test_ablation_stats.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import scripts
scripts.__path__.append(str(ROOT / 'scripts/pipeline/archive/261210'))

from config import pipeline as cfg  # noqa: E402
from config import ablation as ab  # noqa: E402

PASS = 0
FAIL = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"PASS {name} {detail}")
    else:
        FAIL += 1
        print(f"FAIL {name} {detail}")


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def holm_bruteforce(pvals: dict[str, float], m: int) -> dict[str, float]:
    """独立实现：对每个 p 取 max_{j<=rank} (m-j+1)*p_(j)，用嵌套循环写，不用累加器。"""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    out = {}
    for i, (k, p) in enumerate(items, start=1):
        adj = max((m - j + 1) * pp for j, (_, pp) in enumerate(items[:i], start=1))
        out[k] = min(1.0, adj)
    return out


def main() -> int:
    s = _load("s29b", "scripts/pipeline/archive/261210/29b_ablation_stats.py")
    a29 = _load("a29", "scripts/pipeline/archive/261210/29_ablation_delta_k.py")

    # ---------- 1. Holm ----------
    pv = {"a": 0.001, "b": 0.004, "c": 0.02, "d": 0.03, "e": 0.2}
    got = s.holm(pv)
    got.pop("_meta", None)
    ref = holm_bruteforce(pv, ab.N_COMPARISONS)
    err = max(abs(got[k]["p_holm"] - ref[k]) for k in pv)
    check("holm_与独立实现一致", err < 1e-9, f"max_err={err:.2e}")
    check("holm_单调不减",
          all(got[k]["p_holm"] >= pv[k] - 1e-12 for k in pv))
    order = sorted(pv, key=lambda k: pv[k])
    check("holm_沿排序单调",
          all(got[order[i]]["p_holm"] <= got[order[i + 1]]["p_holm"] + 1e-12
              for i in range(len(order) - 1)))
    # N 用预注册比较数（19）：最小 p=0.001 → 19×0.001=0.019 < 0.05 → 拒绝
    check("holm_最小p被拒绝", got["a"]["reject"] is True,
          f"p_holm={got['a']['p_holm']}")
    # N 必须等于实际执行细胞数，否则校正分母与比较数脱节
    check("holm_分母等于细胞数", ab.N_COMPARISONS == len(ab.ablation_cells()),
          f"N={ab.N_COMPARISONS} cells={len(ab.ablation_cells())}")

    # ---------- 2. 配对 t ----------
    strong = s.paired_t([0.050, 0.052, 0.049, 0.051, 0.048])
    check("配对t_已知效应显著", strong["p"] is not None and strong["p"] < 0.01,
          f"t={strong['t']} p={strong['p']}")
    noise = s.paired_t([0.01, -0.02, 0.03, -0.015, 0.005])
    check("配对t_噪声不显著", noise["p"] > 0.2, f"t={noise['t']} p={noise['p']}")
    one = s.paired_t([0.05])
    check("配对t_单种子不给结论", one["t"] is None and one["p"] is None, str(one))
    neg = s.paired_t([-0.050, -0.052, -0.049, -0.051, -0.048])
    check("配对t_负效应可检出", neg["t"] is not None and neg["t"] < -3, f"t={neg['t']}")

    # ---------- 3. 形状判据 ----------
    check("shape_递增", s.classify_shape({0: 0.00, 1: 0.01, 2: 0.02, 3: 0.03}, 0.002)
          == "increasing")
    check("shape_递减", s.classify_shape({0: 0.03, 1: 0.02, 2: 0.01, 3: 0.00}, 0.002)
          == "decreasing")
    check("shape_噪声内判平坦",
          s.classify_shape({0: 0.0100, 1: 0.0105, 2: 0.0098, 3: 0.0102}, 0.002) == "flat")
    check("shape_单点不足",
          s.classify_shape({0: 0.01}, 0.001) == "insufficient")

    # ---------- 4. 细胞枚举 / LOFO ----------
    cells = ab.ablation_cells()
    check("细胞数等于预注册N", len(cells) == ab.N_COMPARISONS,
          f"{len(cells)} vs {ab.N_COMPARISONS}")
    lofo = [(g, k, bk) for g, k, bk in cells if k == len(ab.GROUPS) - 1]
    check("LOFO_每组各一次", sorted(g for g, _, _ in lofo) == sorted(ab.GROUPS),
          f"{len(lofo)} 个")
    check("LOFO_背景与待测组互斥",
          all(g not in bk for g, _, bk in lofo))
    check("LOFO_并集为全集",
          all(set(bk) | {g} == set(ab.GROUPS) for g, _, bk in lofo))
    check("非LOFO细胞无重复", len({(g, k) for g, k, _ in cells}) == len(cells))
    check("LOFO_ONLY_仅k=4", (not ab.LOFO_ONLY
                              or all(k == len(ab.GROUPS) - 1 for _, k, _ in cells)))

    # ---------- 4b. 三臂可运行（MLP 预算锁死、可复现）----------
    check("MLP预算写死", all(hasattr(a29, n) for n in
                          ("MLP_HIDDEN", "MLP_EPOCHS", "MLP_BATCH", "MLP_LR")))
    rng = np.random.default_rng(0)
    n_tr, n_va = 4000, 1000
    tr = pd.DataFrame({"a_cs": rng.random(n_tr), "b_cs": rng.random(n_tr),
                       "event_return_resid": rng.normal(0, 0.05, n_tr)})
    va = pd.DataFrame({"a_cs": rng.random(n_va), "b_cs": rng.random(n_va),
                       "event_return_resid": rng.normal(0, 0.05, n_va)})
    ok_arms = {}
    for arm in ab.MODEL_ARMS:
        try:
            p = a29.fit_predict(tr, va, ["a_cs", "b_cs"], arm, seed=ab.SEEDS[0])
            ok_arms[arm] = (len(p) == n_va and np.isfinite(p).all())
        except Exception as e:  # noqa: BLE001
            ok_arms[arm] = False
            print(f"  [臂不可用] {arm}: {e}")
    check("三臂均可运行", all(ok_arms.values()), str(ok_arms))
    if ok_arms.get("mlp3"):
        p1 = a29.fit_predict(tr, va, ["a_cs", "b_cs"], "mlp3", seed=ab.SEEDS[0])
        p2 = a29.fit_predict(tr, va, ["a_cs", "b_cs"], "mlp3", seed=ab.SEEDS[0])
        check("MLP同种子可复现", float(np.max(np.abs(p1 - p2))) == 0.0)

    # ---------- 5. 抽样口径 ----------
    check("抽样为固定比例", hasattr(ab, "SAMPLE_FRAC") and 0 < ab.SAMPLE_FRAC < 1,
          f"SAMPLE_FRAC={ab.SAMPLE_FRAC}")
    check("不再使用固定条数",
          not hasattr(a29, "SAMPLE_PER_DAY"), "SAMPLE_PER_DAY 已移除")
    # 按日抽样保留率应接近 SAMPLE_FRAC，且不随当年股票数变化
    rates = {}
    for y in (2015, 2022):
        d = a29.load_panel([y], [], sample=True, seed=ab.SEEDS[0])
        lab = pd.read_parquet(cfg.LABELS_DIR / f"labels_{y}.parquet",
                              columns=["date", "is_censored"])
        full = lab[lab["is_censored"] == 0].groupby("date").size()
        got = d.groupby("date").size()
        rates[y] = float(got.sum() / full.sum())
    check("抽样率接近设定值",
          all(abs(r - ab.SAMPLE_FRAC) < 0.02 for r in rates.values()),
          ", ".join(f"{y}={r:.3f}" for y, r in sorted(rates.items())))
    check("抽样率不随年份漂移",
          abs(rates[2015] - rates[2022]) < 0.02,
          f"2015={rates[2015]:.3f} 2022={rates[2022]:.3f}")

    print(f"\n结果：{PASS} PASS / {FAIL} FAIL")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
