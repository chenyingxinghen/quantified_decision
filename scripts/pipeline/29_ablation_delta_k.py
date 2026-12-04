"""维度组 ρ(k) 消融执行骨架（协议见 config/ablation.py 与日志 11）。

用法
----
    python scripts/pipeline/29_ablation_delta_k.py --dry-run
    python scripts/pipeline/29_ablation_delta_k.py --run --groups G1 --ks 0 2
    python scripts/pipeline/29_ablation_delta_k.py --run --arms ridge

设计
----
- 特征 = `_cs` 列（模型输入口径），按维度组取列；
- 训练样本 = `is_censored=0`（删失不进 Huber 主项）；
- 切分严格时序：train ≤2022 / val 2023-24 / oos 2025-26（OOS 默认不评估）；
- 主判据 NDCG@5（按日截面），辅助 precision@5 / Top5 超额 / Rank IC；
- ρ(k) = Perf(M(B_k ∪ Gj)) − Perf(M(B_k))，B_k 由 DELETION_PATH 生成；
- 骨架默认 Ridge（无交互基线），LightGBM/MLP 需显式开启。

注意：本脚本默认只跑 `--dry-run`，正式执行需显式 `--run`，避免误触发长任务。
"""
from __future__ import annotations

import argparse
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
from config import ablation as ab  # noqa: E402
from scripts import common  # noqa: E402

LOG = common.get_logger("ablation", "ablation_delta_k.log")
SAMPLE_FRAC = ab.SAMPLE_FRAC   # 每日固定比例抽样（见 config/ablation.py）
ALPHA_RIDGE = 1.0

# ---- MLP3 预算（固定，不调参；三臂都不调，避免"调得更细"被读成"结构更优"）----
MLP_HIDDEN = (64, 32)          # 3 层：in→64→32→1
MLP_EPOCHS = 8                 # 固定 epoch，无早停、不按 Val 挑 epoch
MLP_BATCH = 8192
MLP_LR = 1e-3
MLP_PRED_CHUNK = 65536


# ---------------- 数据 ----------------
def group_columns() -> dict[str, list[str]]:
    """从 feature_groups.json 读维度组 → `_cs` 列。"""
    fg = json.loads((cfg.META_DIR / "feature_groups.json").read_text(encoding="utf-8"))
    out: dict[str, list[str]] = {g: [] for g in ab.GROUPS}
    for rec in fg["columns"]:
        if rec["status"] != "POOL":
            continue
        g = rec["group"]
        if g in out:
            out[g].append(rec["column"] + "_cs")
    return out


_CAL: np.ndarray | None = None


def trading_calendar() -> np.ndarray:
    global _CAL
    if _CAL is None:
        d = pd.read_parquet(cfg.CLEAN_DIR / "market_daily.parquet", columns=["date"])
        _CAL = np.array(sorted(d["date"].astype(str)))
    return _CAL


def purge_cutoff(end: str, days: int = 7) -> str:
    """7 交易日 purge 的信号日上限：信号日 + 7 个交易日内不得越过 split 边界。

    旧实现按 `exit_date <= split_end` 过滤，样本是否入选仍取决于 T+7 那一端
    是否有数据（2022 有 6,704、2024 有 7,702 条），存在跨段落数据依赖。
    改为按信号日截断后，入选完全由当日信息决定。
    """
    cal = trading_calendar()
    i = int(np.searchsorted(cal, end, side="right") - 1)
    return str(cal[max(0, i - days)])


def load_panel(years: list[int], cols: list[str], sample: bool, seed: int,
               split_end: str | None = None, eval_pool: bool = False) -> pd.DataFrame:
    """按年读 features(_cs) + labels，拼接后（可选）按日抽样。

    `eval_pool=True`：评估池 = **T 日全候选池**（含未来未触发退出的删失样本）。
        删失样本的 event_return 同样是完整可观测的 7 日收益，按它剔除等于用
        未来结果挑样本（2024 每日候选中位会从 5,062 掉到 3,002）。
        `eval_pool=False`：训练集只取非删失样本（协议口径，删失不进主项）。
    `split_end`：信号日截断到 `purge_cutoff(split_end)`，标签窗口不跨 split。
    """
    parts = []
    for y in years:
        fp = cfg.FEATURES_DIR / f"features_{y}.parquet"
        lp = cfg.LABELS_DIR / f"labels_{y}.parquet"
        if not (fp.exists() and lp.exists()):
            continue
        f = pd.read_parquet(fp, columns=["code", "date"] + cols)
        lab = pd.read_parquet(lp, columns=["code", "date", "exit_date",
                                           "event_return_resid", "is_censored"])
        d = f.merge(lab, on=["code", "date"], how="inner")
        if not eval_pool:
            d = d[d["is_censored"] == 0]
        if split_end:
            d = d[d["date"].astype(str) <= purge_cutoff(split_end)]
        if sample and len(d) > 0:
            # 按每日**固定比例**抽样：固定条数会让股票数少的早年保留比例过高
            # （2015 保留 23% vs 2022 保留 11%），等于给早期市场结构加权。
            # 用显式循环而非 groupby.apply：后者在 pandas 3 会把分组键列从结果中剔除。
            # 注意别复用外层 `parts`（按年累加），否则会把已收集的年份重复拼进来。
            day_parts = []
            for _, g in d.groupby("date", sort=False):
                n = max(1, int(round(len(g) * SAMPLE_FRAC)))
                day_parts.append(g.sample(min(n, len(g)), random_state=seed))
            d = pd.concat(day_parts, ignore_index=True)
        parts.append(d)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


# ---------------- 评估 ----------------
def _ndcg_at_k(pred: np.ndarray, true: np.ndarray, k: int = 5) -> float:
    order = np.argsort(-pred)[:k]
    rel = pd.Series(true).rank(pct=True).to_numpy()[order]     # 百分位作为相关性
    gains = 2 ** rel - 1
    disc = 1.0 / np.log2(np.arange(2, len(order) + 2))
    dcg = float((gains * disc).sum())
    ideal = np.sort(2 ** pd.Series(true).rank(pct=True).to_numpy() - 1)[::-1][:k]
    idcg = float((ideal * disc[:len(ideal)]).sum())
    return dcg / idcg if idcg > 0 else np.nan


def evaluate(pred: pd.Series, true: pd.Series, date: pd.Series) -> dict:
    """按日截面评估，返回均值与 t 值。"""
    df = pd.DataFrame({"p": pred, "y": true, "d": date})
    nd, pr, ex, ic = [], [], [], []
    for _, g in df.groupby("d", sort=False):
        if len(g) < ab.MIN_GROUP_FOR_TOPK:
            continue
        p, y = g["p"].to_numpy(), g["y"].to_numpy()
        nd.append(_ndcg_at_k(p, y))
        top = np.argsort(-p)[:ab.MIN_GROUP_FOR_TOPK]
        pr.append(float(y[top].mean()))
        ex.append(float(y[top].mean() - y.mean()))
        ic.append(float(pd.Series(p).corr(pd.Series(y), method="spearman")))
    def stat(a):
        a = np.asarray([x for x in a if np.isfinite(x)], dtype=float)
        if len(a) == 0:
            return {"mean": None, "t": None, "n_days": 0}
        t = float(a.mean() / (a.std(ddof=1) / np.sqrt(len(a)))) if len(a) > 1 and a.std(ddof=1) > 0 else None
        return {"mean": round(float(a.mean()), 6), "t": None if t is None else round(t, 2),
                "n_days": int(len(a))}
    return {"ndcg@5": stat(nd), "top5_mean": stat(pr), "top5_excess": stat(ex),
            "rank_ic": stat(ic)}


# ---------------- 模型 ----------------
def _mlp_fit_predict(Xtr: np.ndarray, ytr: np.ndarray, Xe: np.ndarray,
                     seed: int) -> np.ndarray:
    """3 层 MLP（in→64→32→1），预算写死。

    全部随机性由 `seed` 决定：初始化与 batch 顺序同源，且与训练抽样共用同一个
    seed —— 这样 with/without 两臂的初始化与数据子集完全配对，差分才干净。
    不使用早停、不按 Val 挑 epoch：一旦允许按结果选 epoch，MLP 就比其他两臂多出
    一层调参自由度，"结构更优"会被"调得更细"污染。
    """
    try:
        import torch
        from torch import nn
    except ImportError as e:  # noqa: F841
        raise RuntimeError(
            "mlp3 臂需要 torch。请用带 torch 的解释器运行，例如 "
            "/g/ai_proj/quantified_decision/.venv/Scripts/python.exe") from e

    torch.manual_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = nn.Sequential(
        nn.Linear(Xtr.shape[1], MLP_HIDDEN[0]), nn.ReLU(),
        nn.Linear(MLP_HIDDEN[0], MLP_HIDDEN[1]), nn.ReLU(),
        nn.Linear(MLP_HIDDEN[1], 1),
    ).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=MLP_LR)
    lossf = nn.MSELoss()

    Xt = torch.from_numpy(np.ascontiguousarray(Xtr))
    yt = torch.from_numpy(np.ascontiguousarray(ytr)).view(-1, 1)
    gen = torch.Generator().manual_seed(seed)
    n = len(Xt)
    for _ in range(MLP_EPOCHS):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, MLP_BATCH):
            idx = perm[i:i + MLP_BATCH]
            opt.zero_grad()
            loss = lossf(model(Xt[idx].to(dev)), yt[idx].to(dev))
            loss.backward()
            opt.step()

    model.eval()
    out = np.empty(len(Xe), dtype="float32")
    with torch.no_grad():
        for i in range(0, len(Xe), MLP_PRED_CHUNK):
            xb = torch.from_numpy(
                np.ascontiguousarray(Xe[i:i + MLP_PRED_CHUNK])).to(dev)
            out[i:i + MLP_PRED_CHUNK] = model(xb).cpu().numpy().ravel()
    return out


def fit_predict(train: pd.DataFrame, eval_df: pd.DataFrame, cols: list[str], arm: str,
                seed: int = 0):
    """cols 为空时返回**随机排序**分数（空背景基线）。

    为什么不是全零：全零会让 `np.argsort(-pred)[:5]` 退化为按行序取前 5 只，而评估
    面板按 `code` 排序，等于每天固定选低代码（大盘）股票。实测该基准 NDCG@5 比随机
    排序低约 0.015，会把所有 k=0 细胞的 Δ 系统性抬高。空背景必须是**中性**基准，
    否则 Δ(0) 里混进了"数据行序"这个与特征无关的因素。
    """
    if not cols:
        rng = np.random.default_rng(seed)
        return rng.random(len(eval_df), dtype="float32")
    from sklearn.linear_model import Ridge
    Xtr = train[cols].to_numpy(dtype="float32")
    ytr = train["event_return_resid"].to_numpy(dtype="float32")
    # 缺失填补：训练集列均值（全 NaN 列填 0）；填补与标准化共用同一 mu，训练/推理口径一致
    mu = np.nanmean(Xtr, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0).astype("float32")
    Xtr = np.where(np.isfinite(Xtr), Xtr, mu)
    sd = Xtr.std(0)
    sd[sd == 0] = 1.0
    Xtr = (Xtr - mu) / sd
    if arm == "ridge":
        m = Ridge(alpha=ALPHA_RIDGE)
    elif arm == "lightgbm":
        import lightgbm as lgb
        m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31,
                              subsample=0.8, colsample_bytree=0.8, verbose=-1)
    elif arm == "mlp3":
        Xe = eval_df[cols].to_numpy(dtype="float32")
        Xe = np.where(np.isfinite(Xe), Xe, mu)
        Xe = (Xe - mu) / sd
        return _mlp_fit_predict(Xtr, ytr, Xe, seed)
    else:
        raise ValueError(f"未实现的臂：{arm}（可选 {ab.MODEL_ARMS}）")
    m.fit(Xtr, ytr)
    Xe = eval_df[cols].to_numpy(dtype="float32")
    Xe = np.where(np.isfinite(Xe), Xe, mu)
    Xe = (Xe - mu) / sd
    return m.predict(Xe)


# ---------------- 主流程 ----------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true", help="正式执行（否则只做 dry-run）")
    ap.add_argument("--dry-run", action="store_true", help="只校验协议与数据")
    ap.add_argument("--arms", default="ridge")
    ap.add_argument("--groups", nargs="*", default=ab.GROUPS)
    ap.add_argument("--ks", nargs="*", type=int, default=None,
                    help="只跑指定 k；默认按 config 的消融范围（LOFO_ONLY 时仅为 k=4）")
    ap.add_argument("--seeds", nargs="*", type=int, default=[ab.SEEDS[0]],
                    help="默认单 seed 骨架；正式执行请传全部 5 个种子")
    ap.add_argument("--full-seeds", action="store_true", help="使用协议全部种子")
    args = ap.parse_args()
    if args.full_seeds:
        args.seeds = list(ab.SEEDS)

    gc = group_columns()
    LOG.info("维度组列数：%s", {g: len(v) for g, v in gc.items()})
    missing = [g for g in ab.GROUPS if len(gc[g]) == 0]
    if missing:
        LOG.error("以下组没有 POOL 列：%s", missing)
        return 1

    bg = ab.background_sets()
    LOG.info("删除路径 %s；背景组集合 %s", ab.DELETION_PATH, bg)
    LOG.info("主判据 %s；种子 %s；Holm N=%d；OOS 策略 %s",
             ab.PRIMARY_METRIC, ab.SEEDS, ab.N_COMPARISONS, ab.OOS_POLICY)

    years_train = list(range(2009, 2023))
    years_val = [2023, 2024]
    if args.dry_run and not args.run:
        d = load_panel(years_val[:1], sum(gc.values(), []), sample=True, seed=ab.SEEDS[0])
        LOG.info("[DRY-RUN] val 抽样 %d 行 × %d 列；标签覆盖 %.4f",
                 len(d), len(sum(gc.values(), [])),
                 float(d["event_return_resid"].notna().mean()) if len(d) else 0)
        LOG.info("[DRY-RUN] 协议校验通过，未训练。正式执行请加 --run")
        return 0

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    # 细胞枚举与预注册一一对应；未显式指定 --ks 时按 config 的消融范围
    all_cells = ab.ablation_cells()
    ks_wanted = set(args.ks) if args.ks else {k for _, k, _ in all_cells}
    cells = [(g, k, bk) for g, k, bk in all_cells
             if g in args.groups and k in ks_wanted]
    LOG.info("消融范围 LOFO_ONLY=%s；细胞 %d / 全部 %d（组=%s k=%s）",
             ab.LOFO_ONLY, len(cells), len(all_cells), args.groups, sorted(ks_wanted))
    if not cells:
        LOG.error("筛选后无细胞可跑：请检查 --groups / --ks")
        return 1
    results = []
    cache: dict[tuple[str, tuple[str, ...], int], dict] = {}

    def perf(arm: str, cols: list[str], seed: int) -> dict | None:
        key = (arm, tuple(sorted(cols)), seed)
        if key in cache:
            return cache[key]
        tr = load_panel(years_train, cols, sample=True, seed=seed,
                        split_end=ab.SPLIT["train_end"])
        va = load_panel(years_val, cols, sample=False, seed=seed,
                        split_end=ab.SPLIT["val_end"], eval_pool=True)
        if len(tr) == 0 or len(va) == 0:
            return None
        t0 = time.time()
        pred = fit_predict(tr, va, cols, arm, seed=seed)
        cache[key] = evaluate(pd.Series(pred), va["event_return_resid"], va["date"])
        LOG.info("  fit %s | 列=%d 行=%d seed=%d | %.0fs | %s=%s",
                 arm, len(cols), len(tr), seed, time.time() - t0,
                 ab.PRIMARY_METRIC, cache[key][ab.PRIMARY_METRIC]["mean"])
        return cache[key]

    for arm in arms:
        for gj, k, bk in cells:
            cols_with = sum((gc[g] for g in bk + [gj]), [])
            cols_without = sum((gc[g] for g in bk), [])
            deltas, per_with, per_without = [], [], []
            for seed in args.seeds:
                mw = perf(arm, cols_with, seed)
                mo = perf(arm, cols_without, seed)
                if mw is None or mo is None:
                    continue
                pw, po = mw[ab.PRIMARY_METRIC]["mean"], mo[ab.PRIMARY_METRIC]["mean"]
                if pw is None or po is None:
                    continue
                per_with.append(pw)
                per_without.append(po)
                deltas.append(pw - po)
            if not deltas:
                LOG.warning("跳过 %s k=%d：无有效种子结果", gj, k)
                continue
            delta_med = round(float(np.median(deltas)), 6)
            results.append({
                "arm": arm, "group": gj, "k": k,
                "background": list(bk), "is_lofo": bool(k == len(ab.GROUPS) - 1),
                "n_cols_with": len(cols_with), "n_cols_without": len(cols_without),
                "n_seeds": len(deltas),
                "perf_with_median": round(float(np.median(per_with)), 6),
                "perf_without_median": round(float(np.median(per_without)), 6),
                "per_seed_delta": [round(float(x), 6) for x in deltas],
                "delta_median": delta_med,
            })
            LOG.info("Δ | %s | %s | k=%d | 列 %d vs %d | seeds=%d | with=%s without=%s Δ_med=%s",
                     arm, gj, k, len(cols_with), len(cols_without), len(deltas),
                     np.median(per_with), np.median(per_without), delta_med)

    covered = {(r["arm"], r["group"], r["k"]) for r in results}
    need = {(a, g, k) for a in arms for g, k, _ in all_cells}
    full = (len(args.seeds) >= len(ab.SEEDS) and need <= covered)
    out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "mode": "full" if full else "smoke",
           "note": ("正式协议执行结果" if full else
                    "部分执行：种子/组/k 不完整，不得作为结论；"
                    "正式执行需 --full-seeds 且覆盖全部 19 个细胞"),
           "protocol": {"groups": ab.GROUPS, "deletion_path": ab.DELETION_PATH,
                        "lofo_at_full": ab.LOFO_AT_FULL,
                        "primary_metric": ab.PRIMARY_METRIC, "seeds": ab.SEEDS,
                        "seeds_used": args.seeds, "holm_n": ab.N_COMPARISONS,
                        "sample_frac": SAMPLE_FRAC, "eval_pool": "all_tradable",
                        "oos_policy": ab.OOS_POLICY},
           "n_cells_done": len(results), "n_cells_planned": len(all_cells),
           "results": results}
    fname = "ablation_delta_k.json" if full else "ablation_smoke.json"
    (cfg.META_DIR / fname).write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    LOG.info("完成：%d 条 Δ 记录 → %s（%s）", len(results), fname, out["mode"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
