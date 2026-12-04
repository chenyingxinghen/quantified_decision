"""50：walk-forward 逐年重训（设计文档 §3.4，首次实现）。

现状：所有既有结论都来自「2009–2022 训一次 → 2023–2024 评估」的单次静态模型。
本脚本实现真实的滚动流程，并给出一致的评估：

对每个评估年 V（2023、2024）：
  - 训练窗口：2009-01-01 ~ (V-1)-12-31 的完成事件；
  - **严格 purge**：除信号日截断外，还要求标签的 `exit_date ≤ (V-1)-12-31`
    （即训练样本在模型上线前已完整兑现，不依赖跨年才能确认的出场）；
  - 评估：V 年全年（年内的标签完全可得，不做信号日截断——若做，只是丢掉该年最后 60 日，
    属于评估期的正常设计，不是前视）；
  - 用 2023 评估时训练到 2022；用 2024 评估时训练到 2023。

同时报出「静态模型」（2023–2024 合并 Val，现行口径）作对照，回答：
walk-forward 与静态模型的差距有多大、各年水平是否稳定。

模型口径（按 01 §3.2 与日志 30 的定案）：
- rank head：MLP（全池加权 w_neg=1.0 + Huber+0.7·LambdaNDCG2@5，32 epoch）
  与 Ridge（全池加权）两臂，用于检验定案在滚动训练下是否仍成立；
- 门控：S1_lr_iso（isotonic 校准 LR，用训练窗口内最后两年做校准）；
- 评估：NDCG@5（标签侧）+ 纯 rank Top5 事件命中（无门槛）+ 成交层逐笔期望（B|H=5，
  门槛 p_valid ≥ 0.4）。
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

ROOT = Path("G:/ai_proj/quantified_research")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import ablation as ab  # noqa: E402
from config import labels as lb  # noqa: E402
from config import pipeline as cfg  # noqa: E402
from scripts import common  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

LOG = common.get_logger("walk_forward", "walk_forward.log")
W_NEG = 1.0
GATE = 0.4
K = 5
COST = cfg.BUY_COST + cfg.SELL_COST
MAX_ROWS = 200_000
ARMS = ["ridge", "mlp"]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_exit_dates(years: list[int]) -> pd.DataFrame:
    parts = []
    for y in years:
        p = cfg.LABELS_V2_DIR / f"labels_{y}.parquet"
        if p.exists():
            parts.append(pd.read_parquet(p, columns=["code", "date", "exit_date"]))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["code", "date", "exit_date"])


def _row_ok(d: pd.DataFrame, split_end: str) -> np.ndarray:
    """严格 purge：信号日 ≤ split_end 且标签（若有）在 split_end 前完整兑现。"""
    ok_sig = d["date"].astype(str).to_numpy() <= split_end
    ex = pd.to_datetime(d["exit_date"], errors="coerce")
    has_exit = ex.notna().to_numpy()
    ok_exit = (~has_exit) | (ex.to_numpy() <= np.datetime64(split_end))
    return ok_sig & np.asarray(ok_exit, dtype=bool)


def _fit_rank(m33, m44, tr: pd.DataFrame, va: pd.DataFrame, cols: list[str],
              arm: str, seed: int) -> np.ndarray:
    if arm == "ridge":
        from sklearn.linear_model import Ridge
        Xtr, Xe = m33._prep(tr[cols].to_numpy(dtype="float32"),
                            va[cols].to_numpy(dtype="float32"))
        y = tr["energy_label"].to_numpy(dtype="float32")
        y = np.where(np.isfinite(y), y, 0.0).astype("float32")
        is_ev = ((tr["event_observed"].to_numpy() == 1)
                 & (tr["is_stuck"].to_numpy() == 0))
        w = np.where(is_ev, 1.0, W_NEG).astype("float32")
        m = Ridge(alpha=1.0)
        m.fit(Xtr, y, sample_weight=w)
        return m.predict(Xe).astype("float32")
    if arm == "mlp":
        # 复用 49 号的池化训练（全池加权 + Huber+0.7NDCG）
        return _train_mlp_pooled_cached(m44, tr, va, cols, seed)
    raise ValueError(arm)


_MLP_CACHE: dict[tuple, np.ndarray] = {}


def _train_mlp_pooled_cached(m44, tr, va, cols, seed) -> np.ndarray:
    key = (seed, str(tr["date"].min()), str(tr["date"].max()), str(va["date"].min()),
           str(va["date"].max()), len(tr), len(va))
    if key not in _MLP_CACHE:
        _MLP_CACHE[key] = _train_mlp_hybrid(m44, tr, va, cols, seed)
    return _MLP_CACHE[key]


def _train_mlp_hybrid(m44, tr, va, cols, seed) -> np.ndarray:
    """内联 49 号的 L_hybrid_a0.7 训练（避免跨脚本耦合导致的变体漂移）。"""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    Xtr = tr[cols].to_numpy(dtype="float32")
    Xe = va[cols].to_numpy(dtype="float32")
    mu = np.nanmean(Xtr, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0).astype("float32")
    Xtr = np.where(np.isfinite(Xtr), Xtr, mu)
    sd = Xtr.std(0)
    sd[sd == 0] = 1.0
    Xtr = ((Xtr - mu) / sd).astype("float32")
    Xe = np.where(np.isfinite(Xe), Xe, mu)
    Xe = ((Xe - mu) / sd).astype("float32")

    y = tr["energy_label"].to_numpy(dtype="float32")
    y = np.where(np.isfinite(y), y, 0.0).astype("float32")
    is_ev = ((tr["event_observed"].to_numpy() == 1)
             & (tr["is_stuck"].to_numpy() == 0)).astype("float32")
    w = np.where(is_ev > 0, 1.0, W_NEG).astype("float32")

    dates_tr = tr["date"].astype(str).to_numpy()
    srt = np.argsort(dates_tr, kind="stable")
    Xtr, y, w = Xtr[srt], y[srt], w[srt]
    dates_tr = dates_tr[srt]
    uniq_dates, day_id = np.unique(dates_tr, return_inverse=True)
    day_id = day_id.astype(np.int64)
    rel_full = m44._relevance(dates_tr, y, 5)

    layers = []
    d0 = Xtr.shape[1]
    for h in m44.HIDDEN:
        layers += [nn.Linear(d0, h), nn.ReLU()]
        d0 = h
    layers += [nn.Linear(d0, 1)]
    model = nn.Sequential(*layers)
    opt = torch.optim.Adam(model.parameters(), lr=m44.LR)
    huber = nn.HuberLoss(delta=m44.HUBER_DELTA, reduction="none")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)
    Xt = torch.from_numpy(np.ascontiguousarray(Xtr)).to(dev)
    yt = torch.from_numpy(y).view(-1, 1).to(dev)
    wt = torch.from_numpy(w).view(-1, 1).to(dev)
    rt = torch.from_numpy(rel_full.astype("float32")).to(dev)
    dt = torch.from_numpy(day_id).to(dev)
    bounds = np.searchsorted(day_id, np.arange(len(uniq_dates) + 1))

    def _blocks(order):
        blocks, cur, n_rows = [], [], 0
        for d0_ in order:
            n0 = bounds[d0_ + 1] - bounds[d0_]
            if cur and n_rows + n0 > m44.BATCH:
                blocks.append(np.concatenate(cur))
                cur, n_rows = [], 0
            cur.append(np.arange(bounds[d0_], bounds[d0_ + 1]))
            n_rows += n0
        if cur:
            blocks.append(np.concatenate(cur))
        return blocks

    n_days = len(uniq_dates)
    for ep in range(m44.EPOCHS):
        perm = np.random.default_rng(seed * 1000 + ep).permutation(n_days)
        model.train()
        for idx in _blocks(perm):
            idx_t = torch.from_numpy(idx).to(dev)
            opt.zero_grad()
            pred = model(Xt[idx_t])
            hb = (huber(pred, yt[idx_t]) * wt[idx_t]).sum() / wt[idx_t].sum()
            loss = 0.3 * hb + 0.7 * m44._lambda_ndcg_loss(pred, rt[idx_t], dt[idx_t])
            loss.backward()
            opt.step()

    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(Xe), 200_000):
            xb = torch.from_numpy(np.ascontiguousarray(Xe[i:i + 200_000])).to(dev)
            out.append(model(xb).cpu().numpy())
    return np.concatenate(out).ravel()


def _fit_gate_iso(tr: pd.DataFrame, va: pd.DataFrame, cols: list[str],
                  seed: int) -> tuple[np.ndarray, np.ndarray]:
    """S1_lr_iso：训练窗口内前段拟合 LR，最后两年 isotonic 校准。"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.isotonic import IsotonicRegression

    X = tr[cols].to_numpy(dtype="float32")
    mu = np.nanmean(X, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0).astype("float32")
    X = np.where(np.isfinite(X), X, mu)
    sd = X.std(0)
    sd[sd == 0] = 1.0
    Xs = ((X - mu) / sd).astype("float32")
    Xe = va[cols].to_numpy(dtype="float32")
    Xe = np.where(np.isfinite(Xe), Xe, mu)
    Xe = ((Xe - mu) / sd).astype("float32")

    y_stage = tr["stage_label"].to_numpy(dtype=int)
    is_ev = ((tr["can_enter"].to_numpy() == 1)
             & (tr["event_observed"].to_numpy() == 1)
             & (tr["is_stuck"].to_numpy() == 0)).astype(int)
    dts = pd.to_datetime(tr["date"])
    cut = dts.max() - pd.DateOffset(years=2)
    pre = (dts < cut).to_numpy()
    calib = ~pre

    valid_codes = sorted({lb.STAGES.index(s) for s in lb.VALID_ENTRY_STAGES})
    rng = np.random.default_rng(seed)

    def _sub(mask):
        idx = np.flatnonzero(mask)
        if len(idx) > MAX_ROWS:
            idx = rng.choice(idx, size=MAX_ROWS, replace=False)
        return idx

    def _pv(model, Xm):
        proba = model.predict_proba(Xm)
        keep = np.isin(model.classes_.astype(int), valid_codes)
        return np.clip(proba[:, keep].sum(axis=1), 1e-3, 1.0).astype("float32")

    lr = LogisticRegression(max_iter=500, C=1.0, random_state=seed)
    idx_pre = _sub(pre)
    lr.fit(Xs[idx_pre], y_stage[idx_pre])
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    if calib.sum() >= 100:
        iso.fit(_pv(lr, Xs[calib]), is_ev[calib])
        pv = np.clip(iso.predict(_pv(lr, Xe)), 1e-3, 1.0).astype("float32")
    else:
        pv = _pv(lr, Xe)
    is_ev_va = ((va["can_enter"].to_numpy() == 1)
                & (va["event_observed"].to_numpy() == 1)
                & (va["is_stuck"].to_numpy() == 0)).astype(int)
    return pv, is_ev_va


def _exec_eval(g37, board, va: pd.DataFrame, score: np.ndarray, pv: np.ndarray,
               cal, codes, is_ev_by_dc, h=5) -> dict:
    di = {d: i for i, d in enumerate(cal)}
    ci_map = {c: i for i, c in enumerate(codes)}
    sc = np.full((len(cal), len(codes)), np.nan)
    pvm = np.zeros((len(cal), len(codes)))
    rows = va["date"].map(di).to_numpy()
    cols_ = va["code"].map(ci_map).to_numpy()
    ok = np.array([r in di and c in ci_map for r, c in zip(va["date"], va["code"])])
    sc[rows[ok], cols_[ok]] = score[ok]
    pvm[rows[ok], cols_[ok]] = pv[ok]
    g37.P_ENTRY_MIN = GATE
    board.set_topk(sc, pvm, board.tradable & np.isfinite(sc), K)
    topk = board.in_topk
    n_d = len(board.cal)

    def _ret(ci, i):
        entry = i + 1
        if entry >= n_d or not np.isfinite(board.nav[entry, ci]):
            return None
        if not bool(board.buyable[entry, ci]):
            return None
        c = [t for t in (board.exit_risk(ci, entry),
                         board.exit_rank(ci, entry, h)) if t is not None]
        sd = board.sell_day(ci, min(c) if c else None)
        if sd is None or not np.isfinite(board.nav[sd, ci]):
            return None
        return float(board.nav[sd, ci] / board.nav[entry, ci] - 1.0)

    rets, evs = [], []
    for i in range(n_d):
        dt = str(board.cal[i])
        for ci in np.flatnonzero(topk[i]):
            r = _ret(ci, i)
            if r is None:
                continue
            rets.append(r)
            evs.append(is_ev_by_dc.get((dt, str(board.codes[ci])), 0))
    if not rets:
        return {"n": 0}
    ret = np.asarray(rets)
    ev = np.asarray(evs)
    ev_r, ne_r = ret[ev == 1], ret[ev == 0]
    ev_m = float(ev_r.mean()) if len(ev_r) else 0.0
    ne_m = float(ne_r.mean()) if len(ne_r) else 0.0
    return {
        "n": int(len(ret)),
        "hit_rate": float(ev.mean()),
        "event_ret": ev_m,
        "non_event_ret": ne_m,
        "breakeven": float(-ne_m / (ev_m - ne_m)) if (ev_m - ne_m) > 1e-9 else None,
        "expected_net": float((ret - COST).mean()),
    }


def _tag_stats(va: pd.DataFrame, score: np.ndarray) -> dict:
    d = va.copy()
    d["_s"] = score
    hits = []
    for _, g in d.groupby("date", sort=False):
        top = g.nlargest(K, "_s")
        hits.append(((top["can_enter"] == 1) & (top["event_observed"] == 1)
                     & (top["is_stuck"] == 0)).mean())
    return {"hit_nogate": float(np.mean(hits))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="*", type=int, default=[7, 17, 27, 37, 47])
    ap.add_argument("--arms", nargs="*", default=ARMS)
    args = ap.parse_args()

    m33 = _load("a33", "scripts/pipeline/33_stage1_v2.py")
    m44 = _load("a44", "scripts/pipeline/44_model_design_loss.py")
    g37 = _load("g37", "scripts/pipeline/37_stage1_v2_exit_gap.py")
    gc = m33.group_columns()
    cols = sum((gc[g] for g in ab.GROUPS), [])

    exec_df = pd.concat([pd.read_parquet(g37.EXEC_DIR / f"exec_{y}.parquet")
                         for y in (2022, 2023, 2024, 2025)], ignore_index=True)
    cal_all = np.array(sorted(exec_df["date"].unique()))
    codes = np.array(sorted(exec_df["code"].unique()))

    mkt = pd.read_parquet(cfg.CLEAN_DIR / "market_daily.parquet", columns=["date", "mkt_ret_ew"])
    mkt_map = dict(zip(mkt["date"], mkt["mkt_ret_ew"]))

    years_train = list(range(2009, 2025))
    out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "config": {"w_neg": W_NEG, "gate": GATE, "arms": args.arms,
                      "seeds": args.seeds, "purge": "signal+exit_date <= train_end",
                      "eval_years": [2023, 2024]},
           "runs": []}
    t0 = time.time()

    for arm in args.arms:
        for seed in args.seeds:
            for eval_year in (2023, 2024):
                train_end = f"{eval_year - 1}-12-31"
                LOG.info("arm=%s seed=%d eval=%d 训练面板…", arm, seed, eval_year)
                tr = m33.load_panel(years_train, cols, sample=False, seed=seed,
                                    split_end=None, pool="all")
                tr = tr.merge(_load_exit_dates(years_train), on=["code", "date"], how="left")
                keep = _row_ok(tr, train_end)
                tr = tr[keep]
                tr = tr[tr["date"].astype(str) >= "2009-01-01"]
                # 12% 日抽样（与既有口径一致）
                parts = []
                for _, g in tr.groupby("date", sort=False):
                    n = max(1, int(round(len(g) * m33.SAMPLE_FRAC)))
                    parts.append(g.sample(min(n, len(g)), random_state=seed))
                tr = pd.concat(parts, ignore_index=True)
                LOG.info("arm=%s seed=%d eval=%d 训练 %d 行（到 %s）", arm, seed,
                         eval_year, len(tr), train_end)

                va = m33.load_panel([eval_year], cols, sample=False, seed=seed,
                                    split_end=None, pool="all")
                score = _fit_rank(m33, m44, tr, va, cols, arm, seed)
                pv, is_ev_va = _fit_gate_iso(tr, va, cols, seed)

                cal_eval = cal_all[(cal_all >= f"{eval_year}-01-01")
                                   & (cal_all <= f"{eval_year}-12-31")]
                exec_board = g37.Board(exec_df, cal_eval, codes)
                is_ev_by_dc = {(str(d), str(c)): int(e)
                               for d, c, e in zip(va["date"], va["code"], is_ev_va)}
                ex = _exec_eval(g37, exec_board, va, score, pv, cal_eval, codes,
                                is_ev_by_dc)
                nd = m33.evaluate(pd.Series(score.astype("float32")),
                                  va[ab.EVAL_TARGET], va["date"])
                ric = nd.get("rank_ic")
                st = _tag_stats(va, score)
                run = {"arm": arm, "seed": seed, "eval_year": eval_year,
                       "train_end": train_end, "n_train": int(len(tr)),
                       "n_eval": int(len(va)),
                       "ndcg@5": nd["ndcg@5"]["mean"],
                       "rank_ic": float(ric.get("mean", 0)) if isinstance(ric, dict) else float(ric or 0),
                       "hit_nogate": st["hit_nogate"],
                       "gate_auc": float(roc_auc_score(is_ev_va, pv)),
                       "exec": ex}
                out["runs"].append(run)
                LOG.info("arm=%s seed=%d eval=%d NDCG=%.4f IC=%.4f hit=%.3f "
                         "exec n=%d hit=%.3f exp=%+.4f", arm, seed, eval_year,
                         run["ndcg@5"], run["rank_ic"], st["hit_nogate"],
                         ex.get("n", 0), ex.get("hit_rate", 0), ex.get("expected_net", 0))

    out["seconds"] = round(time.time() - t0, 1)
    p = cfg.META_DIR / f"walk_forward_{'_'.join(args.arms)}.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    LOG.info("产物：%s（%.1fs）", p, out["seconds"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
