"""跨尺度条件评估（工作日志 59 §4 第 1 步；预注册见下）。

**预注册（执行前写死，不扫参）**
- H1：S-U 事件在 L 段下降时的短弧率更高、持续性更低（交易语义相反）。
- H2：模型对 S-U 的条件定位能力在 L_up / L_down 有差异；若 L_down 显著更差，
  则「剔除 L_down 候选、按原预算重新分配」应提高票内/跨票日选精度。
- H3：`dir_L` 是当前可得的因果代理；「最近已确认 L 事件」是设计 03 §3.3 的严格口径
  （按 zigzag 阈值复算首次确认日，只使用 t 之前的历史）。两者结论必须一致才算稳健。
- 主比较只有 L_up vs L_down；M 方向只作描述分层。显著性用**按票/按日分块自助**，
  500 次重抽，报差值与 95% 区间；不调参、不逐列挑选。
- 若 H2 的门禁在两种子和两个口径上都不提升或无显著性，则**否决**该优化，不改现役模型。

口径约束：V2 标签中心是枢轴日，评估只用 val 2023-01-03~2024-12-31；
不读 OOS 2025–2026；不覆盖 `stage_position_eval.json`；不改标签、模型或配置。

用法：
    python scripts/diagnostics/76_cross_scale_condition.py
    python scripts/diagnostics/76_cross_scale_condition.py --bootstrap 200 --out <path>
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import labels as lb  # noqa: E402
from config import pipeline as cfg  # noqa: E402

KP = cfg.LABELS_DIR / "keypoint"
ART = cfg.ROOT / "artifacts" / "models" / "stage_keypoint"
CLEAN = cfg.CLEAN_DIR
DEFAULT_OUT = cfg.ROOT / "data" / "experiments" / "cross_scale_condition" / "conditional_eval.json"
TOLS = (1, 3, 5)
RANDOM_REPS = 5             # 与 49 同流程的随机基线重复次数
DAILY_ALPHA = 0.10          # 预注册：与 49 的实盘口径一致，固定不扫
BOOT_REPS = 500
SEED_DIRS = (
    "stage_keypoint_7_20261207_003917",
    "stage_keypoint_27_20261207_010406",
)
PANEL_COLS = ["code", "date", "cS", "cM", "cL", "dir_S", "dir_M", "dir_L"]
GROUP_PROXY = "L_proxy"     # sign(dir_L)：严格因果、模型已见
GROUP_CONF = "L_conf"       # 最近已确认 L 事件方向：设计 03 §3.3


# ---------------------------------------------------------------- 数据

def load_val() -> pd.DataFrame:
    fs = sorted(glob.glob(str(KP / "keypoint_val_batch*.parquet")))
    if not fs:
        raise SystemExit("缺少 val 关键点面板")
    panel = pd.concat([pd.read_parquet(f, columns=PANEL_COLS) for f in fs],
                      ignore_index=True)
    navs = []
    for y in (2023, 2024):
        p = CLEAN / f"daily_{y}.parquet"
        if not p.exists():
            raise SystemExit(f"缺少 clean 行情 {p}")
        navs.append(pd.read_parquet(p, columns=["code", "date", "nav"]))
    nav = pd.concat(navs, ignore_index=True).drop_duplicates(["code", "date"])
    panel = panel.merge(nav, on=["code", "date"], how="left", validate="one_to_one")
    return panel.sort_values(["code", "date"]).reset_index(drop=True)


def load_clean() -> pd.DataFrame:
    """读 2009–2024 clean 的 OHLC+nav，仅用于复算枢轴确认日。"""
    parts = []
    for y in range(2009, 2025):
        p = CLEAN / f"daily_{y}.parquet"
        if p.exists():
            parts.append(pd.read_parquet(
                p, columns=["code", "date", "nav", "close", "high", "low", "preclose"]))
    if not parts:
        raise SystemExit("缺少 clean OHLC")
    return pd.concat(parts, ignore_index=True).sort_values(["code", "date"]).reset_index(drop=True)


def load_events(scale: str, val: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """读 Train+Val 的枢轴事件（c{scale} != 0），按票返回 (日期, 类别)。

    Train 事件只用于给 Val 早期提供「上一 L 事件」的历史；不读任何 Val 之后的行情。
    """
    col = f"c{scale}"
    parts = []
    for f in sorted(glob.glob(str(KP / f"keypoint_train_batch*.parquet"))):
        parts.append(pd.read_parquet(f, columns=["code", "date", col]))
    parts.append(val[["code", "date", col]])
    ev = pd.concat(parts, ignore_index=True)
    ev = ev[ev[col].to_numpy(dtype=np.int8) != 0]
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for code, g in ev.groupby("code", sort=False):
        out[str(code)] = (g["date"].to_numpy(), g[col].to_numpy(dtype=np.int8))
    return out


def compute_confirmations(events: dict[str, tuple[np.ndarray, np.ndarray]],
                          scale: str, clean: pd.DataFrame
                          ) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """按 zigzag 阈值复算每个枢轴的首次确认日（只用它自己的历史）。

    U 枢轴：首次 `nav[t] >= nav[p]·(1+θ[p])`；D 枢轴：首次 `nav[t] <= nav[p]·(1−θ[p])`。
    θ[p] = clip(k_k·ATR20[p]/close[p], 1%, 20%)，与 `core.labels.keypoints` 同口径。
    θ 用枢轴日的值近似（逐日 θ 的严格实现会慢很多，且不影响因果性）；
    找不到确认日时用下一枢轴日作保守替代，末事件视为未确认。
    """
    k = json.loads((cfg.META_DIR / "keypoint_scale_calib.json").read_text(
        encoding="utf-8"))["k"][scale]
    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for code, g in clean.groupby("code", sort=False):
        if code not in events:
            continue
        ev_dates, ev_cls = events[code]
        dates = g["date"].to_numpy()
        nav = g["nav"].to_numpy(dtype=np.float64)
        close = g["close"].to_numpy(dtype=np.float64)
        h, lo, pre = (g[c].to_numpy(dtype=np.float64) for c in ("high", "low", "preclose"))
        tr = np.maximum.reduce([h - lo, np.abs(h - pre), np.abs(lo - pre)])
        atr = pd.Series(tr).rolling(20, min_periods=16).mean().to_numpy()
        pos = np.searchsorted(dates, ev_dates)
        thr = np.clip(k * atr[pos] / close[pos], lb.KEYPOINT_THR_MIN, lb.KEYPOINT_THR_MAX)
        conf = np.empty(len(ev_dates), dtype=object)
        for j, p in enumerate(pos):
            if j == len(pos) - 1 or not np.isfinite(nav[p]) or not np.isfinite(thr[j]):
                conf[j] = "9999-99-99"       # 最后一个枢轴未确认
                continue
            up = ev_cls[j] == 1
            end = min(len(nav), p + 121)
            win = nav[p + 1:end]
            hit = (win >= nav[p] * (1.0 + thr[j])) if up else (win <= nav[p] * (1.0 - thr[j]))
            ix = np.flatnonzero(hit)
            conf[j] = dates[p + 1 + int(ix[0])] if len(ix) else ev_dates[j + 1]
        out[code] = (ev_dates, ev_cls, conf)
    return out


def attach_confirmed(val: pd.DataFrame,
                     confirmed: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
                     prefix: str) -> pd.DataFrame:
    """最近**已确认**事件方向：`确认日 < t`，只用过去信息。

    类别 1=U（上升段起点）→ +1；2=D（下降段起点）→ -1；语义是「最近完成的一段方向」。
    """
    d = np.zeros(len(val), dtype=np.int8)
    age = np.full(len(val), np.nan, dtype=np.float64)
    codes = val["code"].to_numpy()
    dates = val["date"].to_numpy()
    for code, idx in pd.Series(np.arange(len(val))).groupby(codes, sort=False).indices.items():
        if code not in confirmed:
            continue
        ev_dates, ev_cls, conf_dates = confirmed[code]
        j = np.searchsorted(conf_dates, dates[idx], side="left") - 1
        ok = j >= 0
        if not ok.any():
            continue
        d[idx[ok]] = np.where(ev_cls[j[ok]] == 1, 1, -1)
        age[idx[ok]] = (pd.to_datetime(dates[idx[ok]])
                        - pd.to_datetime(ev_dates[j[ok]])).days
    val[f"{prefix}_dir"] = d
    val[f"{prefix}_age"] = age
    return val


def load_pred(seed_dir: Path) -> pd.DataFrame:
    idx = pd.read_parquet(seed_dir / "val_index.parquet")
    logp = np.load(seed_dir / "val_logp.npy").astype(np.float32)
    if len(idx) != len(logp):
        raise SystemExit(f"预测长度不一致：{seed_dir.name}")
    nc = len(lb.KEYPOINT_CLASSES)
    si = lb.KEYPOINT_SCALES.index("S")
    idx["pS_U"] = np.exp(logp[:, si * nc + 1]).astype(np.float32)
    return idx


# ---------------------------------------------------------------- 工具

def nms_pick(score: np.ndarray, k: int, tol: int = 5) -> np.ndarray:
    if k <= 0 or len(score) == 0:
        return np.empty(0, dtype=np.int64)
    order = np.argsort(-score, kind="stable")
    dead = np.zeros(len(score), dtype=bool)
    picked: list[int] = []
    for i in order:
        i = int(i)
        if dead[i]:
            continue
        picked.append(i)
        dead[max(0, i - tol):min(len(score), i + tol + 1)] = True
        if len(picked) >= k:
            break
    return np.asarray(sorted(picked), dtype=np.int64)


def nearest_dists(true_idx: np.ndarray, pred_idx: np.ndarray) -> np.ndarray:
    if len(true_idx) == 0 or len(pred_idx) == 0:
        return np.empty(0, dtype=np.int64)
    n = len(pred_idx)
    j = np.searchsorted(pred_idx, true_idx)
    lo = pred_idx[np.clip(j - 1, 0, n - 1)]
    hi = pred_idx[np.clip(j, 0, n - 1)]
    dlo = np.where(j > 0, np.abs(true_idx - lo), np.inf)
    dhi = np.where(j < n, np.abs(true_idx - hi), np.inf)
    pick = np.where(dlo <= dhi, lo, hi)
    return (pick - true_idx).astype(np.int64)


def gkey(v: int) -> str:
    return "up" if v > 0 else ("down" if v < 0 else "unknown")


def boot(x: np.ndarray, n: np.ndarray, reps: int, seed: int) -> tuple[float, float, float]:
    """按单元（票/日）分块自助，返回点估计与 95% 区间。"""
    x, n = np.asarray(x, dtype=np.float64), np.asarray(n, dtype=np.float64)
    keep = n > 0
    x, n = x[keep], n[keep]
    if len(x) == 0:
        return 0.0, 0.0, 0.0
    point = float(x.sum() / n.sum())
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(x), size=(reps, len(x)))
    xs, ns = x[ix].sum(axis=1), n[ix].sum(axis=1)
    valid = ns > 0
    vals = np.divide(xs, ns, out=np.full(reps, np.nan), where=valid)
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return point, float(lo), float(hi)


def bootdiff(xa: np.ndarray, na: np.ndarray, xb: np.ndarray, nb: np.ndarray,
             reps: int, seed: int) -> tuple[float, float, float, float]:
    """配对分块自助：A−B，A/B 的单元一一对应（同票或同日）。"""
    xa, na, xb, nb = (np.asarray(v, dtype=np.float64) for v in (xa, na, xb, nb))
    keep = (na > 0) & (nb > 0)
    xa, na, xb, nb = xa[keep], na[keep], xb[keep], nb[keep]
    if len(xa) == 0:
        return 0.0, 0.0, 0.0, 0.0
    point = float(xa.sum() / na.sum() - xb.sum() / nb.sum())
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(xa), size=(reps, len(xa)))
    da = xa[ix].sum(axis=1) / na[ix].sum(axis=1)
    db = xb[ix].sum(axis=1) / nb[ix].sum(axis=1)
    vals = da - db
    lo, hi = np.percentile(vals, [2.5, 97.5])
    p = min(1.0, 2.0 * min(float((vals > 0).mean()), float((vals < 0).mean())))
    return point, float(lo), float(hi), p


def bootliftdiff(ha: np.ndarray, na: np.ndarray, hra: np.ndarray, nra: np.ndarray,
                 hb: np.ndarray, nb: np.ndarray, hrb: np.ndarray, nrb: np.ndarray,
                 reps: int, seed: int) -> tuple[float, float, float, float]:
    """配对分块自助：A 的 lift − B 的 lift（lift = 命中/随机命中）。"""
    arrays = (ha, na, hra, nra, hb, nb, hrb, nrb)
    ha, na, hra, nra, hb, nb, hrb, nrb = (np.asarray(v, dtype=float) for v in arrays)
    keep = (na > 0) & (nra > 0) & (nb > 0) & (nrb > 0)
    ha, na, hra, nra, hb, nb, hrb, nrb = (v[keep] for v in
                                          (ha, na, hra, nra, hb, nb, hrb, nrb))
    if len(ha) == 0:
        return 0.0, 0.0, 0.0, 1.0
    def lift(h, n, hr, nr):
        return float(h.sum() / n.sum() / max(hr.sum() / nr.sum(), 1e-12))
    point = lift(ha, na, hra, nra) - lift(hb, nb, hrb, nrb)
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(ha), size=(reps, len(ha)))
    la = (ha[ix].sum(1) / na[ix].sum(1)) / np.maximum(hra[ix].sum(1) / nra[ix].sum(1), 1e-12)
    lb_ = (hb[ix].sum(1) / nb[ix].sum(1)) / np.maximum(hrb[ix].sum(1) / nrb[ix].sum(1), 1e-12)
    vals = la - lb_
    lo, hi = np.percentile(vals, [2.5, 97.5])
    p = min(1.0, 2.0 * min(float((vals > 0).mean()), float((vals < 0).mean())))
    return point, float(lo), float(hi), p


# ---------------------------------------------------------------- 事件侧统计

def event_stats(val: pd.DataFrame) -> dict:
    """S-U 的短弧/持续性，按 L 方向分层；按票累计供分块自助。"""
    acc: dict[str, dict[str, list[float]]] = {}
    for grp in ("up", "down", "unknown"):
        acc[f"{GROUP_PROXY}:{grp}"] = {"n_sa": [], "hit_sa": [], "n_p": [], "hit_p": [],
                                         "n_ev": [], "fwd10": []}
        acc[f"{GROUP_CONF}:{grp}"] = {"n_sa": [], "hit_sa": [], "n_p": [], "hit_p": [],
                                        "n_ev": [], "fwd10": []}
    for code, g in val.groupby("code", sort=False):
        # 每票都占位，保证两组按票一一对应（否则自助无法配对）
        for a in acc.values():
            for q in ("n_ev", "n_sa", "hit_sa", "n_p", "hit_p", "fwd10"):
                a[q].append(0.0)
        g = g.sort_values("date")
        c = g["cS"].to_numpy(dtype=np.int8)
        nav = g["nav"].to_numpy(dtype=np.float64)
        u = np.flatnonzero(c == 1)
        if len(u) == 0:
            continue
        d = np.flatnonzero(c == 2)
        j = np.searchsorted(d, u, side="right")
        has = j < len(d)
        if len(d):
            jx = np.where(has, d[np.clip(j, 0, len(d) - 1)], -1)
        else:
            jx = np.full(len(u), -1, dtype=np.int64)
        gap = jx - u
        ok_sa = has & (gap <= 5) & (jx + 10 < len(nav)) & np.isfinite(nav[u]) & np.isfinite(nav[np.clip(jx + 10, 0, len(nav) - 1)])
        hit_sa = ok_sa & (nav[np.clip(jx + 10, 0, len(nav) - 1)] <= nav[u])
        ok_p = has & (gap <= 20) & (jx + 10 < len(nav)) & np.isfinite(nav[u]) & np.isfinite(nav[np.clip(jx + 10, 0, len(nav) - 1)])
        hit_p = ok_p & (nav[np.clip(jx + 10, 0, len(nav) - 1)] > nav[u])
        ok_f = (u + 10 < len(nav)) & np.isfinite(nav[u]) & np.isfinite(nav[np.clip(u + 10, 0, len(nav) - 1)])
        fwd = np.zeros(len(u))
        fwd[ok_f] = nav[np.clip(u[ok_f] + 10, 0, len(nav) - 1)] / nav[u[ok_f]] - 1.0
        for key, dirs in ((GROUP_PROXY, np.sign(g["dir_L"].to_numpy())),
                          (GROUP_CONF, g["L_conf_dir"].to_numpy())):
            gd = dirs[u]
            for grp in ("up", "down", "unknown"):
                m = gd == (1 if grp == "up" else (-1 if grp == "down" else 0))
                if not m.any():
                    continue
                a = acc[f"{key}:{grp}"]
                a["n_ev"][-1] = int(m.sum())
                a["n_sa"][-1] = int(ok_sa[m].sum())
                a["hit_sa"][-1] = int(hit_sa[m].sum())
                a["n_p"][-1] = int(ok_p[m].sum())
                a["hit_p"][-1] = int(hit_p[m].sum())
                a["fwd10"][-1] = float(np.mean(fwd[m & ok_f])) if (m & ok_f).any() else 0.0
    out = {}
    for k, a in acc.items():
        n_ev = np.asarray(a["n_ev"], dtype=float)
        fwd = np.asarray(a["fwd10"], dtype=float)
        out[k] = {
            "n_events": int(n_ev.sum()),
            "short_arc_rate": float(np.sum(a["hit_sa"]) / max(sum(a["n_sa"]), 1)),
            "n_short_arc_eval": int(sum(a["n_sa"])),
            "persistence_10": float(np.sum(a["hit_p"]) / max(sum(a["n_p"]), 1)),
            "n_persistence_eval": int(sum(a["n_p"])),
            "fwd10_mean": float(np.dot(fwd, n_ev) / max(n_ev.sum(), 1)),
            "_per_stock": {q: np.asarray(a[q], dtype=float) for q in
                           ("n_sa", "hit_sa", "n_p", "hit_p", "n_ev")},
        }
    return out


# ---------------------------------------------------------------- 预测侧统计

def conditional_metrics(val: pd.DataFrame, pred: pd.DataFrame,
                        bootstrap: int) -> dict:
    """票内事件覆盖（按真值事件日条件）+ 提名精度（按提名日条件）。"""
    df = val.merge(pred[["code", "date", "pS_U"]], on=["code", "date"],
                   how="left", validate="one_to_one")
    if df["pS_U"].isna().any():
        raise SystemExit("预测与面板未完全对齐")
    ev_acc: dict[str, dict[str, list[float]]] = {}
    pr_acc: dict[str, dict[str, list[float]]] = {}
    ev_rand: dict[str, dict[str, list[float]]] = {}
    pr_rand: dict[str, dict[str, list[float]]] = {}
    for key in (GROUP_PROXY, GROUP_CONF):
        for grp in ("up", "down", "unknown"):
            tag = f"{key}:{grp}"
            ev_acc[tag] = {f"n{t}": [] for t in TOLS} | {f"h{t}": [] for t in TOLS}
            pr_acc[tag] = {f"n{t}": [] for t in TOLS} | {f"h{t}": [] for t in TOLS}
            ev_rand[tag] = {f"n{t}": [] for t in TOLS} | {f"h{t}": [] for t in TOLS}
            pr_rand[tag] = {f"n{t}": [] for t in TOLS} | {f"h{t}": [] for t in TOLS}
    for code, g in df.groupby("code", sort=False):
        for a in list(ev_acc.values()) + list(pr_acc.values()) + \
                  list(ev_rand.values()) + list(pr_rand.values()):
            for t in TOLS:
                a[f"n{t}"].append(0.0)
                a[f"h{t}"].append(0.0)
        g = g.sort_values("date")
        c = g["cS"].to_numpy(dtype=np.int8)
        u = np.flatnonzero(c == 1)
        if len(u) == 0:
            continue
        score = g["pS_U"].to_numpy(dtype=np.float64)
        pick = nms_pick(score, len(u))
        if len(pick) == 0:
            continue
        du = np.abs(nearest_dists(u, pick))
        dp = np.abs(nearest_dists(pick, u))
        rng = np.random.default_rng(abs(hash(code)) % (2 ** 31))
        rand_du = np.zeros((RANDOM_REPS, len(u)))
        rand_dp = np.zeros((RANDOM_REPS, len(pick)))
        for r in range(RANDOM_REPS):
            rp = nms_pick(score[rng.permutation(len(score))], len(u))
            rand_du[r] = np.abs(nearest_dists(u, rp))
            rand_dp[r] = np.abs(nearest_dists(rp, u))
        for key, col in ((GROUP_PROXY, "dir_L"), (GROUP_CONF, "L_conf_dir")):
            de = g[col].to_numpy()
            for grp, want in (("up", 1), ("down", -1), ("unknown", 0)):
                me = de[u] == want
                mp = de[pick] == want
                if not me.any() and not mp.any():
                    continue
                ea, pa = ev_acc[f"{key}:{grp}"], pr_acc[f"{key}:{grp}"]
                er, pr = ev_rand[f"{key}:{grp}"], pr_rand[f"{key}:{grp}"]
                for t in TOLS:
                    ea[f"n{t}"][-1] = int(me.sum())
                    ea[f"h{t}"][-1] = int((du[me] <= t).sum()) if me.any() else 0
                    pa[f"n{t}"][-1] = int(mp.sum())
                    pa[f"h{t}"][-1] = int((dp[mp] <= t).sum()) if mp.any() else 0
                    er[f"n{t}"][-1] = int(me.sum())
                    er[f"h{t}"][-1] = float((rand_du[:, me] <= t).sum()) / RANDOM_REPS
                    pr[f"n{t}"][-1] = int(mp.sum())
                    pr[f"h{t}"][-1] = float((rand_dp[:, mp] <= t).sum()) / RANDOM_REPS
    out: dict = {}
    for key in (GROUP_PROXY, GROUP_CONF):
        out[key] = {}
        for grp in ("up", "down", "unknown"):
            tag = f"{key}:{grp}"
            cell = {}
            for side, acc, rnd in (("event_recall", ev_acc, ev_rand),
                                   ("nomination_precision", pr_acc, pr_rand)):
                a, ar = acc[tag], rnd[tag]
                cell[side] = {}
                for t in TOLS:
                    n = np.asarray(a[f"n{t}"], dtype=float)
                    h = np.asarray(a[f"h{t}"], dtype=float)
                    hr = np.asarray(ar[f"h{t}"], dtype=float)
                    v = boot(h, n, bootstrap, seed=1000 + t)
                    vr = boot(hr, n, bootstrap, seed=1100 + t)
                    lift = v[0] / max(vr[0], 1e-12)
                    cell[side][f"tol{t}"] = {"value": round(v[0], 4),
                                             "ci": [round(v[1], 4), round(v[2], 4)],
                                             "random": round(vr[0], 4),
                                             "lift": round(lift, 2),
                                             "n_units": int((n > 0).sum())}
            out[key][grp] = cell
        for side in ("event_recall", "nomination_precision"):
            cell, lcell = {}, {}
            for t in TOLS:
                if side == "event_recall":
                    a1, a2 = ev_acc[f"{key}:up"], ev_acc[f"{key}:down"]
                    r1, r2 = ev_rand[f"{key}:up"], ev_rand[f"{key}:down"]
                else:
                    a1, a2 = pr_acc[f"{key}:up"], pr_acc[f"{key}:down"]
                    r1, r2 = pr_rand[f"{key}:up"], pr_rand[f"{key}:down"]
                d = bootdiff(np.asarray(a1[f"h{t}"], float), np.asarray(a1[f"n{t}"], float),
                             np.asarray(a2[f"h{t}"], float), np.asarray(a2[f"n{t}"], float),
                             bootstrap, seed=2000 + t)
                cell[f"tol{t}"] = {"diff_up_minus_down": round(d[0], 4),
                                   "ci": [round(d[1], 4), round(d[2], 4)],
                                   "p_two_sided": round(d[3], 4)}
                ld = bootliftdiff(np.asarray(a1[f"h{t}"], float), np.asarray(a1[f"n{t}"], float),
                                  np.asarray(r1[f"h{t}"], float), np.asarray(r1[f"n{t}"], float),
                                  np.asarray(a2[f"h{t}"], float), np.asarray(a2[f"n{t}"], float),
                                  np.asarray(r2[f"h{t}"], float), np.asarray(r2[f"n{t}"], float),
                                  bootstrap, seed=2100 + t)
                lcell[f"tol{t}"] = {"lift_diff_up_minus_down": round(ld[0], 3),
                                    "ci": [round(ld[1], 3), round(ld[2], 3)],
                                    "p_two_sided": round(ld[3], 4)}
            out[key][f"{side}_diff"] = cell
            out[key][f"{side}_lift_diff"] = lcell
    return out


def daily_gate(val: pd.DataFrame, pred: pd.DataFrame, bootstrap: int) -> dict:
    """跨票日选：固定 α=0.10 的预算，剔除 L_down 候选后重新取前 k 个。"""
    df = val.merge(pred[["code", "date", "pS_U"]], on=["code", "date"],
                   how="left", validate="one_to_one")
    base = {f"n{t}": [] for t in TOLS} | {f"h{t}": [] for t in TOLS} | \
           {f"hr{t}": [] for t in TOLS}
    gate = {k: list(v) for k, v in base.items()}
    gate["n_nom"] = []
    base["n_nom"] = []
    rng = np.random.default_rng(20231208)
    for _, g in df.groupby("date", sort=False):
        lab = (g["cS"].to_numpy(dtype=np.int8) == 1)
        nt = int(lab.sum())
        n = len(g)
        if nt == 0 or n <= 1:
            continue
        k = max(1, int(round(DAILY_ALPHA * nt)))
        if k >= n:
            continue
        sc = g["pS_U"].to_numpy(dtype=np.float64)
        dirs = np.sign(g["dir_L"].to_numpy(dtype=np.float64))
        for name, cand in (("base", np.arange(n)), ("gate", np.flatnonzero(dirs >= 0))):
            if len(cand) == 0:
                continue
            pick = cand[np.argsort(-sc[cand], kind="stable")[:k]]
            true_idx = np.flatnonzero(lab)
            d = np.abs(nearest_dists(pick, true_idx))
            hr = np.zeros(len(TOLS))
            for _ in range(RANDOM_REPS):
                rp = rng.choice(cand, size=min(k, len(cand)), replace=False)
                rd = np.abs(nearest_dists(rp, true_idx))
                hr += [(rd <= t).sum() for t in TOLS]
            hr /= RANDOM_REPS
            acc = base if name == "base" else gate
            acc["n_nom"].append(len(pick))
            for t, hrr in zip(TOLS, hr):
                acc[f"n{t}"].append(len(pick))
                acc[f"h{t}"].append(int((d <= t).sum()))
                acc[f"hr{t}"].append(float(hrr))
    out = {}
    for name, acc in (("baseline", base), ("gate_exclude_Ldown", gate)):
        out[name] = {"n_days": len(acc["n_nom"]),
                     "n_nom": int(sum(acc["n_nom"])),
                     "precision": {}}
        for t in TOLS:
            n = np.asarray(acc[f"n{t}"], float)
            h = np.asarray(acc[f"h{t}"], float)
            hr = np.asarray(acc[f"hr{t}"], float)
            v = boot(h, n, bootstrap, seed=3000 + t)
            vr = boot(hr, n, bootstrap, seed=3100 + t)
            out[name]["precision"][f"tol{t}"] = {
                "value": round(v[0], 4), "ci": [round(v[1], 4), round(v[2], 4)],
                "random": round(vr[0], 4), "lift": round(v[0] / max(vr[0], 1e-12), 2)}
    out["diff"], out["lift_diff"] = {}, {}
    for t in TOLS:
        d = bootdiff(np.asarray(gate[f"h{t}"], float), np.asarray(gate[f"n{t}"], float),
                     np.asarray(base[f"h{t}"], float), np.asarray(base[f"n{t}"], float),
                     bootstrap, seed=4000 + t)
        out["diff"][f"tol{t}"] = {"gate_minus_baseline": round(d[0], 4),
                                  "ci": [round(d[1], 4), round(d[2], 4)],
                                  "p_two_sided": round(d[3], 4)}
        ld = bootliftdiff(np.asarray(gate[f"h{t}"], float), np.asarray(gate[f"n{t}"], float),
                          np.asarray(gate[f"hr{t}"], float), np.asarray(gate[f"n{t}"], float),
                          np.asarray(base[f"h{t}"], float), np.asarray(base[f"n{t}"], float),
                          np.asarray(base[f"hr{t}"], float), np.asarray(base[f"n{t}"], float),
                          bootstrap, seed=4100 + t)
        out["lift_diff"][f"tol{t}"] = {"gate_minus_baseline_lift": round(ld[0], 3),
                                       "ci": [round(ld[1], 3), round(ld[2], 3)],
                                       "p_two_sided": round(ld[3], 4)}
    return out


# ---------------------------------------------------------------- 主流程

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", type=int, default=BOOT_REPS)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--seed-dirs", nargs="*", default=list(SEED_DIRS))
    a = ap.parse_args()

    print("[load] val panel + nav ...", flush=True)
    val = load_val()
    print(f"  {len(val):,} 行 / {val.code.nunique()} 票", flush=True)
    print("[load] L/M 枢轴事件（Train+Val）与确认日 ...", flush=True)
    evL = load_events("L", val)
    evM = load_events("M", val)
    clean = load_clean()
    confL = compute_confirmations(evL, "L", clean)
    confM = compute_confirmations(evM, "M", clean)
    del clean, evL, evM
    val = attach_confirmed(val, confL, GROUP_CONF)
    val = attach_confirmed(val, confM, "M_conf")
    print("[calc] 事件短弧/持续性 ...", flush=True)
    ev = event_stats(val)
    for key in (GROUP_PROXY, GROUP_CONF):
        for grp in ("up", "down"):
            c = ev[f"{key}:{grp}"]
            print(f"  {key}:{grp}: n={c['n_events']:,} short_arc={c['short_arc_rate']:.3f} "
                  f"persist10={c['persistence_10']:.3f}", flush=True)
    for key in (GROUP_PROXY, GROUP_CONF):
        d = bootdiff(np.asarray(ev[f"{key}:up"]["_per_stock"]["hit_sa"]),
                     np.asarray(ev[f"{key}:up"]["_per_stock"]["n_sa"]),
                     np.asarray(ev[f"{key}:down"]["_per_stock"]["hit_sa"]),
                     np.asarray(ev[f"{key}:down"]["_per_stock"]["n_sa"]),
                     a.bootstrap, seed=11)
        ev[f"{key}_short_arc_diff"] = {"up_minus_down": round(d[0], 4),
                                        "ci": [round(d[1], 4), round(d[2], 4)],
                                        "p_two_sided": round(d[3], 4)}
        d = bootdiff(np.asarray(ev[f"{key}:up"]["_per_stock"]["hit_p"]),
                     np.asarray(ev[f"{key}:up"]["_per_stock"]["n_p"]),
                     np.asarray(ev[f"{key}:down"]["_per_stock"]["hit_p"]),
                     np.asarray(ev[f"{key}:down"]["_per_stock"]["n_p"]),
                     a.bootstrap, seed=12)
        ev[f"{key}_persistence_diff"] = {"up_minus_down": round(d[0], 4),
                                          "ci": [round(d[1], 4), round(d[2], 4)],
                                          "p_two_sided": round(d[3], 4)}
    for v in ev.values():
        if isinstance(v, dict) and "_per_stock" in v:
            del v["_per_stock"]

    rep: dict = {
        "config": {
            "val": [str(val.date.min()), str(val.date.max())],
            "tols": list(TOLS), "daily_alpha": DAILY_ALPHA,
            "bootstrap_reps": a.bootstrap,
            "gate": "exclude L_down (dir_L < 0), keep up+unknown; same budget k",
            "confirmed_dir": "last L pivot with zigzag threshold confirmed before t",
            "note": "不读 OOS；不覆盖 stage_position_eval.json；事件中心是枢轴日",
        },
        "event_level": ev,
        "seeds": {},
    }
    for name in a.seed_dirs:
        d = ART / name
        if not (d / "val_logp.npy").exists():
            raise SystemExit(f"缺少预测 {d}")
        print(f"[calc] seed {name}: 条件指标 ...", flush=True)
        pred = load_pred(d)
        rep["seeds"][name] = {
            "conditional": conditional_metrics(val, pred, a.bootstrap),
            "daily_gate": daily_gate(val, pred, a.bootstrap),
        }
        g = rep["seeds"][name]["daily_gate"]
        print(f"  daily tol1: base {g['baseline']['precision']['tol1']['value']:.4f} "
              f"gate {g['gate_exclude_Ldown']['precision']['tol1']['value']:.4f} "
              f"diff {g['diff']['tol1']['gate_minus_baseline']:+.4f} "
              f"CI {g['diff']['tol1']['ci']}", flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[write] {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
