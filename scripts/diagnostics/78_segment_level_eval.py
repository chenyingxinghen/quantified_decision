"""stage v2 段级评估（工作日志 61；承接 58 §5 D / 60 §6）。

**预注册（执行前写死，不扫参）**
- 目标：判断模型提名的 S-U 是否系统性偏向「短弧/不持续」事件。这是决定
  「段状态辅助目标（58 §5 A，需重训 2h/seed）」值不值得做的直接证据。
- **核心口径：段质量是真值事件的固有属性，用真值 U + 其后第一个真值 D 计算，
  与预测无关；预测只提供「该事件是否被提名命中」的二值选择。** 这样完全绕开
  「提名 U 滞后真值 U 1–5 日」的时点差污染——任何从 U 起点看未来的指标
  （short_arc / persistence / fwd10）都会被这个时点差混入，无法判读段语义。
- 四项指标（对齐 58 §5 D 的精神）：
  D1 selected_short_arc_rate：被提名命中事件池 vs 全部真值事件池的短弧率
     （U→D≤5 且 D+10 跌回 U 起点）。差为正 = 模型偏向短弧。
  D2 selected_persistence_5/10：两池的 D+5/D+10 仍在 U 上方的比例。差为负 = 模型偏向不持续。
  D3 transition_consistency：提名 U/D 序列相邻异类的最小间隔(MIN_GAP=2)非法率。
  D4 conditional_precision：S-U 提名在 L_up/L_down 两组 ±1/±3/±5 precision 及差值。
- 提名预算 = 该票真值 U/D 数，NMS=5，与现役 49 一致（oracle 预算口径，便于对照）。
- 双 seed 7/27 方向一致才算稳健；分块自助按票 500 次，报点估计与 95% CI。
- 不读 OOS 2025–2026；不覆盖 stage_position_eval.json；不改标签/模型/配置/白名单。

**判定规则（写死）**
- 命中池相对全池：短弧率不升 + persistence 不降（三项幅度均 ≤3pp）且双 seed 一致
  → 模型没有偏向摆动事件，缺口在标签本身（58 §3 的 S 摆动问题），A 收益有限，不晋级。
- 命中池短弧率显著升高 或 persistence 显著下降（任一项幅度 >3pp 且 CI 不过 0）
  → 模型偏向摆动事件，A/C 值得做，另写预注册。
- 提名非法转移率 > 真值 5pp → 转移约束（C）列为下一候选（辅助证据）。
- fwd10 类「从 U 起点看未来」的指标一律不进判定（时点滞后混淆见上），仅诊断。

用法：
    python scripts/diagnostics/78_segment_level_eval.py
    python scripts/diagnostics/78_segment_level_eval.py --bootstrap 200 --out <path>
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
CLEAN = cfg.CLEAN_DIR
ART = cfg.ROOT / "artifacts" / "models" / "stage_keypoint"
DEFAULT_OUT = (cfg.ROOT / "data" / "experiments" / "segment_level_eval"
               / "segment_eval.json")
NMS = 5
TOLS = (1, 3, 5)
MIN_GAP = lb.KEYPOINT_MIN_GAP            # 2：同尺度相邻枢轴最小间隔（标量，全尺度共用）
SHORT_ARC_GAP = 5                        # 58 §3：U→D≤5 算短弧候选
BOOT_REPS = 500
SEED_DIRS = (
    "stage_keypoint_7_20261207_003917",
    "stage_keypoint_27_20261207_010406",
)
PANEL_COLS = ["code", "date", "cS", "dir_L"]
NEW_TOL = 0.03                           # 判定阈值：3pp
RANDOM_REPS = 5                          # D4 随机基线重复次数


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


def load_pred(seed_dir: Path) -> pd.DataFrame:
    idx = pd.read_parquet(seed_dir / "val_index.parquet")
    logp = np.load(seed_dir / "val_logp.npy").astype(np.float32)
    if len(idx) != len(logp):
        raise SystemExit(f"预测长度不一致：{seed_dir.name}")
    nc = len(lb.KEYPOINT_CLASSES)
    si = lb.KEYPOINT_SCALES.index("S")
    idx["pS_U"] = np.exp(logp[:, si * nc + 1]).astype(np.float32)
    idx["pS_D"] = np.exp(logp[:, si * nc + 2]).astype(np.float32)
    return idx[["code", "date", "pS_U", "pS_D"]]


# ---------------------------------------------------------------- 工具

def nms_pick(score: np.ndarray, k: int, tol: int = NMS) -> np.ndarray:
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


def nearest_abs(true_idx: np.ndarray, pred_idx: np.ndarray) -> np.ndarray:
    """每个 true 到最近 pred 的绝对距离（用于「事件是否被命中」判定）。"""
    if len(true_idx) == 0 or len(pred_idx) == 0:
        return np.full(len(true_idx), 9999, dtype=np.int64)
    n = len(pred_idx)
    j = np.searchsorted(pred_idx, true_idx)
    lo = pred_idx[np.clip(j - 1, 0, n - 1)]
    hi = pred_idx[np.clip(j, 0, n - 1)]
    dlo = np.where(j > 0, np.abs(true_idx - lo), np.inf)
    dhi = np.where(j < n, np.abs(true_idx - hi), np.inf)
    return np.minimum(dlo, dhi).astype(np.int64)


def boot(h: np.ndarray, n: np.ndarray, reps: int, seed: int) -> tuple[float, float, float]:
    """按票分块自助，返回点估计与 95% 区间。"""
    h, n = np.asarray(h, float), np.asarray(n, float)
    keep = n > 0
    h, n = h[keep], n[keep]
    if len(h) == 0:
        return 0.0, 0.0, 0.0
    point = float(h.sum() / n.sum())
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(h), size=(reps, len(h)))
    hs, ns = h[ix].sum(1), n[ix].sum(1)
    vals = np.divide(hs, ns, out=np.full(reps, np.nan), where=ns > 0)
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return point, float(lo), float(hi)


def bootdiff(ha: np.ndarray, na: np.ndarray, hb: np.ndarray, nb: np.ndarray,
             reps: int, seed: int) -> tuple[float, float, float, float]:
    """配对分块自助：A−B，单元一一对应（同票）。"""
    ha, na, hb, nb = (np.asarray(v, float) for v in (ha, na, hb, nb))
    keep = (na > 0) & (nb > 0)
    ha, na, hb, nb = ha[keep], na[keep], hb[keep], nb[keep]
    if len(ha) == 0:
        return 0.0, 0.0, 0.0, 1.0
    point = float(ha.sum() / na.sum() - hb.sum() / nb.sum())
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(ha), size=(reps, len(ha)))
    vals = ha[ix].sum(1) / na[ix].sum(1) - hb[ix].sum(1) / nb[ix].sum(1)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    p = min(1.0, 2.0 * min(float((vals > 0).mean()), float((vals < 0).mean())))
    return point, float(lo), float(hi), p


# ---------------------------------------------------------------- 事件段质量

def event_quality(u: np.ndarray, d: np.ndarray, nav: np.ndarray) -> np.ndarray:
    """每个真值 U 的段质量标签（固有属性，与预测无关）。

    返回 (len(u), 3) 的 int8 数组：[is_short_arc, persist_5, persist_10]。
    - is_short_arc：U 后 ≤5 日内出现真值 D，且 D+10 跌回 U 起点（58 §3 定义）。
    - persist_5/10：U 后 ≤20 日内出现真值 D，且 D+5/D+10 仍在 U 上方。
    无法评估（后续 D 不存在或 nav 越界/非有限）的置 -1，统计时排除。
    """
    q = np.full((len(u), 3), -1, dtype=np.int8)
    if len(u) == 0 or len(d) == 0:
        return q
    n = len(nav)
    j = np.searchsorted(d, u, side="right")
    has = j < len(d)
    jd = np.where(has, d[np.clip(j, 0, len(d) - 1)], -1)
    gap = jd - u
    d10 = np.clip(jd + 10, 0, n - 1)
    d5 = np.clip(jd + 5, 0, n - 1)
    ok_sa = ((jd >= 0) & (gap <= SHORT_ARC_GAP) & (jd + 10 < n)
             & np.isfinite(nav[u]) & np.isfinite(nav[d10]))
    ok_p5 = ((jd >= 0) & (gap <= 20) & (jd + 5 < n)
             & np.isfinite(nav[u]) & np.isfinite(nav[d5]))
    ok_p10 = ((jd >= 0) & (gap <= 20) & (jd + 10 < n)
              & np.isfinite(nav[u]) & np.isfinite(nav[d10]))
    q[ok_sa, 0] = (nav[d10[ok_sa]] <= nav[u[ok_sa]]).astype(np.int8)
    q[ok_p5, 1] = (nav[d5[ok_p5]] > nav[u[ok_p5]]).astype(np.int8)
    q[ok_p10, 2] = (nav[d10[ok_p10]] > nav[u[ok_p10]]).astype(np.int8)
    return q


def transition_counters(u: np.ndarray, d: np.ndarray) -> dict:
    """提名序列的交替合法性：相邻异类间隔、非法转移计数。"""
    if len(u) == 0 or len(d) == 0:
        return {"n_adj": 0, "n_opp": 0, "opp_illegal": 0,
                "n_same": 0, "same_illegal": 0, "opp_gaps": []}
    pos = np.concatenate([u, d])
    typ = np.concatenate([np.ones(len(u), np.int8), np.full(len(d), 2, np.int8)])
    order = np.argsort(pos, kind="stable")
    pos, typ = pos[order], typ[order]
    gap = np.diff(pos)
    opp = typ[:-1] != typ[1:]
    same = ~opp
    return {
        "n_adj": int(len(gap)),
        "n_opp": int(opp.sum()),
        "opp_illegal": int((gap[opp] < MIN_GAP).sum()) if opp.any() else 0,
        "n_same": int(same.sum()),
        "same_illegal": int((gap[same] < MIN_GAP).sum()) if same.any() else 0,
        "opp_gaps": gap[opp].tolist(),
    }


# ---------------------------------------------------------------- 主统计

def evaluate(df: pd.DataFrame, seed: int, bootstrap: int) -> dict:
    """按票累计「命中池 vs 全池」段质量，再分块自助。"""
    B = bootstrap
    # 每个 tol、每个质量维度的 (全池 n/h, 命中池 n/h)；质量维度 0=short_arc 1=p5 2=p10
    pool = {(t, k): {"n": [], "h": []} for t in TOLS for k in range(3)}
    hit = {(t, k): {"n": [], "h": []} for t in TOLS for k in range(3)}
    trans_truth = {"n_opp": [], "opp_illegal": [], "n_adj": [], "n_same": [],
                   "same_illegal": []}
    trans_pred = {"n_opp": [], "opp_illegal": [], "n_adj": [], "n_same": [],
                  "same_illegal": []}
    opp_gaps_truth: list[int] = []
    opp_gaps_pred: list[int] = []
    # D4 分组 precision
    cp = {(grp, t): {"h": [], "n": []} for grp in ("up", "down") for t in TOLS}
    cp_random = {(grp, t): {"h": [], "n": []} for grp in ("up", "down") for t in TOLS}
    rng = np.random.default_rng(9042026 + seed)

    for code, g in df.groupby("code", sort=False):
        g = g.sort_values("date")
        c = g["cS"].to_numpy(dtype=np.int8)
        nav = g["nav"].to_numpy(dtype=np.float64)
        tu = np.flatnonzero(c == 1)
        td = np.flatnonzero(c == 2)
        pu = nms_pick(g["pS_U"].to_numpy(dtype=np.float64), len(tu))
        pd_ = nms_pick(g["pS_D"].to_numpy(dtype=np.float64), len(td))

        # D1/D2：段质量只由真值事件决定；预测只决定命中与否
        q = event_quality(tu, td, nav)
        dist = nearest_abs(tu, pu)
        for t in TOLS:
            is_hit = dist <= t
            for k in range(3):
                valid = q[:, k] >= 0
                pool[(t, k)]["n"].append(int(valid.sum()))
                pool[(t, k)]["h"].append(int(q[valid, k].sum()))
                hv = valid & is_hit
                hit[(t, k)]["n"].append(int(hv.sum()))
                hit[(t, k)]["h"].append(int(q[hv, k].sum()) if hv.any() else 0)

        # D3 转移一致性：真值 U/D 序列 vs 提名 U/D 序列
        tt = transition_counters(tu, td)
        pt = transition_counters(pu, pd_)
        for k in trans_truth:
            trans_truth[k].append(tt[k])
            trans_pred[k].append(pt[k])
        opp_gaps_truth.extend(tt["opp_gaps"])
        opp_gaps_pred.extend(pt["opp_gaps"])

        # D4 分组 precision（按提名日条件）：提名 U 落在真值 U ±tol 内。
        # 随机基线：同票打乱 pS_U 分数后走同样 NMS + 提名数，重复 RANDOM_REPS 次取均值。
        if len(tu) == 0 or len(pu) == 0:
            for grp in ("up", "down"):
                for t in TOLS:
                    cp[(grp, t)]["n"].append(0); cp[(grp, t)]["h"].append(0)
                    cp_random[(grp, t)]["n"].append(0); cp_random[(grp, t)]["h"].append(0)
            continue
        dl = g["dir_L"].to_numpy()
        score_u = g["pS_U"].to_numpy(dtype=np.float64)
        du = nearest_abs(pu, tu)                       # 每个提名到最近真值 U
        rand_rp = [nms_pick(rng.permutation(score_u), len(tu))
                   for _ in range(RANDOM_REPS)]
        rand_du = [nearest_abs(rp, tu) for rp in rand_rp]  # 每个随机提名到最近真值 U
        for grp, want in (("up", 1), ("down", -1)):
            m = dl[pu] == want
            rm = [dl[rp] == want for rp in rand_rp]    # 随机提名的同组掩码
            for t in TOLS:
                cell = cp[(grp, t)]
                cell["n"].append(int(m.sum()))
                cell["h"].append(int((du[m] <= t).sum()) if m.any() else 0)
                rc = cp_random[(grp, t)]
                rc["n"].append(int(m.sum()) if m.any() else 0)
                # 随机基线：同组随机提名的命中比例（每个 rep 一个比率，取均值）
                rates = [float((rd[mr] <= t).mean()) if mr.any() else 0.0
                         for rd, mr in zip(rand_du, rm)]
                rc["h"].append(float(np.mean(rates)) * int(m.sum()) if m.any() else 0.0)

    out: dict = {"n_stocks": int(df.code.nunique())}

    # D1/D2：命中池 vs 全池，配对自助（按票一一对应）
    names = {0: "short_arc", 1: "persistence_5", 2: "persistence_10"}
    out["segments"] = {}
    for k, nm in names.items():
        for t in TOLS:
            ph, nh = np.asarray(hit[(t, k)]["h"], float), np.asarray(hit[(t, k)]["n"], float)
            ah, an = np.asarray(pool[(t, k)]["h"], float), np.asarray(pool[(t, k)]["n"], float)
            vh = boot(ph, nh, B, 100 + k * 10 + t)
            va = boot(ah, an, B, 200 + k * 10 + t)
            dv = bootdiff(ph, nh, ah, an, B, 300 + k * 10 + t)
            out["segments"].setdefault(nm, {})[f"tol{t}"] = {
                "all_pool": {"value": round(va[0], 4),
                             "ci": [round(va[1], 4), round(va[2], 4)],
                             "n": int(an.sum())},
                "selected_pool": {"value": round(vh[0], 4),
                                  "ci": [round(vh[1], 4), round(vh[2], 4)],
                                  "n": int(nh.sum())},
                "diff_selected_minus_all": {"value": round(dv[0], 4),
                                            "ci": [round(dv[1], 4), round(dv[2], 4)],
                                            "p_two_sided": round(dv[3], 4)},
            }

    # D3
    def tstat(t: dict) -> dict:
        nopp = np.asarray(t["n_opp"], float)
        ill = np.asarray(t["opp_illegal"], float)
        v = boot(ill, nopp, B, 4)
        return {"value": round(v[0], 4), "ci": [round(v[1], 4), round(v[2], 4)],
                "n_opposite": int(nopp.sum()), "n_illegal": int(ill.sum())}

    v = bootdiff(np.asarray(trans_pred["opp_illegal"], float),
                 np.asarray(trans_pred["n_opp"], float),
                 np.asarray(trans_truth["opp_illegal"], float),
                 np.asarray(trans_truth["n_opp"], float), B, 5)
    out["transition"] = {
        "min_gap": MIN_GAP,
        "illegal_opposite_rate": {
            "truth": tstat(trans_truth), "pred": tstat(trans_pred),
            "diff_pred_minus_truth": {"value": round(v[0], 4),
                                      "ci": [round(v[1], 4), round(v[2], 4)],
                                      "p_two_sided": round(v[3], 4)},
        },
        "opposite_gap_median": {
            "truth": float(np.median(opp_gaps_truth)) if opp_gaps_truth else None,
            "pred": float(np.median(opp_gaps_pred)) if opp_gaps_pred else None,
        },
        "alternation_rate": {
            "truth": round(float(np.sum(trans_truth["n_opp"])
                                 / max(np.sum(trans_truth["n_adj"]), 1)), 4),
            "pred": round(float(np.sum(trans_pred["n_opp"])
                                / max(np.sum(trans_pred["n_adj"]), 1)), 4),
        },
    }

    # D4：L_up/down 分组 precision（随机基线用同流程随机提名，按票累计）
    out["conditional_precision"] = {}
    for t in TOLS:
        up, dn = cp[("up", t)], cp[("down", t)]
        ru, rd = cp_random[("up", t)], cp_random[("down", t)]
        vu = boot(up["h"], up["n"], B, 10 + t)
        vd = boot(dn["h"], dn["n"], B, 20 + t)
        vr_u = boot(ru["h"], ru["n"], B, 40 + t)
        vr_d = boot(rd["h"], rd["n"], B, 50 + t)
        diff = bootdiff(up["h"], up["n"], dn["h"], dn["n"], B, 30 + t)
        out["conditional_precision"][f"tol{t}"] = {
            "L_up": {"value": round(vu[0], 4), "ci": [round(vu[1], 4), round(vu[2], 4)],
                     "random": round(vr_u[0], 4),
                     "lift": round(vu[0] / max(vr_u[0], 1e-12), 2),
                     "n_nom": int(np.sum(up["n"]))},
            "L_down": {"value": round(vd[0], 4), "ci": [round(vd[1], 4), round(vd[2], 4)],
                       "random": round(vr_d[0], 4),
                       "lift": round(vd[0] / max(vr_d[0], 1e-12), 2),
                       "n_nom": int(np.sum(dn["n"]))},
            "diff_up_minus_down": {"value": round(diff[0], 4),
                                   "ci": [round(diff[1], 4), round(diff[2], 4)],
                                   "p_two_sided": round(diff[3], 4)},
        }
    return out


def verdict(rep: dict, seeds: list[str]) -> dict:
    """按预注册判定规则汇总双 seed。"""
    per_seed = {}
    for s in seeds:
        seg = rep["seeds"][s]["segments"]
        # tol=3 为主判定口径（与 49 的命中半径一致）；tol=1/5 作稳健性对照
        sm = seg["short_arc"]["tol3"]["diff_selected_minus_all"]
        p5 = seg["persistence_5"]["tol3"]["diff_selected_minus_all"]
        p10 = seg["persistence_10"]["tol3"]["diff_selected_minus_all"]
        tr = rep["seeds"][s]["transition"]["illegal_opposite_rate"]["diff_pred_minus_truth"]
        per_seed[s] = {
            "short_arc_diff": sm["value"], "short_arc_ci": sm["ci"],
            "persistence_5_diff": p5["value"], "persistence_5_ci": p5["ci"],
            "persistence_10_diff": p10["value"], "persistence_10_ci": p10["ci"],
            "transition_diff": tr["value"],
        }
    sig_bad = lambda v: (v["short_arc_diff"] > NEW_TOL and v["short_arc_ci"][0] > 0) or \
                        (v["persistence_5_diff"] < -NEW_TOL and v["persistence_5_ci"][1] < 0) or \
                        (v["persistence_10_diff"] < -NEW_TOL and v["persistence_10_ci"][1] < 0)
    any_bad = all(sig_bad(v) for v in per_seed.values())
    all_mild = all(abs(v["short_arc_diff"]) <= NEW_TOL
                   and abs(v["persistence_5_diff"]) <= NEW_TOL
                   and abs(v["persistence_10_diff"]) <= NEW_TOL
                   for v in per_seed.values())
    trans_bad = all(v["transition_diff"] > 0.05 for v in per_seed.values())
    head = per_seed[seeds[0]]
    if any_bad:
        decision = "SEGMENT_TARGET_WORTH_TESTING"   # A/C 值得测，另写预注册
    elif all_mild:
        decision = "NO_PROMOTION_LABEL_IS_BOTTLENECK"  # 无偏向，缺口在标签
    else:
        decision = "INCONSISTENT_SEEDS"
    return {
        "per_seed": per_seed,
        "primary_tol": 3,
        "transition_gt_5pp": bool(trans_bad),
        "decision": decision,
        "note": ("A=段状态辅助目标(58 §5 A)，C=转移损失/CRF(58 §5 C)，均须另写预注册。"
                 " 段质量由真值事件定义，预测只决定命中，已剔除时点滞后混淆。"),
    }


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
    rep: dict = {
        "config": {
            "val": [str(val.date.min())[:10], str(val.date.max())[:10]],
            "nms": NMS, "min_gap": MIN_GAP, "short_arc_gap": SHORT_ARC_GAP,
            "tols": list(TOLS), "bootstrap_reps": a.bootstrap, "new_tol": NEW_TOL,
            "primary_tol": 3,
            "note": ("段质量由真值 U+真值 D 定义（事件固有属性）；预测只提供命中/未命中；"
                     "全池 vs 命中池配对自助；不读 OOS"),
        },
        "seeds": {},
    }
    for name in a.seed_dirs:
        d = ART / name
        if not (d / "val_logp.npy").exists():
            raise SystemExit(f"缺少预测 {d}")
        print(f"[calc] seed {name} ...", flush=True)
        pred = load_pred(d)
        df = val.merge(pred, on=["code", "date"], how="left", validate="one_to_one")
        if df["pS_U"].isna().any():
            raise SystemExit("预测与面板未完全对齐")
        del pred
        rep["seeds"][name] = evaluate(df, seed=int(name.split("_")[2]),
                                      bootstrap=a.bootstrap)
        sg = rep["seeds"][name]["segments"]["short_arc"]["tol3"]
        print(f"  short_arc 全池 {sg['all_pool']['value']:.4f} / "
              f"命中池 {sg['selected_pool']['value']:.4f} "
              f"差 {sg['diff_selected_minus_all']['value']:+.4f} "
              f"CI {sg['diff_selected_minus_all']['ci']}", flush=True)
        tr = rep["seeds"][name]["transition"]["illegal_opposite_rate"]["diff_pred_minus_truth"]
        print(f"  非法转移率差 {tr['value']:+.4f} CI {tr['ci']}", flush=True)

    rep["verdict"] = verdict(rep, a.seed_dirs)
    print(f"\n[verdict] {rep['verdict']['decision']}", flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[write] {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
