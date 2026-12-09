"""关键点趋势标签 v2：按尺度分槽的稀疏枢轴标注（docs/design/03_关键点趋势标签设计.md）。

设计要点（与 v1 的差别见 03 §0 变更说明）：

- 每根 K 线在 S/M/L 三个尺度上**各有一份标签**，同一日允许不同尺度取不同值；
- 每槽位 3 类：N 无事件 / U 上升起点 / D 下降起点，**没有回撤点/反弹点/震荡起点**——
  回撤语义由「L=N 且 S=D」这类跨尺度组合承载（03 §3.3）；
- 枢轴按它**开启**的段命名（未来侧命名），不按结束的段命名；
- 枢轴确认是事后的，标签可以用未来数据，特征不可以用（03 §7）。

性能：逐票逐尺度单遍 O(n) 扫描。实测基准见 `tests/test_keypoints.py`。
"""
from __future__ import annotations

import numpy as np

from config import labels as lb

__all__ = [
    "scale_threshold", "zigzag_pivots", "merge_small_segments",
    "classify_pivots", "soft_labels", "keypoint_labels", "scale_radius",
]


def scale_radius(scale: str) -> int:
    """扩散半径 r = clip(round(T_k/10), 1, 5)（03 §4）。"""
    t = lb.SCALE_T[scale]
    return int(np.clip(round(t / 10.0), lb.KEYPOINT_R_MIN, lb.KEYPOINT_R_MAX))


def scale_threshold(close: np.ndarray, atr: np.ndarray, k: float) -> np.ndarray:
    """θ_k = clip(k · ATR20 / close, 1%, 20%)（03 §2.2）。

    k 未标定（<=0）时抛错——沿用单一 ATR 倍数会让 S/M/L 只是三个名字。
    """
    if k <= 0:
        raise ValueError("k_k 未标定（<=0）；先跑 scripts/pipeline/33_calibrate_keypoint_scale.py")
    close = np.asarray(close, dtype=float)
    atr = np.asarray(atr, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        thr = k * atr / close
    thr = np.where(np.isfinite(thr) & (close > 0), thr, np.nan)
    return np.clip(thr, lb.KEYPOINT_THR_MIN, lb.KEYPOINT_THR_MAX)


def zigzag_pivots(nav: np.ndarray, thr: np.ndarray) -> np.ndarray:
    """单尺度 zigzag，返回到端点的枢轴索引（含末端补点）。

    逻辑与 `scripts/pipeline/32_build_labels_v2.py::_zigzag_stages` 同源，
    但阈值逐日可变为 θ_k，且只返回枢轴、不切阶段。

    返回 int32 数组，升序去重。末端未确认段补最后一个有效点，
    保证末尾一段的起点仍可定性。
    """
    nav_l = np.asarray(nav, dtype=float).tolist()
    thr_l = np.asarray(thr, dtype=float).tolist()
    n = len(nav_l)
    if n < 3:
        return np.empty(0, dtype=np.int32)

    idx0 = -1
    for i in range(n):
        x, t = nav_l[i], thr_l[i]
        if x == x and t == t and x > 0:  # NaN 检查
            idx0 = i
            break
    if idx0 < 0 or n - idx0 < 3:
        return np.empty(0, dtype=np.int32)

    piv: list[int] = [idx0]
    trend = 0
    hi_i = lo_i = idx0
    hi_v = lo_v = nav_l[idx0]
    ext_i = idx0
    ext_v = nav_l[idx0]
    last_valid = idx0

    for i in range(idx0 + 1, n):
        x = nav_l[i]
        t = thr_l[i]
        if not (x == x and t == t and x > 0):
            continue
        last_valid = i
        if trend == 0:
            if x > hi_v:
                hi_i, hi_v = i, x
            if x < lo_v:
                lo_i, lo_v = i, x
            if x >= lo_v * (1.0 + t):
                piv.append(lo_i)
                trend = 1
                ext_i, ext_v = hi_i, hi_v
            elif x <= hi_v * (1.0 - t):
                piv.append(hi_i)
                trend = -1
                ext_i, ext_v = lo_i, lo_v
        elif trend == 1:
            if x > ext_v:
                ext_i, ext_v = i, x
            elif x <= ext_v * (1.0 - t):
                piv.append(ext_i)
                trend = -1
                ext_i, ext_v = i, x
        else:
            if x < ext_v:
                ext_i, ext_v = i, x
            elif x >= ext_v * (1.0 + t):
                piv.append(ext_i)
                trend = 1
                ext_i, ext_v = i, x

    if last_valid != piv[-1]:
        piv.append(last_valid)

    out = np.unique(np.asarray(piv, dtype=np.int32))
    return out


def merge_small_segments(piv: np.ndarray, nav: np.ndarray,
                         min_amp: float = lb.KEYPOINT_MIN_AMP,
                         min_span: int = 0) -> np.ndarray:
    """迭代删除不合格的段端点，直到所有段满足幅度与最短时长约束。

    不合格 = 幅度 < min_amp **或** 段长 < min_span。后者是必需的：
    阈值在粗尺度饱和时（新股上市初期 ATR/close > 20%），zigzag 会退化成噪声检测，
    L 尺度上会产出只隔 1 天的两个"枢轴"——物理上不可能，是错误标注。

    删除策略：每次取**段长最短**的不合格段，删掉它两端里更冗余的一端——
    首段删起点、末段删末点、中间段删两侧幅度更小的端点，避免产生新孤立枢轴。
    O(m²)；m 为单票枢轴数（典型 20~80），可忽略。
    """
    p = list(int(i) for i in piv)
    nav_l = np.asarray(nav, dtype=float)
    guard = 0

    while len(p) > 2 and guard < 4 * len(p) + 16:
        guard += 1
        worst_j, worst_span = -1, None
        for j in range(len(p) - 1):
            a, b = nav_l[p[j]], nav_l[p[j + 1]]
            if not (np.isfinite(a) and np.isfinite(b) and a > 0):
                amp = 0.0
            else:
                amp = abs(b / a - 1.0)
            span = p[j + 1] - p[j]
            if amp < min_amp or span < min_span:
                if worst_span is None or span < worst_span:
                    worst_j, worst_span = j, span
        if worst_j < 0:
            break

        j = worst_j
        if j == 0:
            del p[0]
        elif j == len(p) - 2:
            del p[-1]
        else:
            left = abs(nav_l[p[j]] / nav_l[p[j - 1]] - 1.0)
            right = abs(nav_l[p[j + 2]] / nav_l[p[j + 1]] - 1.0)
            if left <= right:
                del p[j]
            else:
                del p[j + 1]

    # 只剩两个枢轴时上面的循环已退出，仍需校验其段长——末端补点常造成
    # 「最后两个枢轴相隔 1 天」，那一段的命名是错的，宁可不产出标签。
    while len(p) == 2 and (p[1] - p[0]) < max(min_span, 1):
        p.pop()
    return np.asarray(p, dtype=np.int32)


def classify_pivots(piv: np.ndarray, nav: np.ndarray) -> np.ndarray:
    """把枢轴按它开启的段命名（未来侧命名，03 §3.1）。

    返回 (m, 2) int32：[[idx, cls], ...]，cls ∈ {1=U, 2=D}，按 idx 升序。
    最后一个枢轴不产生标签（它开启的段尚未完成，无法定性）。
    """
    if len(piv) < 2:
        return np.empty((0, 2), dtype=np.int32)
    nav_l = np.asarray(nav, dtype=float)
    out: list[tuple[int, int]] = []
    for j in range(len(piv) - 1):
        i, ni = int(piv[j]), int(piv[j + 1])
        a, b = nav_l[i], nav_l[ni]
        if not (np.isfinite(a) and np.isfinite(b) and a > 0):
            continue
        if abs(b / a - 1.0) < lb.KEYPOINT_MIN_AMP:
            continue
        out.append((i, 1 if b > a else 2))
    if not out:
        return np.empty((0, 2), dtype=np.int32)
    return np.asarray(out, dtype=np.int32)


def soft_labels(n: int, centers: np.ndarray, r: int,
                alpha: float = lb.KEYPOINT_SOFT_ALPHA) -> np.ndarray:
    """单尺度软目标，返回 (n, 3) float32，列序 [N, U, D]（03 §4）。

    y[中心] = onehot（权重 1）；邻域 d 日权重 α·(1 − d/(r+1))；
    邻域内多中心重叠时取权重更大者；扩散不越过相邻枢轴。
    """
    y = np.zeros((n, 3), dtype=np.float32)
    y[:, 0] = 1.0
    if len(centers) == 0 or r <= 0:
        return y

    m = len(centers)
    for j in range(m):
        ci, cls = int(centers[j, 0]), int(centers[j, 1])
        if not (0 <= ci < n):
            continue
        lo = ci - r
        hi = ci + r
        if j > 0:
            lo = max(lo, int(centers[j - 1, 0]) + 1)
        if j + 1 < m:
            hi = min(hi, int(centers[j + 1, 0]) - 1)
        if lo <= ci <= hi:
            y[ci, :] = 0.0
            y[ci, cls] = 1.0
        for t in range(max(0, lo), min(n - 1, hi) + 1):
            if t == ci:
                continue
            d = abs(t - ci)
            w = alpha * max(0.0, 1.0 - d / (r + 1.0))
            if w <= 0.0:
                continue
            cur = 1.0 - float(y[t, 0])
            if w > cur + 1e-9:
                y[t, :] = 0.0
                y[t, cls] = w
                y[t, 0] = 1.0 - w
    return y


def saturated_mask(thr: np.ndarray) -> np.ndarray:
    """阈值饱和日：θ_k 被 clip 到上限，zigzag 在该区间退化为噪声检测（§12.4）。

    新股上市初期 ATR/close 常 > 20%，此时 k·ATR/close 被截断到 KEYPOINT_THR_MAX，
    阈值不再随尺度变化，三档尺度在此区间等同——必须识别出来，否则会产出
    只隔 1 天的"长周期枢轴"这类错误标注。
    """
    t = np.asarray(thr, dtype=float)
    return np.isfinite(t) & (t >= lb.KEYPOINT_THR_MAX * (1.0 - lb.KEYPOINT_SAT_RATIO))


def keypoint_labels(nav: np.ndarray, close: np.ndarray, atr: np.ndarray,
                    k_by_scale: dict[str, float] | None = None,
                    min_amp: float = lb.KEYPOINT_MIN_AMP,
                    ) -> dict[str, dict]:
    """单票三尺度标注入口（03 §2/§4）。

    参数
    ----
    nav, close, atr : 同一票同日期的等长数组，已按日期升序、无缺口（停牌 nav 已 ffill）。
    k_by_scale : {"S": k, "M": k, "L": k}，缺省读 lb.KEYPOINT_DEFAULT_K（0 会抛错）。

    返回 {scale: {"y": (n,3) float32, "centers": (m,2) int32, "pivots": (p,),
                  "r": int, "sat_rate": float}}
    """
    ks = dict(lb.KEYPOINT_DEFAULT_K if k_by_scale is None else k_by_scale)
    n = len(nav)
    out: dict[str, dict] = {}
    for s in lb.KEYPOINT_SCALES:
        thr = scale_threshold(close, atr, ks[s])
        sat = saturated_mask(thr)
        piv = zigzag_pivots(nav, thr)
        if len(piv):
            piv = piv[~sat[piv]]                     # 饱和日不得成为枢轴
        piv = merge_small_segments(piv, nav, min_amp, lb.KEYPOINT_MIN_SPAN[s])
        centers = classify_pivots(piv, nav)
        if len(centers):
            centers = centers[~sat[centers[:, 0]]]
        r = scale_radius(s)
        out[s] = {"y": soft_labels(n, centers, r), "centers": centers,
                  "pivots": piv, "r": r,
                  "sat_rate": float(sat.mean()) if n else 0.0}
    return out
