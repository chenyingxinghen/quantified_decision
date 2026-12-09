"""关键点趋势标签 v2-causal：可实现逼近版（已归档：docs/archive/2026-12-08/05_关键点标签因果化.md）。

与 v2 (`core/labels/keypoints.py`) 的关系：**保持设计理念，只换确认口径**。

不变的部分（03 §0/§2/§3/§4 全部沿用）：
- 三尺度 S/M/L × 三槽位 N/U/D；没有回撤点/反弹点/震荡起点；
- θ_k = clip(k_k·ATR20/close, 1%, 20%)，k_k 由标定产生；
- soft 三角核 α=0.3、r=clip(round(T/10),1,5)；
- MIN_SPAN / 饱和掩码 / 末段守卫；
- 逐票逐尺度 O(n) 单遍。

唯一改动（这是"可实现逼近"的全部内容）：
- v2：`zigzag_pivots` 事后找枢轴 p_i，`classify_pivots` 用**下一个**枢轴 p_j 命名，
      U 中心放在 p_i（真实低点）。p_i 是否成立取决于未来是否走出 θ ⇒ t 时刻不可判定。
- 本版：逐 bar 状态机在 t 时刻检测到「从最近已确认枢轴走出 ≥θ」时，**当场**产出
      U（上行确认）或 D（下行确认），中心锚定到确认日 t，而不是过去的枢轴价位点。
      于是 y[t] 在 t 时刻完全可判定，推理时不需要任何未来数据。

扩散只向后（t..t+r）：v2 向过去扩散 d=−2..−6 的部分在因果版被禁止——
那部分权重依赖"后来才确认"，正是日志 53 观测到的确认式响应来源。

为什么这不是"用规则替代模型"：
标签的语义从「事后已知的真实低点」变成「当前时刻发生了反转确认」。
模型仍需从 18 个过去量特征里判断这个状态何时发生——它学的是可实时判定的状态，
而不是一个要等未来才知道的标签。日志 55 中 26% 外溢点在因果定义下不再存在。
"""
from __future__ import annotations

import numpy as np

from config import labels as lb
from core.labels.keypoints import scale_threshold, saturated_mask, scale_radius

__all__ = ["causal_centers", "causal_soft_labels", "keypoint_labels_causal"]


def causal_centers(nav: np.ndarray, thr: np.ndarray, sat: np.ndarray,
                   min_amp: float, min_span: int) -> np.ndarray:
    """单尺度因果中心标注，返回 (m,2) int32：[[确认日 idx, 类别(1=U,2=D)], ...]。

    状态机严格因果：第 i 步只读 nav[0..i] 与 thr[0..i]。
    - trend=0：记录运行 hi/lo；x 突破 lo·(1+θ) → U 确认；跌破 hi·(1−θ) → D 确认
    - trend=+1：更新运行高；从高回撤 ≥θ → D 确认（高点被确认）
    - trend=−1：更新运行低；从低反弹 ≥θ → U 确认（低点被确认）

    每次确认都记一个中心，随后进入新趋势；因此中心天然稀疏（由 θ 控制频率）。
    `sat[i]=True` 的日子不产中心（θ 被 clip 到上限，三尺度退化成同一噪声检测）。
    """
    n = len(nav)
    if n < 3:
        return np.empty((0, 2), dtype=np.int32)

    nav_l = np.asarray(nav, dtype=float).tolist()
    thr_l = np.asarray(thr, dtype=float).tolist()
    sat_l = np.asarray(sat, dtype=bool).tolist()

    out: list[tuple[int, int]] = []
    trend = 0
    ext_v = np.nan            # 当前趋势内运行极值
    hi_v = lo_v = np.nan      # trend=0 时的运行高低
    last_center = -10**9

    def switch(i: int, cls: int, base: float, new_trend: int) -> None:
        """状态转移**无条件**发生；MIN_SPAN 只决定是否发标签。

        这是关键：若守卫挡住标签却不切状态，同一段会在后续 bar 反复触发确认，
        间距被压到 MIN_SPAN（实测 S=5/M=6/L=10，k 全部撞上限），θ 失去作用。
        """
        nonlocal trend, ext_v, last_center, hi_v, lo_v
        was_trend = trend
        trend = new_trend
        ext_v = nav_l[i]
        if was_trend == 0:
            if new_trend == 1:
                lo_v = nav_l[i]
            else:
                hi_v = nav_l[i]
        ok = (not sat_l[i] and np.isfinite(base) and base > 0
              and np.isfinite(nav_l[i]) and nav_l[i] > 0)
        if not ok:
            return
        if abs(nav_l[i] / base - 1.0) < min_amp:
            return
        if (i - last_center) < max(lb.KEYPOINT_MIN_GAP, min_span):
            return
        out.append((i, cls))
        last_center = i

    for i in range(n):
        x, t = nav_l[i], thr_l[i]
        if not (x == x and t == t and x > 0):
            continue

        if trend == 0:
            if not np.isfinite(lo_v) or x < lo_v:
                lo_v = x
            if not np.isfinite(hi_v) or x > hi_v:
                hi_v = x
            if np.isfinite(lo_v) and x >= lo_v * (1.0 + t):
                switch(i, 1, lo_v, 1)
            elif np.isfinite(hi_v) and x <= hi_v * (1.0 - t):
                switch(i, 2, hi_v, -1)
        elif trend == 1:
            if not np.isfinite(ext_v) or x > ext_v:
                ext_v = x
            elif x <= ext_v * (1.0 - t):
                switch(i, 2, ext_v, -1)
        else:  # trend == -1
            if not np.isfinite(ext_v) or x < ext_v:
                ext_v = x
            elif x >= ext_v * (1.0 + t):
                switch(i, 1, ext_v, 1)

    if not out:
        return np.empty((0, 2), dtype=np.int32)
    return np.asarray(out, dtype=np.int32)


def causal_soft_labels(n: int, centers: np.ndarray, r: int,
                       alpha: float = lb.KEYPOINT_SOFT_ALPHA) -> np.ndarray:
    """因果软目标 (n,3) float32，列序 [N,U,D]。

    与 v2 `soft_labels` 的唯一差别：`t < ci` 不扩散。
    - y[ci, cls] = 1
    - y[ci+d, cls] = α·(1 − d/(r+1))，d = 1..r
    - 多中心重叠取更大权重；扩散不越过下一个中心。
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
        hi = ci + r
        if j + 1 < m:
            hi = min(hi, int(centers[j + 1, 0]) - 1)
        y[ci, :] = 0.0
        y[ci, cls] = 1.0
        for t in range(ci + 1, min(n - 1, hi) + 1):
            w = alpha * max(0.0, 1.0 - (t - ci) / (r + 1.0))
            if w <= 0.0:
                continue
            cur = 1.0 - float(y[t, 0])
            if w > cur + 1e-9:
                y[t, :] = 0.0
                y[t, cls] = w
                y[t, 0] = 1.0 - w
    return y


def keypoint_labels_causal(nav: np.ndarray, close: np.ndarray, atr: np.ndarray,
                           k_by_scale: dict[str, float] | None = None,
                           min_amp: float = lb.KEYPOINT_MIN_AMP,
                           ) -> dict[str, dict]:
    """单票三尺度因果标注入口，接口与 `keypoint_labels` 完全一致。

    返回 {scale: {"y": (n,3), "centers": (m,2), "pivots": (m,),
                  "r": int, "sat_rate": float}}
    注：因果版不再有"事后枢轴"这一独立对象，`pivots` 即中心日索引。
    """
    ks = dict(lb.KEYPOINT_DEFAULT_K if k_by_scale is None else k_by_scale)
    n = len(nav)
    out: dict[str, dict] = {}
    for s in lb.KEYPOINT_SCALES:
        thr = scale_threshold(close, atr, ks[s])
        sat = saturated_mask(thr)
        centers = causal_centers(nav, thr, sat, min_amp, lb.KEYPOINT_MIN_SPAN[s])
        r = scale_radius(s)
        out[s] = {"y": causal_soft_labels(n, centers, r), "centers": centers,
                  "pivots": centers[:, 0] if len(centers) else np.empty(0, dtype=np.int32),
                  "r": r, "sat_rate": float(sat.mean()) if n else 0.0}
    return out
