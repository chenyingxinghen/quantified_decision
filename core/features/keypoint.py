"""关键点标注的因果代理特征（docs/design/03_关键点趋势标签设计.md §7）。

**不得使用事后枢轴**（如 `last_pivot_age`）：枢轴确认要看到 t 之后的价格，直接当特征
就是未来函数。这里全部用「截至 t 的窗口极值」构造因果代理，与事后枢轴同名不同义，
列名刻意区分（`age_from_low` vs `last_pivot_age`）。

每个尺度 k 输出 6 列，3 尺度共 18 列：

    age_from_low_k       距窗口 T_k 内最低点的天数（U 起点刚成立时小）
    rise_from_low_k      nav / min(nav[t-T_k:t]) - 1
    age_from_high_k      距窗口最高点的天数（D 起点刚成立时小）
    drawdown_from_high_k nav / max(nav[t-T_k:t]) - 1      （<= 0）
    dir_k                sign(nav[t] - nav[t-T_k])
    retr_ratio_k         当前回撤 / 此前推进幅度（区分回撤与真反转）

输入须已按 code 分组、日期升序、**每票按交易日连续对齐**（clean 层已满足）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import labels as lb

__all__ = ["feature_names", "build_keypoint_features"]

_EPS = lb.KEYPOINT_FEATURE_EPS


def feature_names() -> list[str]:
    names: list[str] = []
    for s in lb.KEYPOINT_SCALES:
        names += [f"age_from_low_{s}", f"rise_from_low_{s}",
                  f"age_from_high_{s}", f"drawdown_from_high_{s}",
                  f"dir_{s}", f"retr_ratio_{s}"]
    return names


def _rolling_ext(vals: np.ndarray, win: int, is_min: bool) -> np.ndarray:
    minp = max(2, int(win * 0.8))
    roll = pd.DataFrame(vals).rolling(win, min_periods=minp)
    return (roll.min() if is_min else roll.max()).to_numpy(dtype=np.float64)


def _days_since_extreme(vals: np.ndarray, ext: np.ndarray, win: int) -> np.ndarray:
    """`age[t] = t - argmin/argmax(vals[t-win+1 : t])`，即**窗口极值距今天数**。

    语义必须是「距窗口极值」，不是「距最近一次创新极值」。两者在多日横盘时差很多，
    而 U/D 判定要的是前者（§7：U 起点刚成立时 `age_from_low` 小）。

    实现上**不能**用「`isclose(vals, rolling_ext)` + `maximum.accumulate`」：
    那只在「今天恰好是窗口极值」时为 True，一旦极值不是当天（绝大多数行）链就断，
    `last` 永久停在 −1，导致 35–42% 的行被静默置 NaN，且生效的那部分语义还是错的。
    改为「从最近到最远逐层比对」：第 k 层查 `vals[t-k] == ext[t]`，先命中者即答案。
    有并列极值时取**最近**的那次（「今天又回到窗口最低价」记 age=0，符合「刚触底」语义）。
    O(D·C·win)，全 numpy 切片向量化，无 Python 热循环也无大块临时数组（win <= 40）。

    `ext` 由 `_rolling_ext` 用同一批 float64 值算 rolling min/max，等于其中某个样本值，
    所以 `==` 精确比较成立，不需要容差。`ext` 为 NaN（滚动窗口有效值不足）时结果也为 NaN。
    """
    D, C = vals.shape
    out = np.full((D, C), np.nan, dtype=np.float32)
    ok = np.isfinite(ext)
    remaining = int(ok.sum())
    if remaining == 0:
        return out
    found = np.full((D, C), np.inf, dtype=np.float32)
    for k in range(min(win, D)):
        if k == 0:
            sub_v, sub_e, sub_f, sub_ok = vals, ext, found, ok
        else:
            sub_v, sub_e = vals[:D - k], ext[k:]
            sub_f, sub_ok = found[k:], ok[k:]
        hit = sub_ok & ~np.isfinite(sub_f) & (sub_v == sub_e)
        n = int(hit.sum())
        if n:
            sub_f[hit] = float(k)
            remaining -= n
            if remaining == 0:
                break
    out[ok] = found[ok]
    return out


def build_keypoint_features(df: pd.DataFrame, nav_col: str = "nav") -> pd.DataFrame:
    """返回与 df 行对齐的特征长表：code, date + 18 列。

    df 须含 code / date / nav；同一 date 在同一票内唯一。
    """
    need = {"code", "date", nav_col}
    if not need.issubset(df.columns):
        raise KeyError(f"缺少列: {need - set(df.columns)}")

    base = df[["code", "date", nav_col]].copy()
    wide = base.pivot(index="date", columns="code", values=nav_col)
    dates = wide.index.to_numpy()
    codes = wide.columns.to_numpy()
    vals = wide.to_numpy(dtype=np.float64)
    D, C = vals.shape
    if D * C == 0:
        return base[["code", "date"]].assign(**{n: np.float32(np.nan) for n in feature_names()})

    feats: dict[str, np.ndarray] = {}
    for s in lb.KEYPOINT_SCALES:
        t = lb.SCALE_T[s]
        win = min(t, D)
        rmin = _rolling_ext(vals, win, is_min=True)
        rmax = _rolling_ext(vals, win, is_min=False)
        safe_min = np.where(rmin > _EPS, rmin, np.nan)
        safe_max = np.where(rmax > _EPS, rmax, np.nan)

        feats[f"age_from_low_{s}"] = _days_since_extreme(vals, rmin, win)
        feats[f"age_from_high_{s}"] = _days_since_extreme(vals, rmax, win)

        with np.errstate(invalid="ignore", divide="ignore"):
            rise = vals / safe_min - 1.0
            dd = vals / safe_max - 1.0
            feats[f"rise_from_low_{s}"] = rise
            feats[f"drawdown_from_high_{s}"] = dd

            prev = np.full_like(vals, np.nan)
            if D > t:
                prev[t:] = vals[:D - t]
            feats[f"dir_{s}"] = np.sign(vals - prev)

            span = safe_max / safe_min - 1.0
            feats[f"retr_ratio_{s}"] = np.where(span > _EPS,
                                                np.abs(np.minimum(dd, 0.0)) / span, np.nan)

    keys = pd.DataFrame({
        "date": np.repeat(dates, C),
        "code": np.tile(codes, D),
    })
    for name in feature_names():
        keys[name] = feats[name].reshape(-1).astype(np.float32)

    merged = base.merge(keys, on=["code", "date"], how="left", sort=False)
    return merged[["code", "date"] + feature_names()]
