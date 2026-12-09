"""关键点标签 v2 自检（03 §6.1 中可离线验证的项）。

运行：
    python tests/test_keypoints.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import labels as lb  # noqa: E402
from core.labels.keypoints import (zigzag_pivots, merge_small_segments,  # noqa: E402
                                   classify_pivots, soft_labels, scale_threshold,
                                   scale_radius)
from core.features.keypoint import (build_keypoint_features, feature_names,  # noqa: E402
                                    _days_since_extreme, _rolling_ext)


def _mountain(n_up: int = 20, n_down: int = 20) -> np.ndarray:
    up = np.linspace(1.0, 2.0, n_up)
    down = np.linspace(2.0, 1.0, n_down)
    return np.concatenate([up, down[1:]])


def test_zigzag_single_peak():
    nav = _mountain()
    thr = np.full(len(nav), 0.05)
    piv = zigzag_pivots(nav, thr)
    assert len(piv) == 3, f"单峰应有 3 个枢轴，实际 {len(piv)}: {piv.tolist()}"
    assert piv[0] == 0 and piv[-1] == len(nav) - 1
    assert abs(nav[piv[1]] - 2.0) < 1e-9, "峰位应为最高点"


def test_zigzag_alternates():
    rng = np.random.default_rng(0)
    nav = np.exp(np.cumsum(rng.normal(0, 0.02, 400)))
    piv = merge_small_segments(zigzag_pivots(nav, np.full(400, 0.03)), nav)
    assert len(piv) >= 4
    v = nav[piv]
    for a, b in zip(v[:-1], v[1:]):
        assert a != b, "枢轴值不得相等"


def test_classify_future_side():
    nav = _mountain()          # 39 点：0..19 上行，19..38 下行，峰在 19
    peak = int(np.argmax(nav))
    piv = np.array([0, peak, len(nav) - 1], dtype=np.int32)
    c = classify_pivots(piv, nav)
    assert c.shape == (2, 2)
    assert c[0, 0] == 0 and c[0, 1] == lb.KEYPOINT_CLASS_CODE["U"], "谷点开启上升段 → U"
    assert c[1, 0] == peak and c[1, 1] == lb.KEYPOINT_CLASS_CODE["D"], "峰点开启下降段 → D"


def test_classify_skips_last_pivot():
    nav = _mountain()
    piv = zigzag_pivots(nav, np.full(len(nav), 0.05))
    c = classify_pivots(piv, nav)
    assert len(c) == len(piv) - 1, "最后一个枢轴不产生标签"


def test_merge_removes_small_segments():
    nav = np.array([1.0, 1.06, 1.061, 1.0, 1.2])  # 中间有个 0.1% 的伪峰
    piv = np.array([0, 1, 2, 3, 4], dtype=np.int32)
    out = merge_small_segments(piv, nav, min_amp=0.03)
    amps = [abs(nav[b] / nav[a] - 1) for a, b in zip(out[:-1], out[1:])]
    assert all(x >= 0.03 - 1e-12 for x in amps), f"仍有小段: {amps}"


def test_soft_labels_properties():
    n = 20
    centers = np.array([[10, lb.KEYPOINT_CLASS_CODE["U"]]], dtype=np.int32)
    r = 2
    y = soft_labels(n, centers, r, alpha=0.3)

    assert np.allclose(y.sum(axis=1), 1.0, atol=1e-6), "每行概率须归一"
    assert y[10, 0] == 0.0 and abs(y[10, 1] - 1.0) < 1e-6, "中心为 onehot"

    # 三角核：d=1 → 0.3*(1-1/3)=0.2；d=2 → 0.3*(1-2/3)=0.1
    assert abs(y[11, 1] - 0.2) < 1e-6
    assert abs(y[9, 1] - 0.2) < 1e-6
    assert abs(y[12, 1] - 0.1) < 1e-6
    assert y[13, 1] == 0.0, "r 之外无事件"

    # 非正例的位置 N 应接近 1
    assert y[0, 0] == 1.0


def test_soft_labels_no_cross_pivot():
    centers = np.array([[5, 1], [8, 2]], dtype=np.int32)  # 相距 3
    y = soft_labels(20, centers, r=5, alpha=0.3)
    # 扩散不得越过相邻枢轴：idx 6/7 只受 5 影响，9/10 只受 8 影响
    assert y[6, 1] > 0.0 and y[6, 2] == 0.0
    assert y[7, 2] > 0.0 and y[7, 1] == 0.0
    assert y[5, 1] > y[6, 1], "权重随距离衰减"


def test_soft_labels_positive_rate():
    """§6.1-4：软扩散后正例当量不应把 N 压到 70% 以下。"""
    rng = np.random.default_rng(1)
    nav = np.exp(np.cumsum(rng.normal(0, 0.02, 3000)))
    piv = merge_small_segments(zigzag_pivots(nav, np.full(3000, 0.03)), nav)
    centers = classify_pivots(piv, nav)
    y = soft_labels(3000, centers, r=3)
    pos = 1.0 - float(y[:, 0].mean())
    assert 0.0 < pos < 0.60, f"正例当量异常: {pos:.3f}"


def test_scale_radius():
    assert scale_radius("S") == 1
    assert scale_radius("M") == 2
    assert scale_radius("L") == 4


def test_scale_threshold_requires_k():
    close = np.full(10, 10.0)
    atr = np.full(10, 0.2)
    try:
        scale_threshold(close, atr, 0.0)
    except ValueError:
        pass
    else:
        raise AssertionError("k=0 未标定应抛错")
    thr = scale_threshold(close, atr, 2.0)
    assert np.allclose(thr, 0.04)


def test_features_are_causal():
    """截断序列重算，前段特征不得改变（严格因果）。"""
    rng = np.random.default_rng(7)
    n = 300
    nav = np.exp(np.cumsum(rng.normal(0, 0.02, n))) * 10
    df = pd.DataFrame({
        "code": "A", "date": pd.date_range("2020-01-01", periods=n, freq="B"),
        "nav": nav,
    })
    full = build_keypoint_features(df)
    cut = build_keypoint_features(df.iloc[:200].copy())
    cols = feature_names()
    a = full.iloc[:200][cols].to_numpy(dtype=float)
    b = cut[cols].to_numpy(dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    assert np.allclose(a[ok], b[ok], atol=1e-6), "特征使用了未来信息"


def test_features_shape_and_range():
    rng = np.random.default_rng(3)
    nav = np.exp(np.cumsum(rng.normal(0, 0.015, 500))) * 8
    df = pd.DataFrame({
        "code": "A", "date": pd.date_range("2020-01-01", periods=500, freq="B"),
        "nav": nav,
    })
    f = build_keypoint_features(df)
    assert len(f) == 500
    assert list(f.columns) == ["code", "date"] + feature_names()
    assert (f["age_from_low_S"].dropna() <= lb.SCALE_T["S"] - 1).all()
    assert (f["drawdown_from_high_L"].dropna() <= 1e-9).all()
    assert f["dir_S"].dropna().isin([-1.0, 0.0, 1.0]).all()


def test_no_lookahead_column_names():
    """特征名不得出现事后枢轴命名（§7 硬约束）。"""
    for c in feature_names():
        assert "pivot" not in c, f"列名 {c} 疑似引入事后枢轴"


def _naive_age(vals: np.ndarray, ext: np.ndarray, win: int) -> np.ndarray:
    """朴素参考实现：对每个 (t, c) 在窗口内从今天往回找第一个等于极值的位置。"""
    D, C = vals.shape
    ref = np.full((D, C), np.nan)
    for c in range(C):
        for t in range(D):
            e = ext[t, c]
            if not np.isfinite(e):
                continue
            lo = max(0, t - win + 1)
            for k in range(0, t - lo + 1):
                if vals[t - k, c] == e:
                    ref[t, c] = k
                    break
    got = _days_since_extreme(vals, ext, win)
    return ref, got


def test_days_since_extreme_matches_naive():
    """`_days_since_extreme` 必须等于「距窗口极值的天数」的朴素定义。

    回归点：旧实现用 `isclose(vals, rolling_ext) + maximum.accumulate`，只在「今天
    恰好是窗口极值」时为 True，链断后 `last` 永为 -1，静默把 35-42% 的行置 NaN，
    且剩下的值语义是「距最近一次创新极值」而不是「距窗口极值」。
    """
    rng = np.random.default_rng(11)
    D, C, win = 60, 6, 10
    vals = rng.normal(0, 1, (D, C))
    vals[7::7] = vals[6::6][:len(vals[7::7])]  # 制造并列极值，验证「取最近」
    vals[rng.random((D, C)) < 0.15] = np.nan  # 制造缺口

    for is_min in (True, False):
        ext = _rolling_ext(vals, win, is_min=is_min)
        ref, got = _naive_age(vals, ext, win)
        ok = np.isfinite(ref) & np.isfinite(got)
        assert ok.sum() > 0.5 * D * C, f"有效点过少: {ok.sum()}/{D * C}"
        assert (np.isfinite(ref) == np.isfinite(got)).all(), "NaN 位置不一致"
        assert np.array_equal(ref[ok], got[ok]), "取值与朴素实现不一致"
        assert got[ok].max() <= win - 1, "age 超出窗口上界"


def test_age_from_extreme_nan_rate_low():
    """修复后 `age_from_low/high` 只应在窗口不足的开头缺失，不应大段 NaN。"""
    rng = np.random.default_rng(13)
    n = 400
    nav = np.exp(np.cumsum(rng.normal(0, 0.02, n))) * 10
    df = pd.DataFrame({
        "code": "A", "date": pd.date_range("2020-01-01", periods=n, freq="B"),
        "nav": nav,
    })
    f = build_keypoint_features(df)
    for s in lb.KEYPOINT_SCALES:
        win = min(lb.SCALE_T[s], n)
        minp = max(2, int(win * 0.8))
        for col in (f"age_from_low_{s}", f"age_from_high_{s}"):
            nan_rate = float(f[col].isna().mean())
            expect = (minp - 1) / n        # 仅开头窗口有效值不足的那几行
            assert nan_rate <= expect + 0.02, (
                f"{col} NaN 率 {nan_rate:.3f} 远超预期 {expect:.3f}（旧实现为 0.35-0.42）")
    print(f"   age NaN 率: " + ", ".join(
        f"{s}={float(f[f'age_from_low_{s}'].isna().mean()):.3f}" for s in lb.KEYPOINT_SCALES))


def test_retr_ratio_identity():
    """`retr_ratio` 与 `drawdown_from_high / span` 恒等（防止口径漂移）。"""
    rng = np.random.default_rng(17)
    n = 200
    nav = np.exp(np.cumsum(rng.normal(0, 0.02, n))) * 5
    df = pd.DataFrame({
        "code": "A", "date": pd.date_range("2020-01-01", periods=n, freq="B"),
        "nav": nav,
    })
    f = build_keypoint_features(df)
    s = "M"
    span = (1 + f[f"rise_from_low_{s}"]) / (1 + f[f"drawdown_from_high_{s}"]) - 1
    want = (-f[f"drawdown_from_high_{s}"].clip(upper=0)) / span.where(span > 1e-12)
    ok = np.isfinite(want) & np.isfinite(f[f"retr_ratio_{s}"])
    assert ok.sum() > 50
    assert np.allclose(f.loc[ok, f"retr_ratio_{s}"], want[ok], atol=1e-5)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
    print(f"test_keypoints: {len(fns)} tests passed")
