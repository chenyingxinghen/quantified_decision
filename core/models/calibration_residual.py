"""Train-only monotone rank calibration; frozen residual score composition."""
import numpy as np
from sklearn.isotonic import IsotonicRegression

STRENGTHS = (0., .125, .5, 1.)
EPSILON = 1e-8


def fit_calibration(percentile, target, bins=20):
    p, y = np.asarray(percentile, dtype=float), np.asarray(target, dtype=float)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('invalid percentile')
    keep = np.isfinite(y)
    b = np.minimum((p[keep] * bins).astype(int), bins-1)
    counts = np.bincount(b, minlength=bins)
    means = np.divide(np.bincount(b, weights=y[keep], minlength=bins), counts,
                      out=np.zeros(bins), where=counts > 0)
    centers = (np.arange(bins)+.5)/bins
    used = counts > 0
    if not used.any():
        raise ValueError('no mature calibration labels')
    iso = IsotonicRegression(increasing=True, out_of_bounds='clip')
    fitted = iso.fit_transform(centers[used], means[used], sample_weight=counts[used])
    return dict(edges=np.linspace(0, 1, bins+1).tolist(), centers=centers[used].tolist(),
                counts=counts.tolist(), means=means.tolist(), isotonic=fitted.tolist(), epsilon=EPSILON)


def calibrated_score(percentile, calibration):
    p = np.asarray(percentile, dtype=float)
    return np.interp(p, calibration['centers'], calibration['isotonic']) + calibration['epsilon']*p


def compose(native, percentile, residual, calibration, strength):
    if strength not in STRENGTHS:
        raise ValueError('unregistered strength')
    if strength == 0:
        return np.asarray(native, dtype=float)
    return calibrated_score(percentile, calibration) + strength*np.asarray(residual)


def choose(metrics):
    means = {s: np.mean([v['net_return'] for v in metrics[str(s)].values()]) for s in STRENGTHS}
    if not np.isfinite(list(means.values())).all():
        raise ValueError('invalid account metric')
    return max(STRENGTHS, key=lambda s: (means[s], -s))
