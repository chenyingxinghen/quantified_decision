import numpy as np
import pandas as pd

from scripts.eval.evaluate_temporal_joint import path_metrics


def test_linear_path_is_not_independent_shape_prediction():
    universe = pd.DataFrame({'date': ['2020-01-02']*60, 'code': [f'{i:06}' for i in range(60)]})
    end = np.linspace(-.1, .1, 60)[:, None]
    truth = end * (np.arange(1, 11)/10)
    metrics = path_metrics(universe, truth.copy(), truth, np.zeros((1, 10)), np.zeros((1, 10)))
    assert metrics[metrics.kind.eq('stock')].ic.min() > .999
    shape = metrics[metrics.kind.eq('shape')].iloc[0]
    assert shape.mae == 0 and shape.zero_mae == 0
    assert np.isnan(shape.ic)
    assert len(metrics[metrics.kind.eq('market')]) == 10
