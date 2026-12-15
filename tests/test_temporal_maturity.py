import pandas as pd

from scripts.experiments.train_temporal_maturity import split_boundary


def test_validation_year_starts_after_training_and_purge():
    cal = pd.Index(pd.bdate_range('2022-12-01', '2023-01-20').strftime('%Y-%m-%d'))
    signal, label = split_boundary(cal, 2023)
    first = cal.searchsorted('2023-01-01')
    assert signal < label < cal[first]
    assert len(cal[(cal > signal) & (cal < cal[first])]) == 7
