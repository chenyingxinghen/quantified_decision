import pytest

from scripts.experiments.train_joint_window import training_years


def test_windows_share_endpoint_and_do_not_include_prediction_year():
    assert training_years(2024, 1) == [2023]
    assert training_years(2024, 3) == [2021, 2022, 2023]
    assert training_years(2015, 5) == list(range(2010, 2015))
    with pytest.raises(ValueError):
        training_years(2025, 3)
    with pytest.raises(ValueError):
        training_years(2024, 2)
