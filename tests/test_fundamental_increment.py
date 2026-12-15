import pyarrow.parquet as pq

from config import pipeline as cfg
from config.research import FUNDAMENTAL_COLUMNS
from core.data.research import feature_columns
from scripts.experiments.train_fundamental_increment import column_set


def test_fundamental_column_set_extends_active_49_without_duplicates():
    columns = column_set()
    assert len(columns) == 57
    assert len(set(columns)) == 57
    assert list(columns[:49]) == feature_columns()
    assert tuple(columns[49:]) == FUNDAMENTAL_COLUMNS


def test_fundamental_columns_exist_in_active_feature_cache():
    for year in (2012, 2024):
        names = pq.ParquetFile(cfg.FEATURES_DIR/f'features_{year}.parquet').schema_arrow.names
        assert all(c in names for c in FUNDAMENTAL_COLUMNS)
