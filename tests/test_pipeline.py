import numpy as np
import pandas as pd
import pytest

from src.train import FEATURES, TARGET, build_preprocessor, load_dataset
from src.predict import predict


def sample_frame(n=80):
    rng = np.random.default_rng(7)
    data = {
        "Age": rng.integers(18, 70, n),
        "Gender": rng.integers(0, 2, n),
        "AnnualIncome": rng.normal(80000, 15000, n),
        "NumberOfPurchases": rng.integers(0, 20, n),
        "ProductCategory": rng.integers(0, 5, n),
        "TimeSpentOnWebsite": rng.uniform(1, 60, n),
        "LoyaltyProgram": rng.integers(0, 2, n),
        "DiscountsAvailed": rng.integers(0, 6, n),
        "PurchaseStatus": rng.integers(0, 2, n),
    }
    return pd.DataFrame(data)


def test_load_dataset_validates_and_selects_columns(tmp_path):
    path = tmp_path / "data.csv"
    sample_frame().to_csv(path, index=False)
    loaded = load_dataset(path)
    assert list(loaded.columns) == FEATURES + [TARGET]


def test_load_dataset_missing_columns_raises(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"Age": [20], "PurchaseStatus": [1]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        load_dataset(path)


def test_preprocessor_handles_numeric_and_categorical():
    frame = sample_frame()
    transformed = build_preprocessor().fit_transform(frame[FEATURES])
    assert transformed.shape[0] == len(frame)
    assert transformed.shape[1] >= len(FEATURES)
