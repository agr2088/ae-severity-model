import numpy as np
import pandas as pd
import pytest

from pipeline.splitter import DataSplitter


@pytest.fixture
def split_data():
    n = 200
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"feat1": rng.standard_normal(n), "feat2": rng.standard_normal(n)})
    y = pd.Series(rng.choice([0, 1], n, p=[0.7, 0.3]), name="target")
    return X, y


def test_split_produces_three_sets(split_data, monkeypatch):
    from config import settings

    monkeypatch.setattr(settings, "VAL_SIZE", 0.15)
    monkeypatch.setattr(settings, "TEST_SIZE", 0.15)
    monkeypatch.setattr(settings, "STRATIFY_SPLIT", True)
    X, y = split_data
    X_train, X_val, X_test, y_train, y_val, y_test = DataSplitter().split(X, y)
    assert len(X_train) + len(X_val) + len(X_test) == len(X)
    assert len(y_train) + len(y_val) + len(y_test) == len(y)
    assert len(X_train) > 0
    assert len(X_val) > 0
    assert len(X_test) > 0


def test_split_no_data_leakage(split_data, monkeypatch):
    from config import settings

    monkeypatch.setattr(settings, "VAL_SIZE", 0.15)
    monkeypatch.setattr(settings, "TEST_SIZE", 0.15)
    monkeypatch.setattr(settings, "STRATIFY_SPLIT", True)
    X, y = split_data
    X_train, X_val, X_test, y_train, y_val, y_test = DataSplitter().split(X, y)
    train_idx = set(X_train.index)
    val_idx = set(X_val.index)
    test_idx = set(X_test.index)
    assert train_idx.isdisjoint(val_idx)
    assert train_idx.isdisjoint(test_idx)
    assert val_idx.isdisjoint(test_idx)


def test_split_proportions_approximate(split_data, monkeypatch):
    from config import settings

    monkeypatch.setattr(settings, "VAL_SIZE", 0.15)
    monkeypatch.setattr(settings, "TEST_SIZE", 0.15)
    monkeypatch.setattr(settings, "STRATIFY_SPLIT", True)
    X, y = split_data
    X_train, X_val, X_test, y_train, y_val, y_test = DataSplitter().split(X, y)
    n = len(X)
    train_pct = len(X_train) / n
    val_pct = len(X_val) / n
    test_pct = len(X_test) / n
    assert 0.60 <= train_pct <= 0.80
    assert 0.10 <= val_pct <= 0.25
    assert 0.10 <= test_pct <= 0.25


def test_split_stratified_preserves_class_ratio(split_data, monkeypatch):
    from config import settings

    monkeypatch.setattr(settings, "VAL_SIZE", 0.15)
    monkeypatch.setattr(settings, "TEST_SIZE", 0.15)
    monkeypatch.setattr(settings, "STRATIFY_SPLIT", True)
    X, y = split_data
    X_train, X_val, X_test, y_train, y_val, y_test = DataSplitter().split(X, y)
    overall_rate = y.mean()
    assert abs(y_train.mean() - overall_rate) < 0.05
    assert abs(y_val.mean() - overall_rate) < 0.10
    assert abs(y_test.mean() - overall_rate) < 0.10


def test_no_feature_leakage_through_pipeline(sample_raw_df, model_paths, monkeypatch):
    monkeypatch.setattr("config.settings.VAL_SIZE", 0.15)
    monkeypatch.setattr("config.settings.TEST_SIZE", 0.15)
    monkeypatch.setattr("config.settings.STRATIFY_SPLIT", True)

    from pipeline.splitter import DataSplitter
    from pipeline.feature_engineer import FeatureEngineer

    raw_df = sample_raw_df.copy()
    raw_df["serious"] = 0
    raw_df.loc[raw_df["outcome_code"].isin(["DE", "LT", "HO", "DS"]), "serious"] = 1
    y = raw_df["serious"]

    splitter = DataSplitter()
    X_train_raw, X_val_raw, X_test_raw, y_train, y_val, y_test = splitter.split(raw_df, y)

    fe = FeatureEngineer()
    X_train, _ = fe.fit_transform(X_train_raw)
    X_val = fe.transform(X_val_raw)
    X_test = fe.transform(X_test_raw)

    train_idx = set(X_train.index)
    val_idx = set(X_val.index)
    test_idx = set(X_test.index)
    assert train_idx.isdisjoint(val_idx)
    assert train_idx.isdisjoint(test_idx)
    assert val_idx.isdisjoint(test_idx)

    train_only_pts = {c for c in X_train.columns if c.startswith("pt_")}
    val_only_pts = {c for c in X_val.columns if c.startswith("pt_")} - train_only_pts
    test_only_pts = {c for c in X_test.columns if c.startswith("pt_")} - train_only_pts
    assert len(val_only_pts) == 0, f"Val set has PT columns not in train: {val_only_pts}"
    assert len(test_only_pts) == 0, f"Test set has PT columns not in train: {test_only_pts}"
