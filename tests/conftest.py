import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sample_raw_df():
    n = 200
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "primaryid": [f"ID{i}" for i in range(n)],
            "drug_name": ["TestDrug"] * n,
            "event_pt": rng.choice(["Nausea", "Rash", "Headache", "Renal failure"], n),
            "outcome_code": rng.choice(["DE", "HO", "LT", "OT", "DS"], n, p=[0.05, 0.25, 0.10, 0.50, 0.10]),
            "outcome_label": ["Test"] * n,
            "receive_date": ["20240101"] * n,
            "reporter_country": rng.choice(["US", "DE", "GB", "IN", "FR", "JP", "Other"], n),
            "serious": rng.integers(0, 2, n).astype(bool),
            "age_years": rng.uniform(18.0, 85.0, n),
            "sex": rng.integers(0, 3, n),
            "drug_count": rng.integers(1, 10, n),
            "reaction_count": rng.integers(1, 5, n),
        }
    )


@pytest.fixture
def model_paths(tmp_path, monkeypatch):
    from config import settings

    monkeypatch.setattr(settings, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(settings, "RF_MODEL_PATH", tmp_path / "rf_model.pkl")
    monkeypatch.setattr(settings, "XGB_MODEL_PATH", tmp_path / "xgb_model.pkl")
    monkeypatch.setattr(settings, "ENSEMBLE_WEIGHTS_PATH", tmp_path / "ensemble_weights.json")
    monkeypatch.setattr(settings, "FEATURE_COLUMNS_PATH", tmp_path / "feature_columns.json")
    monkeypatch.setattr(settings, "COUNTRY_COLUMNS_PATH", tmp_path / "country_columns.json")
    monkeypatch.setattr(settings, "DRUG_COLUMNS_PATH", tmp_path / "drug_columns.json")
    monkeypatch.setattr(settings, "PT_COLUMNS_PATH", tmp_path / "pt_columns.json")
    monkeypatch.setattr(settings, "MLFLOW_TRACKING_URI", str(tmp_path / "mlruns"))
    monkeypatch.setattr(settings, "RF_N_ESTIMATORS", 10)
    monkeypatch.setattr(settings, "XGB_N_ESTIMATORS", 10)
    monkeypatch.setattr(settings, "XGB_EARLY_STOPPING", 3)
    return tmp_path


@pytest.fixture
def trained_predictor(sample_raw_df, model_paths):
    from pipeline.feature_engineer import FeatureEngineer
    from pipeline.trainer import ModelTrainer
    from sklearn.model_selection import train_test_split

    fe = FeatureEngineer()
    X, y = fe.fit_transform(sample_raw_df)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    _, _ = ModelTrainer().train(X_train, X_val, y_train, y_val)

    from pipeline.predictor import SAEPredictor

    return SAEPredictor()
