import pytest
from sklearn.model_selection import train_test_split

from pipeline.feature_engineer import FeatureEngineer
from pipeline.trainer import ModelTrainer


def test_trainer_saves_artifacts(sample_raw_df, model_paths):
    X, y = FeatureEngineer().fit_transform(sample_raw_df)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    metrics, y_prob, sweep_results = ModelTrainer().train(X_train, X_val, y_train, y_val)
    assert "auc_roc" in metrics
    assert len(y_prob) == len(X_val)
    assert all(0 <= probability <= 1 for probability in y_prob)
    assert isinstance(sweep_results, list)
    assert len(sweep_results) > 0
    assert "rf_weight" in sweep_results[0]
    assert (model_paths / "rf_model.pkl").exists()
    assert (model_paths / "xgb_model.pkl").exists()
    assert (model_paths / "ensemble_weights.json").exists()


def test_trainer_refuses_small_data(sample_raw_df, model_paths):
    X, y = FeatureEngineer().fit_transform(sample_raw_df.head(10))
    with pytest.raises(ValueError):
        ModelTrainer().train(X, X, y, y)


def test_trainer_refuses_low_positive_rate(sample_raw_df, model_paths):
    sample_raw_df = sample_raw_df.copy()
    sample_raw_df["outcome_code"] = "OT"
    X, y = FeatureEngineer().fit_transform(sample_raw_df)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    with pytest.raises(ValueError, match="Positive SAE rate"):
        ModelTrainer().train(X_train, X_val, y_train, y_val)
