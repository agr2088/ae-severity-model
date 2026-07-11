import json

from pipeline.feature_engineer import FeatureEngineer


def test_fit_transform_saves_feature_columns(sample_raw_df, model_paths):
    X, y = FeatureEngineer().fit_transform(sample_raw_df)
    assert len(X) == len(sample_raw_df)
    assert len(y) == len(sample_raw_df)
    assert "outcome_DE" not in X.columns
    assert not any(column.startswith("drug_name_") for column in X.columns)
    assert any(column.startswith("pt_") for column in X.columns)
    assert any(column.startswith("country_") for column in X.columns)
    assert (model_paths / "feature_columns.json").exists()
    saved = json.loads((model_paths / "feature_columns.json").read_text(encoding="utf-8"))
    assert saved == list(X.columns)


def test_transform_reuses_saved_columns(sample_raw_df, model_paths):
    fe = FeatureEngineer()
    X_train, _ = fe.fit_transform(sample_raw_df)
    new_df = sample_raw_df.head(5).copy()
    new_df["reporter_country"] = "ZZ"
    X_new = FeatureEngineer().transform(new_df)
    assert list(X_new.columns) == list(X_train.columns)
    assert len(X_new) == 5
