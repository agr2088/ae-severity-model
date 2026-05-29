import pytest

from pipeline.predictor import SAEPredictor


def test_predictor_not_ready_raises(sample_raw_df, model_paths):
    with pytest.raises(RuntimeError):
        SAEPredictor().predict(sample_raw_df)


def test_predictor_scores_cases(sample_raw_df, trained_predictor):
    scored = trained_predictor.predict(sample_raw_df.head(10))
    assert "sae_probability" in scored.columns
    assert "sae_predicted" in scored.columns
    assert scored["sae_probability"].between(0, 1).all()
