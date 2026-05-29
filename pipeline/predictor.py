import json
import logging

import joblib
import numpy as np
import pandas as pd

from config import settings
from pipeline.feature_engineer import FeatureEngineer

logger = logging.getLogger(__name__)


class SAEPredictor:
    def __init__(self):
        self.rf_model = None
        self.xgb_model = None
        self._weights = None
        self.feature_engineer = FeatureEngineer()

    def predict(self, df: pd.DataFrame, threshold: float | None = None) -> pd.DataFrame:
        if not self.is_ready():
            raise RuntimeError("Model not trained yet. Run train.py first.")
        threshold = threshold if threshold is not None else settings.PREDICTION_THRESHOLD
        X = self.feature_engineer.transform(df)
        probabilities = self.predict_proba_ensemble(X)
        result = df.copy()
        result["sae_probability"] = probabilities
        result["sae_predicted"] = (probabilities >= threshold).astype(int)
        result["threshold_used"] = threshold
        return result

    def predict_proba_ensemble(self, X: pd.DataFrame) -> np.ndarray:
        if self.rf_model is None or self.xgb_model is None:
            self._load_models()
        if self._weights is None:
            self._weights = json.loads(settings.ENSEMBLE_WEIGHTS_PATH.read_text(encoding="utf-8"))
        weights = self._weights
        rf_prob = self.rf_model.predict_proba(X)[:, 1]
        xgb_prob = self.xgb_model.predict_proba(X)[:, 1]
        return (weights["rf"] * rf_prob) + (weights["xgb"] * xgb_prob)

    def reload_weights(self):
        """Call this after retraining to pick up new ensemble weights."""
        self._weights = None
        self.rf_model = None
        self.xgb_model = None

    def is_ready(self) -> bool:
        return all(
            path.exists()
            for path in [
                settings.RF_MODEL_PATH,
                settings.XGB_MODEL_PATH,
                settings.ENSEMBLE_WEIGHTS_PATH,
                settings.FEATURE_COLUMNS_PATH,
                settings.COUNTRY_COLUMNS_PATH,
                settings.DRUG_COLUMNS_PATH,
                settings.PT_COLUMNS_PATH,
            ]
        )

    def _load_models(self):
        self.rf_model = joblib.load(settings.RF_MODEL_PATH)
        self.xgb_model = joblib.load(settings.XGB_MODEL_PATH)
