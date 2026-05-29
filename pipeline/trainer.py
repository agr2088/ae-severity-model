import json
import logging
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from config import settings
from pipeline.evaluator import ModelEvaluator

logger = logging.getLogger(__name__)


class ModelTrainer:
    def __init__(self):
        self.rf_model = RandomForestClassifier(
            n_estimators=settings.RF_N_ESTIMATORS,
            max_depth=settings.RF_MAX_DEPTH,
            min_samples_leaf=settings.RF_MIN_SAMPLES_LEAF,
            class_weight=settings.RF_CLASS_WEIGHT,
            random_state=settings.RF_RANDOM_STATE,
            n_jobs=settings.RF_N_JOBS,
        )
        self.xgb_model = XGBClassifier(
            n_estimators=settings.XGB_N_ESTIMATORS,
            max_depth=settings.XGB_MAX_DEPTH,
            learning_rate=settings.XGB_LEARNING_RATE,
            subsample=settings.XGB_SUBSAMPLE,
            colsample_bytree=settings.XGB_COLSAMPLE,
            eval_metric=settings.XGB_EVAL_METRIC,
            random_state=settings.XGB_RANDOM_STATE,
            n_jobs=settings.XGB_N_JOBS,
            early_stopping_rounds=settings.XGB_EARLY_STOPPING,
        )
    def train(
        self, X_train: pd.DataFrame, X_val: pd.DataFrame, y_train: pd.Series, y_val: pd.Series
    ) -> tuple[dict, np.ndarray]:
        import mlflow

        globals()["mlflow"] = mlflow
        mlflow.set_tracking_uri(self._tracking_uri())
        mlflow.set_experiment(settings.MLFLOW_EXPERIMENT_NAME)
        self._validate_training_data(X_train, y_train)
        scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
        self.xgb_model.set_params(scale_pos_weight=scale_pos_weight)
        with mlflow.start_run():
            self._log_params(X_train, X_val, y_train, scale_pos_weight)
            rf_model = self._train_rf(X_train, y_train)
            xgb_model = self._train_xgb(X_train, y_train, X_val, y_val)
            self._save_artifacts(rf_model, xgb_model)

            y_prob = self._ensemble_predict(rf_model, xgb_model, X_val)
            metrics = ModelEvaluator().evaluate(y_val, y_prob)
            metrics["n_samples"] = int(len(X_train) + len(X_val))
            metrics["positive_rate"] = float(y_train.mean())
            self._log_metrics(metrics)
            self._log_artifacts()
            return metrics, y_prob

    def _train_rf(self, X_train, y_train) -> RandomForestClassifier:
        start = time.perf_counter()
        model = self.rf_model.fit(X_train, y_train)
        mlflow.log_metric("rf_training_seconds", time.perf_counter() - start)
        return model

    def _train_xgb(self, X_train, y_train, X_val, y_val) -> XGBClassifier:
        start = time.perf_counter()
        try:
            model = self.xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        except TypeError:
            self.xgb_model.set_params(early_stopping_rounds=None)
            model = self.xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        mlflow.log_metric("xgb_training_seconds", time.perf_counter() - start)
        return model

    def _save_artifacts(self, rf_model, xgb_model):
        settings.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(rf_model, settings.RF_MODEL_PATH)
        joblib.dump(xgb_model, settings.XGB_MODEL_PATH)
        settings.ENSEMBLE_WEIGHTS_PATH.write_text(
            json.dumps({"rf": settings.ENSEMBLE_RF_WEIGHT, "xgb": settings.ENSEMBLE_XGB_WEIGHT}, indent=2),
            encoding="utf-8",
        )

    def _ensemble_predict(self, rf_model, xgb_model, X_val: pd.DataFrame) -> np.ndarray:
        rf_prob = rf_model.predict_proba(X_val)[:, 1]
        xgb_prob = xgb_model.predict_proba(X_val)[:, 1]
        return (settings.ENSEMBLE_RF_WEIGHT * rf_prob) + (settings.ENSEMBLE_XGB_WEIGHT * xgb_prob)

    def _validate_training_data(self, X_train: pd.DataFrame, y_train: pd.Series):
        if len(X_train) < settings.MIN_TRAIN_SAMPLES:
            raise ValueError(f"Training requires at least {settings.MIN_TRAIN_SAMPLES} samples.")
        positive_rate = float(y_train.mean()) if len(y_train) else 0.0
        if positive_rate < settings.MIN_POSITIVE_RATE:
            raise ValueError(f"Positive SAE rate {positive_rate:.4f} is below {settings.MIN_POSITIVE_RATE}.")

    def _log_params(self, X_train: pd.DataFrame, X_val: pd.DataFrame, y_train: pd.Series, scale_pos_weight: float):
        params = {
            "rf_n_estimators": settings.RF_N_ESTIMATORS,
            "rf_max_depth": settings.RF_MAX_DEPTH,
            "rf_min_samples_leaf": settings.RF_MIN_SAMPLES_LEAF,
            "rf_class_weight": settings.RF_CLASS_WEIGHT,
            "xgb_n_estimators": settings.XGB_N_ESTIMATORS,
            "xgb_max_depth": settings.XGB_MAX_DEPTH,
            "xgb_learning_rate": settings.XGB_LEARNING_RATE,
            "xgb_subsample": settings.XGB_SUBSAMPLE,
            "xgb_colsample": settings.XGB_COLSAMPLE,
            "xgb_scale_pos_weight": scale_pos_weight,
            "ensemble_rf_weight": settings.ENSEMBLE_RF_WEIGHT,
            "ensemble_xgb_weight": settings.ENSEMBLE_XGB_WEIGHT,
            "prediction_threshold": settings.PREDICTION_THRESHOLD,
            "n_train": len(X_train),
            "n_val": len(X_val),
            "positive_rate_train": float(y_train.mean()),
        }
        mlflow.log_params(params)

    def _log_metrics(self, metrics: dict):
        mlflow.log_metric("val_auc_roc", metrics["auc_roc"])
        mlflow.log_metric("val_f1", metrics["f1"])
        mlflow.log_metric("val_precision", metrics["precision"])
        mlflow.log_metric("val_recall", metrics["recall"])
        mlflow.log_metric("val_specificity", metrics["specificity"])

    def _log_artifacts(self):
        for path in [
            settings.RF_MODEL_PATH,
            settings.XGB_MODEL_PATH,
            settings.ENSEMBLE_WEIGHTS_PATH,
            settings.FEATURE_COLUMNS_PATH,
        ]:
            if path.exists():
                mlflow.log_artifact(str(path))

    def _tracking_uri(self) -> str:
        uri = str(settings.MLFLOW_TRACKING_URI)
        if "://" in uri or uri in {"databricks", "databricks-uc", "uc"}:
            return uri
        return Path(uri).resolve().as_uri()
