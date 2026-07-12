import hashlib
import json
import logging
import time
import uuid
from datetime import datetime, timezone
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
        self,
        X_train: pd.DataFrame,
        X_val: pd.DataFrame,
        y_train: pd.Series,
        y_val: pd.Series,
    ) -> tuple[dict, np.ndarray]:
        self._validate_training_data(X_train, y_train)
        run_id = str(uuid.uuid4())
        scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
        self.xgb_model.set_params(scale_pos_weight=scale_pos_weight)

        params = {
            "run_id": run_id,
            "rf_n_estimators": settings.RF_N_ESTIMATORS,
            "rf_max_depth": settings.RF_MAX_DEPTH,
            "rf_min_samples_leaf": settings.RF_MIN_SAMPLES_LEAF,
            "rf_class_weight": settings.RF_CLASS_WEIGHT,
            "xgb_n_estimators": settings.XGB_N_ESTIMATORS,
            "xgb_max_depth": settings.XGB_MAX_DEPTH,
            "xgb_learning_rate": settings.XGB_LEARNING_RATE,
            "xgb_subsample": settings.XGB_SUBSAMPLE,
            "xgb_colsample": settings.XGB_COLSAMPLE,
            "xgb_scale_pos_weight": float(scale_pos_weight),
            "prediction_threshold": settings.PREDICTION_THRESHOLD,
            "n_train": len(X_train),
            "n_val": len(X_val),
            "positive_rate_train": float(y_train.mean()),
            "positive_rate_val": float(y_val.mean()),
            "train_data_hash": self._hash_dataframe(X_train),
        }

        rf_start = time.perf_counter()
        rf_model = self._train_rf(X_train, y_train)
        params["rf_training_seconds"] = round(time.perf_counter() - rf_start, 3)

        xgb_start = time.perf_counter()
        xgb_model = self._train_xgb(X_train, y_train, X_val, y_val)
        params["xgb_training_seconds"] = round(time.perf_counter() - xgb_start, 3)

        best_rf_weight, best_xgb_weight, sweep_results = self._sweep_ensemble_weights(
            rf_model, xgb_model, X_val, y_val,
        )
        params["ensemble_rf_weight"] = best_rf_weight
        params["ensemble_xgb_weight"] = best_xgb_weight

        self._save_artifacts(rf_model, xgb_model, best_rf_weight, best_xgb_weight)

        y_prob = self._ensemble_predict(rf_model, xgb_model, X_val, best_rf_weight, best_xgb_weight)
        metrics = ModelEvaluator().evaluate(y_val, y_prob)
        metrics["n_samples"] = int(len(X_train) + len(X_val))
        metrics["positive_rate"] = float(y_train.mean())

        self._save_run(params, metrics, sweep_results)
        return metrics, y_prob, sweep_results

    def _train_rf(self, X_train, y_train) -> RandomForestClassifier:
        return self.rf_model.fit(X_train, y_train)

    def _train_xgb(self, X_train, y_train, X_val, y_val) -> XGBClassifier:
        try:
            model = self.xgb_model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )
        except TypeError:
            self.xgb_model.set_params(early_stopping_rounds=None)
            model = self.xgb_model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )
        return model

    def _ensemble_predict(self, rf_model, xgb_model, X_val: pd.DataFrame, rf_weight: float = 0.5, xgb_weight: float = 0.5) -> np.ndarray:
        rf_prob = rf_model.predict_proba(X_val)[:, 1]
        xgb_prob = xgb_model.predict_proba(X_val)[:, 1]
        return (rf_weight * rf_prob) + (xgb_weight * xgb_prob)

    def _sweep_ensemble_weights(
        self, rf_model, xgb_model, X_val: pd.DataFrame, y_val: pd.Series,
    ) -> tuple[float, float, list[dict]]:
        evaluator = ModelEvaluator()
        rf_probs = rf_model.predict_proba(X_val)[:, 1]
        xgb_probs = xgb_model.predict_proba(X_val)[:, 1]
        step = settings.ENSEMBLE_WEIGHT_SWEEP_STEP
        rf_weight = 0.0
        best_f1 = -1.0
        best_rf = 0.5
        best_xgb = 0.5
        sweep_results = []
        while rf_weight <= 1.0 + 1e-9:
            xgb_weight = round(1.0 - rf_weight, 4)
            if xgb_weight < 0:
                break
            y_prob = (rf_weight * rf_probs) + (xgb_weight * xgb_probs)
            metrics = evaluator.evaluate(y_val, y_prob)
            entry = {"rf_weight": round(rf_weight, 4), "xgb_weight": round(xgb_weight, 4), "f1": metrics["f1"]}
            sweep_results.append(entry)
            if metrics["f1"] > best_f1:
                best_f1 = metrics["f1"]
                best_rf = round(rf_weight, 4)
                best_xgb = round(xgb_weight, 4)
            rf_weight = round(rf_weight + step, 4)
        logger.info(
            "Weight sweep: best RF=%.2f XGB=%.2f (F1=%.4f) from %d candidates",
            best_rf, best_xgb, best_f1, len(sweep_results),
        )
        return best_rf, best_xgb, sweep_results

    def _save_artifacts(self, rf_model, xgb_model, rf_weight: float, xgb_weight: float):
        settings.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(rf_model, settings.RF_MODEL_PATH)
        joblib.dump(xgb_model, settings.XGB_MODEL_PATH)
        settings.ENSEMBLE_WEIGHTS_PATH.write_text(
            json.dumps(
                {"rf": rf_weight, "xgb": xgb_weight},
                indent=2,
            ),
            encoding="utf-8",
        )

    def _save_run(self, params: dict, metrics: dict, sweep_results: list[dict] | None = None):
        path = settings.RUNS_LOG_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "params": params,
            "metrics": {k: v for k, v in metrics.items() if k != "confusion_matrix"},
        }
        if sweep_results is not None:
            entry["sweep_results"] = sweep_results
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, default=str) + "\n")

    def _validate_training_data(self, X_train: pd.DataFrame, y_train: pd.Series):
        n_samples = len(X_train)
        positive_rate = float(y_train.mean()) if len(y_train) else 0.0
        if n_samples < settings.MIN_TRAIN_SAMPLES:
            logger.warning(
                "Guardrail: train samples %d < MIN_TRAIN_SAMPLES %d (positive_rate=%.4f)",
                n_samples, settings.MIN_TRAIN_SAMPLES, positive_rate,
            )
            raise ValueError(
                f"Training requires at least {settings.MIN_TRAIN_SAMPLES} samples."
            )
        if positive_rate < settings.MIN_POSITIVE_RATE:
            logger.warning(
                "Guardrail: positive_rate %.4f < MIN_POSITIVE_RATE %.4f (n_samples=%d)",
                positive_rate, settings.MIN_POSITIVE_RATE, n_samples,
            )
            raise ValueError(
                f"Positive SAE rate {positive_rate:.4f} is below {settings.MIN_POSITIVE_RATE}."
            )

    @staticmethod
    def _hash_dataframe(df: pd.DataFrame) -> str:
        raw = pd.util.hash_pandas_object(df).values.tobytes()
        return hashlib.sha256(raw).hexdigest()
