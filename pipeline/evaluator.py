import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from config import settings


class ModelEvaluator:
    def evaluate(self, y_true: pd.Series, y_prob: np.ndarray, threshold: float | None = None) -> dict:
        threshold = settings.PREDICTION_THRESHOLD if threshold is None else threshold
        y_pred = (y_prob >= threshold).astype(int)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        specificity = tn / (tn + fp) if (tn + fp) else 0.0
        auc_roc = roc_auc_score(y_true, y_prob) if len(set(y_true)) > 1 else 0.0
        return {
            "auc_roc": float(auc_roc),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "specificity": float(specificity),
            "confusion_matrix": cm.tolist(),
            "threshold_used": float(threshold),
        }

    def threshold_sweep(self, y_true: pd.Series, y_prob: np.ndarray) -> pd.DataFrame:
        rows = []
        for threshold in np.linspace(0.01, 0.99, settings.ROC_CURVE_POINTS):
            metrics = self.evaluate(y_true, y_prob, float(threshold))
            rows.append(
                {
                    "threshold": float(threshold),
                    "f1": metrics["f1"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "specificity": metrics["specificity"],
                }
            )
        return pd.DataFrame(rows)

    def roc_curve_data(self, y_true: pd.Series, y_prob: np.ndarray) -> pd.DataFrame:
        fpr, tpr, thresholds = roc_curve(y_true, y_prob)
        return pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": thresholds})

    def classification_report_dict(
        self, y_true: pd.Series, y_prob: np.ndarray, threshold: float | None = None
    ) -> dict:
        threshold = settings.PREDICTION_THRESHOLD if threshold is None else threshold
        y_pred = (y_prob >= threshold).astype(int)
        return classification_report(y_true, y_pred, output_dict=True, zero_division=0)
