import numpy as np
import pandas as pd

from pipeline.evaluator import ModelEvaluator


def test_evaluate_returns_expected_metrics():
    y_true = pd.Series([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.4, 0.6, 0.9])
    metrics = ModelEvaluator().evaluate(y_true, y_prob, threshold=0.5)
    assert metrics["auc_roc"] == 1.0
    assert metrics["confusion_matrix"] == [[2, 0], [0, 2]]


def test_threshold_sweep_shape():
    y_true = pd.Series([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.4, 0.6, 0.9])
    sweep = ModelEvaluator().threshold_sweep(y_true, y_prob)
    assert {"threshold", "f1", "precision", "recall", "specificity"}.issubset(sweep.columns)
