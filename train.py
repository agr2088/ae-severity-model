import argparse
import logging

from audit.logger import AuditLogger
from config import settings
from pipeline.evaluator import ModelEvaluator
from pipeline.feature_engineer import FeatureEngineer
from pipeline.ingestor import get_ingestor
from pipeline.predictor import SAEPredictor
from pipeline.splitter import DataSplitter
from pipeline.trainer import ModelTrainer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


def train_for_drug(drug_name: str) -> dict:
    audit = AuditLogger(settings.TRAIN_RUN_LABEL)
    audit.log_step("fetching", "started", {"drug_name": drug_name})
    raw_df = get_ingestor().fetch_cases(drug_name)
    if raw_df.empty:
        raise ValueError(f"No FAERS cases returned for {drug_name}.")
    audit.log_step("fetching", "success", {"n_cases": len(raw_df)})

    y = raw_df["outcome_code"].isin(settings.SERIOUS_OUTCOMES).astype(int)
    X_train_raw, X_val_raw, X_test_raw, y_train, y_val, y_test = DataSplitter().split(raw_df, y)

    fe = FeatureEngineer()
    X_train, _ = fe.fit_transform(X_train_raw)
    X_val = fe.transform(X_val_raw)
    X_test = fe.transform(X_test_raw)

    val_metrics, _, _ = ModelTrainer().train(X_train, X_val, y_train, y_val)

    predictor = SAEPredictor()
    test_probs = predictor.predict_proba_ensemble(X_test)
    test_metrics = ModelEvaluator().evaluate(y_test, test_probs)

    metrics = {**test_metrics}
    metrics["n_samples"] = int(len(raw_df))
    metrics["positive_rate"] = float(y.mean())
    audit.log_training_result(drug_name, metrics)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=settings.APP_NAME)
    parser.add_argument("--drug", default=settings.DEFAULT_DRUG)
    args = parser.parse_args()
    metrics = train_for_drug(args.drug)
    print(f"Training complete. AUC-ROC: {metrics['auc_roc']:.3f}, F1: {metrics['f1']:.3f}")


if __name__ == "__main__":
    main()
