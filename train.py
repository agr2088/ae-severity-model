import argparse
import logging

from sklearn.model_selection import train_test_split

from audit.logger import AuditLogger
from config import settings
from pipeline.feature_engineer import FeatureEngineer
from pipeline.ingestor import get_ingestor
from pipeline.trainer import ModelTrainer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


def train_for_drug(drug_name: str) -> dict:
    audit = AuditLogger(settings.TRAIN_RUN_LABEL)
    audit.log_step("fetching", "started", {"drug_name": drug_name})
    raw_df = get_ingestor().fetch_cases(drug_name)
    if raw_df.empty:
        raise ValueError(f"No FAERS cases returned for {drug_name}.")
    audit.log_step("fetching", "success", {"n_cases": len(raw_df)})

    X, y = FeatureEngineer().fit_transform(raw_df)
    stratify = y if settings.STRATIFY_SPLIT and y.nunique() > 1 else None
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=settings.TEST_SIZE,
        random_state=settings.RANDOM_STATE,
        stratify=stratify,
    )
    metrics, _ = ModelTrainer().train(X_train, X_val, y_train, y_val)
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
