import logging

import pandas as pd
from sklearn.model_selection import train_test_split

from config import settings

logger = logging.getLogger(__name__)


class DataSplitter:
    def split(
        self, X: pd.DataFrame, y: pd.Series
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
        stratify_y = y if settings.STRATIFY_SPLIT and y.nunique() > 1 else None

        test_size = settings.TEST_SIZE
        val_size = settings.VAL_SIZE

        X_trainval, X_test, y_trainval, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=settings.RANDOM_STATE,
            stratify=stratify_y,
        )

        stratify_y_trainval = y_trainval if settings.STRATIFY_SPLIT and y_trainval.nunique() > 1 else None

        val_fraction_of_remaining = val_size / (1.0 - test_size)

        X_train, X_val, y_train, y_val = train_test_split(
            X_trainval, y_trainval,
            test_size=val_fraction_of_remaining,
            random_state=settings.RANDOM_STATE,
            stratify=stratify_y_trainval,
        )

        logger.info(
            "Split complete — train: %d, val: %d, test: %d",
            len(X_train), len(X_val), len(X_test),
        )
        return X_train, X_val, X_test, y_train, y_val, y_test
