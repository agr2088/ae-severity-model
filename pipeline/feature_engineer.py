import json
import logging

import pandas as pd

from config import settings

logger = logging.getLogger(__name__)


class FeatureEngineer:
    def __init__(self):
        self.top_countries: list[str] = []
        self.top_drugs: list[str] = []
        self.top_pts: list[str] = []

    def fit_transform(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        self.top_countries = self._compute_top_countries(df)
        self.top_drugs = self._compute_top_values(df, "drug_name", settings.DRUG_TOP_N)
        self.top_pts = self._compute_top_values(df, "event_pt", settings.PT_TOP_N)
        X = self._build_features(df)
        y = self._make_target(df)
        settings.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        settings.FEATURE_COLUMNS_PATH.write_text(json.dumps(list(X.columns), indent=2), encoding="utf-8")
        settings.COUNTRY_COLUMNS_PATH.write_text(json.dumps(self.top_countries, indent=2), encoding="utf-8")
        settings.DRUG_COLUMNS_PATH.write_text(json.dumps(self.top_drugs, indent=2), encoding="utf-8")
        settings.PT_COLUMNS_PATH.write_text(json.dumps(self.top_pts, indent=2), encoding="utf-8")
        return X, y

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        required_paths = [
            settings.FEATURE_COLUMNS_PATH,
            settings.COUNTRY_COLUMNS_PATH,
            settings.DRUG_COLUMNS_PATH,
            settings.PT_COLUMNS_PATH,
        ]
        if not all(path.exists() for path in required_paths):
            raise RuntimeError("Feature metadata not found. Run training before inference.")
        saved_cols = json.loads(settings.FEATURE_COLUMNS_PATH.read_text(encoding="utf-8"))
        self.top_countries = json.loads(settings.COUNTRY_COLUMNS_PATH.read_text(encoding="utf-8"))
        self.top_drugs = json.loads(settings.DRUG_COLUMNS_PATH.read_text(encoding="utf-8"))
        self.top_pts = json.loads(settings.PT_COLUMNS_PATH.read_text(encoding="utf-8"))
        X = self._build_features(df)
        return X.reindex(columns=saved_cols, fill_value=0)

    def _engineer_age(self, df: pd.DataFrame) -> pd.Series:
        return (
            pd.to_numeric(df.get("age_years"), errors="coerce")
            .clip(lower=0, upper=settings.MAX_AGE_YEARS)
            .fillna(settings.AGE_FILL_VALUE)
            .astype(float)
        )

    def _engineer_sex(self, df: pd.DataFrame) -> pd.Series:
        return pd.to_numeric(df.get("sex"), errors="coerce").fillna(0).astype(int)

    def _engineer_drug_count(self, df: pd.DataFrame) -> pd.Series:
        return (
            pd.to_numeric(df.get("drug_count"), errors="coerce")
            .fillna(1)
            .clip(lower=1, upper=settings.MAX_DRUG_COUNT)
            .astype(int)
        )

    def _engineer_reaction_count(self, df: pd.DataFrame) -> pd.Series:
        return (
            pd.to_numeric(df.get("reaction_count"), errors="coerce")
            .fillna(1)
            .clip(lower=1, upper=settings.MAX_REACTION_COUNT)
            .astype(int)
        )

    def _engineer_country(self, df: pd.DataFrame) -> pd.DataFrame:
        countries = df.get("reporter_country", pd.Series(dtype=str)).fillna(settings.UNKNOWN_COUNTRY).astype(str)
        mapped = countries.where(countries.isin(self.top_countries), settings.COUNTRY_OTHER)
        dummies = pd.get_dummies(mapped, prefix=settings.COUNTRY_PREFIX, dtype=int)
        expected = [f"{settings.COUNTRY_PREFIX}_{country}" for country in self.top_countries + [settings.COUNTRY_OTHER]]
        return dummies.reindex(columns=expected, fill_value=0)

    def _engineer_drug_name(self, df: pd.DataFrame) -> pd.DataFrame:
        """Top-N most frequent drug names as one-hot columns."""
        return self._engineer_top_category(df, "drug_name", self.top_drugs, settings.DRUG_PREFIX)

    def _engineer_event_pt(self, df: pd.DataFrame) -> pd.DataFrame:
        """Top-N most frequent MedDRA PTs as one-hot columns."""
        return self._engineer_top_category(df, "event_pt", self.top_pts, settings.PT_PREFIX)

    def _engineer_outcome_subfeatures(self, df: pd.DataFrame) -> pd.DataFrame:
        """LEAKAGE GUARD: Do NOT call from _build_features(). outcome_code IS the label source."""
        outcomes = df.get("outcome_code", pd.Series(dtype=str)).fillna("OT").astype(str)
        outcomes = outcomes.where(outcomes.isin(settings.OUTCOME_FEATURE_CODES), "OT")
        dummies = pd.get_dummies(outcomes, prefix=settings.OUTCOME_PREFIX, dtype=int)
        expected = [f"{settings.OUTCOME_PREFIX}_{code}" for code in settings.OUTCOME_FEATURE_CODES]
        return dummies.reindex(columns=expected, fill_value=0)

    def _make_target(self, df: pd.DataFrame) -> pd.Series:
        return df.get("outcome_code", pd.Series(dtype=str)).isin(settings.SERIOUS_OUTCOMES).astype(int)

    def _build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        base = pd.DataFrame(
            {
                "age_years": self._engineer_age(df),
                "sex": self._engineer_sex(df),
                "drug_count": self._engineer_drug_count(df),
                "reaction_count": self._engineer_reaction_count(df),
            }
        )
        return pd.concat(
            [base, self._engineer_drug_name(df), self._engineer_event_pt(df), self._engineer_country(df)],
            axis=1,
        )

    def _compute_top_countries(self, df: pd.DataFrame) -> list[str]:
        countries = df.get("reporter_country", pd.Series(dtype=str)).fillna(settings.UNKNOWN_COUNTRY).astype(str)
        countries = countries[countries != settings.COUNTRY_OTHER]
        return countries.value_counts().head(settings.COUNTRY_TOP_N).index.tolist()

    def _compute_top_values(self, df: pd.DataFrame, column: str, limit: int) -> list[str]:
        values = df.get(column, pd.Series(dtype=str)).fillna(settings.UNKNOWN_COUNTRY).astype(str)
        values = values[values != settings.COUNTRY_OTHER]
        return values.value_counts().head(limit).index.tolist()

    def _engineer_top_category(self, df: pd.DataFrame, column: str, top_values: list[str], prefix: str) -> pd.DataFrame:
        values = df.get(column, pd.Series(dtype=str)).fillna(settings.UNKNOWN_COUNTRY).astype(str)
        mapped = values.where(values.isin(top_values), settings.COUNTRY_OTHER)
        dummies = pd.get_dummies(mapped, prefix=prefix, dtype=int)
        expected = [f"{prefix}_{value}" for value in top_values + [settings.COUNTRY_OTHER]]
        return dummies.reindex(columns=expected, fill_value=0)
