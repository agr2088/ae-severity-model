import logging
from typing import Any

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from config import settings

logger = logging.getLogger(__name__)


class FAERSIngestor:
    """Online mode via openFDA API.

    Known limitations vs offline mode:
    - Cannot dedup by CASEID version (openFDA does not expose caseversion).
    - Cannot detect RI (Required Intervention) outcome (no seriousnessrequiredintervention field).
    """

    def __init__(self):
        self.session = requests.Session()
        retry = Retry(
            total=3,
            backoff_factor=1.0,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET",),
        )
        self.session.mount("https://", HTTPAdapter(max_retries=retry))
        self.session.mount("http://", HTTPAdapter(max_retries=retry))

    def fetch_cases(self, drug_name: str) -> pd.DataFrame:
        params = {
            "search": f'patient.drug.medicinalproduct:"{drug_name}"',
            "limit": settings.OPENFDA_LIMIT,
        }
        try:
            response = self.session.get(settings.OPENFDA_BASE_URL, params=params, timeout=settings.API_TIMEOUT)
            response.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(f"openFDA request failed for drug '{drug_name}': {exc}") from exc

        payload = response.json()
        results = payload.get("results", []) or []
        if not results:
            return self._empty_frame()
        rows = [self._parse_case(report, drug_name) for report in results]
        return pd.DataFrame(rows, columns=settings.RAW_COLUMNS)

    def _parse_case(self, report: dict[str, Any], drug_name: str) -> dict:
        patient = report.get("patient", {}) or {}
        drugs = patient.get("drug", []) or []
        reactions = patient.get("reaction", []) or []
        outcome_code = self._extract_outcome_code(report)
        reporter_country = report.get("primarysourcecountry") or report.get("occurcountry") or settings.UNKNOWN_COUNTRY
        event_pt = settings.DEFAULT_EVENT_PT
        if reactions:
            event_pt = reactions[0].get("reactionmeddrapt") or settings.DEFAULT_EVENT_PT

        return {
            "primaryid": report.get("primaryid", settings.DEFAULT_PRIMARY_ID),
            "drug_name": drug_name,
            "event_pt": event_pt,
            "outcome_code": outcome_code,
            "outcome_label": settings.OUTCOME_CODES.get(outcome_code, settings.OUTCOME_CODES["OT"]),
            "receive_date": report.get("receivedate", settings.DEFAULT_RECEIVE_DATE),
            "reporter_country": reporter_country,
            "serious": outcome_code in settings.SERIOUS_OUTCOMES,
            "age_years": self._extract_age_years(patient),
            "sex": self._extract_sex(patient),
            "drug_count": len(drugs),
            "reaction_count": len(reactions),
        }

    def fetch_total_count(self) -> int:
        try:
            response = self.session.get(settings.OPENFDA_BASE_URL, params={"limit": 1}, timeout=settings.API_TIMEOUT)
            response.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(f"openFDA count request failed: {exc}") from exc
        return int(response.json().get("meta", {}).get("results", {}).get("total", 0))

    def _extract_age_years(self, patient: dict[str, Any]) -> float:
        raw_age = patient.get("patientonsetage")
        raw_unit = str(patient.get("patientonsetageunit", ""))
        try:
            age = float(raw_age)
        except (TypeError, ValueError):
            return settings.AGE_FILL_VALUE
        if raw_unit in {"800", "801"}:
            return age
        if raw_unit == "802":
            return age / 12.0
        if raw_unit == "803":
            return age / 52.0
        if raw_unit == "804":
            return age / 365.0
        return settings.AGE_FILL_VALUE

    def _extract_sex(self, patient: dict[str, Any]) -> int:
        sex = str(patient.get("patientsex", ""))
        if sex == "1":
            return 1
        if sex == "2":
            return 2
        return 0

    def _extract_outcome_code(self, report: dict[str, Any]) -> str:
        # NOTE: openFDA's drug/event endpoint exposes seriousness via boolean flags
        # (seriousnessdeath, seriousnesshospitalization, etc.) but has no
        # "seriousnessrequiredintervention" field. The RI (Required Intervention)
        # outcome code is only available via OUTC_COD in FAERS quarterly files
        # (offline mode). Online mode cannot detect RI cases — they fall through
        # to "OT". This is a known limitation of the online ingestor.
        seriousness_map = {
            "seriousnessdeath": "DE",
            "seriousnesshospitalization": "HO",
            "seriousnesslifethreatening": "LT",
            "seriousnessdisabling": "DS",
            "seriousnesscongenitalanomali": "CA",
            "seriousnessother": "OT",
        }
        for field, code in seriousness_map.items():
            if str(report.get(field, "")) == "1":
                return code
        return "OT"

    def _empty_frame(self) -> pd.DataFrame:
        return pd.DataFrame(columns=settings.RAW_COLUMNS)


class FAERSOfflineIngestor:
    """
    Reads FAERS quarterly CSV files from local disk.

    Download from: https://fis.fda.gov/extensions/FPD-QDE-FAERS/FPD-QDE-FAERS.html
    Extract zip contents into settings.FAERS_CSV_DIR. Output columns match
    FAERSIngestor.fetch_cases() exactly.
    """

    OUTCOME_MAP = settings.OUTCOME_CODES
    SERIOUS = set(settings.SERIOUS_OUTCOMES)
    AGE_UNIT_MAP = {"800": 1.0, "801": 1.0, "802": 1 / 12, "803": 1 / 52, "804": 1 / 365}

    def __init__(self):
        self.csv_dir = settings.FAERS_CSV_DIR

    def _glob(self, pattern: str) -> list:
        files = list(self.csv_dir.glob(pattern))
        if not files:
            raise FileNotFoundError(
                f"No files matching {pattern} in {self.csv_dir}. "
                f"Download FAERS quarterly files from fis.fda.gov"
            )
        return sorted(files)

    def _read_all(self, pattern: str, usecols: list[str]) -> pd.DataFrame:
        frames = []
        for file_path in self._glob(pattern):
            try:
                frame = pd.read_csv(
                    file_path,
                    sep="$",
                    encoding="latin-1",
                    usecols=usecols,
                    dtype=str,
                    low_memory=False,
                )
                frames.append(frame)
            except Exception as exc:
                logger.warning("Skipping %s: %s", file_path.name, exc)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=usecols)

    def fetch_cases(self, drug_name: str | None = None) -> pd.DataFrame:
        demo = self._read_all(
            settings.FAERS_DEMO_PATTERN,
            ["primaryid", "caseid", "caseversion", "age", "age_cod", "sex", "reporter_country"],
        )
        reac = self._read_all(settings.FAERS_REAC_PATTERN, ["primaryid", "pt"])
        drug = self._read_all(settings.FAERS_DRUG_PATTERN, ["primaryid", "drugname"])
        outc = self._read_all(settings.FAERS_OUTC_PATTERN, ["primaryid", "outc_cod"])

        if "caseversion" in demo.columns:
            demo["_cv"] = pd.to_numeric(demo["caseversion"], errors="coerce").fillna(0).astype(int)
            demo = demo.sort_values("_cv").drop_duplicates("caseid", keep="last").drop(columns=["_cv"])

        if drug_name:
            mask = drug["drugname"].str.contains(drug_name, case=False, na=False)
            matching_ids = drug.loc[mask, "primaryid"].unique()
            demo = demo[demo["primaryid"].isin(matching_ids)]

        reac_first = reac.drop_duplicates("primaryid")[["primaryid", "pt"]]
        drug_count = drug.groupby("primaryid")["drugname"].count().reset_index(name="drug_count")
        reac_count = reac.groupby("primaryid")["pt"].count().reset_index(name="reaction_count")

        priority = {"DE": 0, "LT": 1, "HO": 2, "DS": 3, "CA": 4, "RI": 5, "OT": 6}
        outc["_pri"] = outc["outc_cod"].map(priority).fillna(99)
        outc_best = outc.sort_values("_pri").drop_duplicates("primaryid")[["primaryid", "outc_cod"]]

        merged = (
            demo.merge(reac_first, on="primaryid", how="left")
            .merge(drug_count, on="primaryid", how="left")
            .merge(reac_count, on="primaryid", how="left")
            .merge(outc_best, on="primaryid", how="left")
        )
        if settings.FAERS_MAX_ROWS > 0:
            merged = merged.head(settings.FAERS_MAX_ROWS)
        return self._to_standard_format(merged, drug_name or settings.DEFAULT_DRUG_NAME)

    def _to_standard_format(self, df: pd.DataFrame, drug_name: str) -> pd.DataFrame:
        out = pd.DataFrame()
        out["primaryid"] = df["primaryid"].fillna(settings.DEFAULT_PRIMARY_ID)
        out["drug_name"] = drug_name if drug_name else settings.UNKNOWN_COUNTRY
        out["event_pt"] = df["pt"].fillna(settings.DEFAULT_EVENT_PT)
        out["outcome_code"] = df["outc_cod"].fillna("OT")
        out["outcome_label"] = out["outcome_code"].map(self.OUTCOME_MAP).fillna(settings.OUTCOME_CODES["OT"])
        out["receive_date"] = settings.DEFAULT_RECEIVE_DATE
        out["reporter_country"] = df["reporter_country"].fillna(settings.UNKNOWN_COUNTRY)
        out["serious"] = out["outcome_code"].isin(self.SERIOUS)
        out["age_years"] = self._convert_age(df)
        out["sex"] = df["sex"].map({"1": 1, "2": 2}).fillna(0).astype(int)
        out["drug_count"] = pd.to_numeric(df["drug_count"], errors="coerce").fillna(1).astype(int)
        out["reaction_count"] = pd.to_numeric(df["reaction_count"], errors="coerce").fillna(1).astype(int)
        return out[settings.RAW_COLUMNS]

    def _convert_age(self, df: pd.DataFrame) -> pd.Series:
        age = pd.to_numeric(df["age"], errors="coerce")
        multiplier = df["age_cod"].astype(str).map(self.AGE_UNIT_MAP).fillna(float("nan"))
        result = age * multiplier
        return result.clip(0, settings.MAX_AGE_YEARS).fillna(settings.AGE_FILL_VALUE)


def get_ingestor():
    """Returns the correct ingestor based on INGESTOR_MODE config."""
    if settings.INGESTOR_MODE == "offline":
        return FAERSOfflineIngestor()
    return FAERSIngestor()
