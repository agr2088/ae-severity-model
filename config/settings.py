import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

OPENFDA_BASE_URL = os.getenv("OPENFDA_BASE_URL", "https://api.fda.gov/drug/event.json")
OPENFDA_LIMIT = int(os.getenv("OPENFDA_LIMIT", "500"))
API_TIMEOUT = int(os.getenv("API_TIMEOUT", "10"))
INGESTOR_MODE = os.getenv("INGESTOR_MODE", "online")
FAERS_CSV_DIR = Path(os.getenv("FAERS_CSV_DIR", "data/faers_csv"))
FAERS_DEMO_PATTERN = os.getenv("FAERS_DEMO_PATTERN", "DEMO*.txt")
FAERS_REAC_PATTERN = os.getenv("FAERS_REAC_PATTERN", "REAC*.txt")
FAERS_DRUG_PATTERN = os.getenv("FAERS_DRUG_PATTERN", "DRUG*.txt")
FAERS_OUTC_PATTERN = os.getenv("FAERS_OUTC_PATTERN", "OUTC*.txt")
FAERS_MAX_ROWS = int(os.getenv("FAERS_MAX_ROWS", "0"))

OUTCOME_CODES = {
    "DE": "Death",
    "HO": "Hospitalisation",
    "LT": "Life-threatening",
    "DS": "Disability",
    "CA": "Congenital anomaly",
    "RI": "Required intervention",
    "OT": "Other serious/important medical event",
}
SERIOUS_OUTCOMES = ["DE", "HO", "LT", "DS", "CA"]
OUTCOME_FEATURE_CODES = ["DE", "HO", "LT", "DS", "CA", "OT"]

RAW_COLUMNS = [
    "primaryid",
    "drug_name",
    "event_pt",
    "outcome_code",
    "outcome_label",
    "receive_date",
    "reporter_country",
    "serious",
    "age_years",
    "sex",
    "drug_count",
    "reaction_count",
]
BASE_FEATURE_COLUMNS = ["age_years", "sex", "drug_count", "reaction_count"]
COUNTRY_PREFIX = "country"
OUTCOME_PREFIX = "outcome"
DRUG_PREFIX = "drug"
PT_PREFIX = "pt"
COUNTRY_OTHER = "Other"
UNKNOWN_COUNTRY = "Unknown"
DEFAULT_EVENT_PT = "Unknown"
DEFAULT_RECEIVE_DATE = ""
DEFAULT_PRIMARY_ID = ""
DEFAULT_DRUG_NAME = ""

AGE_FILL_VALUE = float(os.getenv("AGE_FILL_VALUE", "-1.0"))
MAX_AGE_YEARS = float(os.getenv("MAX_AGE_YEARS", "120.0"))
MAX_DRUG_COUNT = int(os.getenv("MAX_DRUG_COUNT", "50"))
MAX_REACTION_COUNT = int(os.getenv("MAX_REACTION_COUNT", "30"))
COUNTRY_TOP_N = int(os.getenv("COUNTRY_TOP_N", "10"))
DRUG_TOP_N = int(os.getenv("DRUG_TOP_N", "20"))
PT_TOP_N = int(os.getenv("PT_TOP_N", "30"))

RF_N_ESTIMATORS = int(os.getenv("RF_N_ESTIMATORS", "300"))
RF_MAX_DEPTH_RAW = os.getenv("RF_MAX_DEPTH", "")
RF_MAX_DEPTH = int(RF_MAX_DEPTH_RAW) if RF_MAX_DEPTH_RAW else None
RF_MIN_SAMPLES_LEAF = int(os.getenv("RF_MIN_SAMPLES_LEAF", "2"))
RF_CLASS_WEIGHT = os.getenv("RF_CLASS_WEIGHT", "balanced")
RF_RANDOM_STATE = int(os.getenv("RF_RANDOM_STATE", "42"))
RF_N_JOBS = int(os.getenv("RF_N_JOBS", "-1"))

XGB_N_ESTIMATORS = int(os.getenv("XGB_N_ESTIMATORS", "300"))
XGB_MAX_DEPTH = int(os.getenv("XGB_MAX_DEPTH", "6"))
XGB_LEARNING_RATE = float(os.getenv("XGB_LEARNING_RATE", "0.05"))
XGB_SUBSAMPLE = float(os.getenv("XGB_SUBSAMPLE", "0.8"))
XGB_COLSAMPLE = float(os.getenv("XGB_COLSAMPLE", "0.8"))
XGB_RANDOM_STATE = int(os.getenv("XGB_RANDOM_STATE", "42"))
XGB_EVAL_METRIC = os.getenv("XGB_EVAL_METRIC", "logloss")
XGB_EARLY_STOPPING = int(os.getenv("XGB_EARLY_STOPPING", "20"))
XGB_N_JOBS = int(os.getenv("XGB_N_JOBS", "-1"))

ENSEMBLE_RF_WEIGHT = float(os.getenv("ENSEMBLE_RF_WEIGHT", "0.45"))
ENSEMBLE_XGB_WEIGHT = float(os.getenv("ENSEMBLE_XGB_WEIGHT", "0.55"))

TEST_SIZE = float(os.getenv("TEST_SIZE", "0.2"))
STRATIFY_SPLIT = os.getenv("STRATIFY_SPLIT", "true").lower() == "true"
RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))
PREDICTION_THRESHOLD = float(os.getenv("PREDICTION_THRESHOLD", "0.35"))

MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "ae-severity-prediction")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "mlruns")

MODELS_DIR = Path(os.getenv("MODELS_DIR", "models"))
RF_MODEL_PATH = MODELS_DIR / "rf_model.pkl"
XGB_MODEL_PATH = MODELS_DIR / "xgb_model.pkl"
ENSEMBLE_WEIGHTS_PATH = MODELS_DIR / "ensemble_weights.json"
FEATURE_COLUMNS_PATH = MODELS_DIR / "feature_columns.json"
COUNTRY_COLUMNS_PATH = MODELS_DIR / "country_columns.json"
DRUG_COLUMNS_PATH = MODELS_DIR / "drug_columns.json"
PT_COLUMNS_PATH = MODELS_DIR / "pt_columns.json"
AUDIT_LOG_PATH = Path(os.getenv("AUDIT_LOG_PATH", "audit/ae_severity_log.jsonl"))
RUNS_LOG_PATH = Path(os.getenv("RUNS_LOG_PATH", "audit/runs_log.jsonl"))
AUDIT_MAX_LINES = int(os.getenv("AUDIT_MAX_LINES", "5000"))

ROC_CURVE_POINTS = int(os.getenv("ROC_CURVE_POINTS", "100"))
MIN_TRAIN_SAMPLES = int(os.getenv("MIN_TRAIN_SAMPLES", "50"))
MIN_POSITIVE_RATE = float(os.getenv("MIN_POSITIVE_RATE", "0.01"))

APP_PAGE_TITLE = "AE Severity Prediction"
APP_NAME = "AE Severity Prediction Model"
APP_SUBTITLE = "Drug Safety Risk Stratification"
EXAMPLE_DRUGS = ["ibuprofen", "metformin", "atorvastatin", "amoxicillin"]
COLOR_PRIMARY = "#2563EB"
COLOR_DANGER = "#EF4444"
COLOR_SUCCESS = "#22C55E"
COLOR_CARD = "#FFFFFF"
COLOR_BORDER = "#D1D5DB"
COLOR_TEXT = "#111827"
COLOR_MUTED = "#6B7280"
COLOR_SIDEBAR = "#F8FAFC"

TRAIN_TAB_LABEL = "Train Model"
PREDICT_TAB_LABEL = "Predict"
AUDIT_TAB_LABEL = "Audit Trail"
DRUG_INPUT_LABEL = "Drug name"
FETCH_TRAIN_BUTTON = "Fetch & Train"
SCORE_BUTTON = "Score Cases"
DOWNLOAD_SCORED_LABEL = "Download scored cases"
DOWNLOAD_AUDIT_LABEL = "Download audit log"
MODEL_READY_LABEL = "Ready"
MODEL_NOT_READY_LABEL = "Not trained"
CSV_MIME_TYPE = "text/csv"
JSONL_MIME_TYPE = "application/jsonl"
SCORED_CASES_FILENAME = "scored_cases.csv"
AUDIT_LOG_FILENAME = "ae_severity_log.jsonl"
TRAIN_RUN_LABEL = "training"
PREDICT_RUN_LABEL = "prediction"
DEFAULT_DRUG = "ibuprofen"
