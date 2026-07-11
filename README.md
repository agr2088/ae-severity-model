# AE Severity Prediction Model

AE Severity Prediction Model is a standalone pharmacovigilance ML system that predicts whether a FAERS adverse event report is likely to be a Serious Adverse Event. It trains a weighted Random Forest and XGBoost ensemble on openFDA FAERS data in online mode or local FAERS quarterly CSV extracts in offline mode.

## Architecture

The pipeline is `Ingestor -> FeatureEngineer -> ModelTrainer -> SAEPredictor -> Streamlit Dashboard`. The project is config-driven through `config/settings.py`, supports online and offline ingestion, and writes a hash-chained JSONL audit trail (audit-trail-inspired, not Part 11-compliant) for training and prediction runs.

## Project Structure

```text
ae-severity-model/
├── app.py                    <- Streamlit dashboard
├── train.py                  <- CLI training script
├── config/settings.py        <- All config read from .env
├── pipeline/
│   ├── ingestor.py           <- FAERS API + offline CSV reader
│   ├── splitter.py            <- Stratified 3-way train/val/test split
│   ├── feature_engineer.py   <- Feature extraction + encoding
│   ├── trainer.py            <- RF + XGB ensemble training + weight sweep
│   ├── evaluator.py          <- Metrics, ROC, threshold sweep
│   └── predictor.py          <- Inference + probability scoring
├── audit/logger.py           <- Hash-chained JSONL audit trail (audit-trail-inspired)
├── models/                   <- Saved model artifacts, git-ignored
├── data/faers_csv/           <- Offline FAERS CSVs, git-ignored
└── tests/                    <- pytest test suite
```

## Quick Start

### 1. Install

```bash
pip install -r requirements.txt
```

### 2. Configure

Copy `.env.example` to `.env` and edit values:

```env
INGESTOR_MODE=online
OPENFDA_BASE_URL=https://api.fda.gov/drug/event.json
OPENFDA_LIMIT=500
FAERS_CSV_DIR=data/faers_csv
```

### 3a. Train Online

Fetches live cases from openFDA:

```bash
python train.py --drug ibuprofen
```

### 3b. Train Offline

Download FAERS quarterly files from:
https://fis.fda.gov/extensions/FPD-QDE-FAERS/FPD-QDE-FAERS.html

Extract DEMO, DRUG, REAC, and OUTC `.txt` files into `data/faers_csv/`, set `INGESTOR_MODE=offline`, then run:

```bash
python train.py --drug ibuprofen
```

### 4. Run Dashboard

```bash
streamlit run app.py
```

Dashboard tabs: Train Model, Predict, Audit Trail.

### 5. Run Tests

```bash
pytest
```

## Data Leakage Warning

The `outcome_code` field (`DE`, `HO`, `LT`, `DS`, `CA`, `OT`) is the source of the target label. It is intentionally excluded from model features. Do not add it back. See `pipeline/feature_engineer.py` for the LEAKAGE GUARD comment.

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| INGESTOR_MODE | online | `online` uses openFDA API, `offline` uses local CSV |
| OPENFDA_BASE_URL | https://api.fda.gov/drug/event.json | openFDA endpoint |
| OPENFDA_LIMIT | 500 | Max records per API call |
| API_TIMEOUT | 10 | API request timeout in seconds |
| FAERS_CSV_DIR | data/faers_csv | Path to FAERS quarterly CSV files |
| FAERS_DEMO_PATTERN | DEMO*.txt | Offline demographics file glob |
| FAERS_REAC_PATTERN | REAC*.txt | Offline reactions file glob |
| FAERS_DRUG_PATTERN | DRUG*.txt | Offline drug file glob |
| FAERS_OUTC_PATTERN | OUTC*.txt | Offline outcomes file glob |
| FAERS_MAX_ROWS | 0 | Max offline rows after join, 0 means all |
| COUNTRY_TOP_N | 10 | Top-N reporter countries encoded |
| PT_TOP_N | 30 | Top-N MedDRA PTs encoded |
| PREDICTION_THRESHOLD | 0.35 | Probability cutoff for SAE classification |
| VAL_SIZE | 0.15 | Fraction of data used for validation |
| TEST_SIZE | 0.15 | Fraction of data held out for test |
| RF_N_ESTIMATORS | 300 | Random Forest trees |
| XGB_N_ESTIMATORS | 300 | XGBoost trees |
| ENSEMBLE_WEIGHT_SWEEP_STEP | 0.05 | Grid step for RF/XGB weight search on val |
| MODELS_DIR | models | Directory for saved artifacts |
| AUDIT_LOG_PATH | audit/ae_severity_log.jsonl | Audit trail location |

## Model Details

- Features: age, sex, drug count, reaction count, top MedDRA preferred terms, and reporter country.
- Target: serious equals 1 when the outcome is Death, Required Intervention, Hospitalisation, Life-threatening, Disability, or Congenital anomaly.
- Split: stratified 3-way split into train (70%), validation (15%), and test (15%). Feature vocabulary is fit on train only; val/test are transformed with the train-fitted vocabulary to prevent leakage.
- Models: Random Forest with class balancing and XGBoost with computed `scale_pos_weight`.
- Ensemble: RF/XGB weights are swept on the validation set (0.0–1.0 in 0.05 steps), optimizing F1.
- Evaluation: AUC-ROC, F1, precision, recall, specificity, confusion matrix, ROC data, and threshold sweep on the held-out test set.

## Known Limitations

- FAERS is spontaneous reporting data; it is not a denominator-based incidence dataset.
- Online mode is capped by openFDA query limits and should be used for demos or quick tests.
- Offline mode needs downloaded FAERS quarterly files and enough RAM for large joins.
- Reporter country can reflect reporting behavior and regulatory practice, not only clinical risk.
