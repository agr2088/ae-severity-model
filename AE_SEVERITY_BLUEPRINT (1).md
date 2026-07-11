# AE Severity Prediction — Corrected Reference Blueprint

**Purpose of this document:** this is not a description of your current repo. It's the target
architecture — how this system needs to work to be methodologically sound and defensible in a
PV context. Use it as an audit checklist against `ae-severity-model`: for every section below,
check whether your code matches it. Where it doesn't, that's a defect to fix, not a documentation
gap to paper over.

**What changed vs. the original blueprint, and why** (read this first — it's the actual audit
list):

| # | Flaw in the original design | Fix in this version |
|---|---|---|
| 1 | Val set used for XGBoost early stopping **and** for final reported metrics — optimistic bias | 3-way split: train / val (tuning + early stopping only) / test (touched exactly once, for reported metrics) |
| 2 | Top-N category vocab (drugs/countries/PTs) computed before the split, on train+val combined | Vocab fit on **train split only**, then applied to val/test/inference via `transform()` |
| 3 | Training scoped to a single drug per run, but `drug_name` one-hot (top-20) is a feature — degenerate when only one drug is present | Ingestion pulls **multiple drugs** into one training corpus by default; `drug_name` is dropped entirely from single-drug training runs (config-driven, see §3c) |
| 4 | No case de-duplication by FAERS case version | Dedup to the latest `CASEID` version before feature engineering (FAERS reissues cases via follow-up reports) |
| 5 | Ensemble weights hardcoded (0.45/0.55), never validated | Weights swept on the validation set (not test), logged, and only then frozen for that training run |
| 6 | "GxP-style" audit trail claim, but plain append-only JSONL with no tamper-evidence | Hash-chained JSONL (each line includes a SHA-256 of the previous line) — labeled honestly as *audit-trail-inspired*, not Part-11-compliant (see §8) |
| 7 | `MIN_TRAIN_SAMPLES`/`MIN_POSITIVE_RATE` guardrails exist, but nothing tracks how often real queries fail them | Guardrail failures are logged with drug + sample count + positive rate, so you can see coverage over time, not just pass/fail per run |
| 8 | MLflow config defined but never wired in (dead code) | Either remove the settings entirely or call `mlflow.log_param`/`log_metric` inside `train()` — pick one, don't ship both |

---

## 1. System Architecture

```
                    ┌─────────────────────────────────┐
                    │         DATA SOURCE               │
                    │  openFDA API (online)  OR          │
                    │  FAERS quarterly .txt files (offline)│
                    └────────────────┬────────────────┘
                                     │
                                     ▼
                    ┌─────────────────────────────────┐
                    │   STAGE 1 — INGESTOR              │
                    │   multi-drug pull, dedup by        │
                    │   latest CASEID version            │
                    │   Output: raw case-level DataFrame │
                    └────────────────┬────────────────┘
                                     │
                          train_test_split #1 (test carved off, e.g. 15%)
                                     │
                          train_test_split #2 (remaining → train/val, e.g. 70/15)
                                     │
                                     ▼
                    ┌─────────────────────────────────┐
                    │   STAGE 2 — FEATURE ENGINEER      │
                    │   fit_transform() on TRAIN ONLY   │
                    │   transform() on val/test/infer    │
                    │   Output: X (features), y (label)  │
                    └────────────────┬────────────────┘
                                     │
                                     ▼
                    ┌─────────────────────────────────┐
                    │   STAGE 3 — TRAINER                │
                    │   RF + XGBoost, early stopping     │
                    │   on VAL only. Ensemble weight      │
                    │   swept on VAL, then frozen.        │
                    │   Output: 2 model files + weights   │
                    └────────────────┬────────────────┘
                                     │
                                     ▼
                    ┌─────────────────────────────────┐
                    │   STAGE 4 — EVALUATOR              │
                    │   Metrics computed on TEST ONLY,   │
                    │   touched exactly once per run.    │
                    │   AUC-ROC, F1, Precision, Recall   │
                    └────────────────┬────────────────┘
                                     │
                                     ▼
                    ┌─────────────────────────────────┐
                    │   STAGE 5 — PREDICTOR              │
                    │   Input: new case → Output: SAE %  │
                    └────────────────┬────────────────┘
                                     │
                                     ▼
                    ┌─────────────────────────────────┐
                    │   STAGE 6 — AUDIT LOGGER           │
                    │   Hash-chained JSONL                │
                    │   Every train/predict → logged      │
                    └────────────────┬────────────────┘
                                     │
                                     ▼
                    ┌─────────────────────────────────┐
                    │   STAGE 7 — DASHBOARD              │
                    │   app.py (Streamlit, 3 tabs)       │
                    │   Train | Predict | Audit Trail    │
                    └─────────────────────────────────┘
```

---

## 2. Stage 1 — Data Ingestion

### 2a. Scope: multi-drug, not single-drug

The original design fetched cases for **one** drug per training run, then one-hot encoded the
top-20 most frequent `drug_name` values as a feature — which is meaningless when every row in
the training set already has the same drug. Fix this one of two ways, and be explicit in config
about which mode you're running:

- **General severity model** (recommended default): ingest a broad, multi-drug slice of FAERS
  (e.g. top N drugs by report volume, or a random sample across all drugs for a date range). This
  is the only setup where a `drug_name` feature carries real signal, and it's also the only setup
  that supports the "learns which patterns — age, drug, reaction — tend to be serious" claim.
- **Single-drug model** (for a specific PV question, e.g. "how does this one drug's case mix
  trend toward seriousness"): keep the single-drug scope, but drop `drug_name` from the feature
  set entirely — it's constant and structurally useless. Age, sex, drug count, reaction count,
  PT, and country still carry signal.

Don't run single-drug ingestion with a `drug_name` feature block. That combination is what was
broken in the original design.

### 2b. Outcome codes — confirmed against FDA's own definitions

FAERS/FDA define seriousness by which outcome(s) were documented on the report: death (`DE`),
life-threatening (`LT`), hospitalization — initial or prolonged (`HO`), disability (`DS`),
congenital anomaly (`CA`), required intervention to prevent permanent impairment (`RI`), and other
serious important medical event (`OT`). <cite index="2-1">The FDA data dictionary defines these exact seven outcome codes for the OUTC_COD field, and notes that if a case has more than one outcome, all codes are listed.</cite> <cite index="3-1">FDA's own reporting-outcomes documentation confirms "serious" means one or more of death, hospitalization, life-threatening, disability, congenital anomaly, and/or other serious outcome was documented on the report.</cite>

Two implementation details this implies, that the original blueprint didn't address:

1. **`RI` (required intervention) should be treated as serious.** The original `SERIOUS_OUTCOMES`
   list only included `["DE","HO","LT","DS","CA"]` — `RI` was silently excluded from the label
   definition even though FDA's own regulatory criteria treat it as a seriousness outcome. Verify
   which list your `_make_target()` actually uses; if `RI` is missing, cases that required medical
   intervention to prevent permanent harm are being mislabeled as "not serious."
2. **Case de-duplication by version.** <cite index="2-1">FDA's data dictionary explicitly notes that OUTC_COD reflects "the outcome from the latest version of a case."</cite> A single `CASEID` can have multiple `PRIMARYID`s over time as follow-up reports come in (a case that starts as "hospitalization" can later be amended to "death"). If your ingestor treats every `PRIMARYID` as an independent row without collapsing to the latest version per `CASEID`, you're duplicating cases and mixing stale/superseded outcome labels into training. Fix: group by `CASEID`, keep only the row with the highest case-version number, before anything else runs.

### 2c. Merge logic (unchanged from original, still correct)

1. First reaction per case for `event_pt`.
2. `drug_count` / `reaction_count` = row counts per `primaryid`.
3. Most-severe outcome per case using explicit priority `DE > LT > HO > DS > CA > RI > OT`
   (this ordering is a reasonable severity ranking and doesn't need to change — just make sure
   `RI` isn't dropped downstream in the label definition per §2b).
4. Left-join onto the demographic spine by `primaryid` (post-dedup, per §2b item 2).
5. Age-unit conversion (years/months/weeks/days → years) is fine as originally specified.

---

## 3. Stage 2 — Feature Engineering

### 3a. The label

Keep the leakage guard from the original design — it was correct. `outcome_code` must never be
converted into an input feature; it's the label source. If a "subfeatures from outcome" method
exists in the codebase, it should remain provably dead code (unit-tested to confirm it's never
called from the feature-building path), not just commented as unused.

### 3b. Direct numeric features

Age (clipped [0,120], missing → sentinel), sex, drug count, reaction count — this part of the
original design is fine as-is. No changes needed.

### 3c. Categorical features — fit vocabulary on train split only

This is the fix for flaw #2 in the summary table. The Top-N category lists for drug/country/PT
must be computed **after** the train/val/test split, using only the training partition:

```
X_train, X_val, X_test = split(...)          # split raw data first
vocab = fit_topN(X_train)                     # vocab computed from TRAIN ONLY
X_train_feat = transform(X_train, vocab)
X_val_feat   = transform(X_val, vocab)        # val/test reindexed against train's vocab
X_test_feat  = transform(X_test, vocab)
```

If val or test data contains a category not in the train-derived vocabulary, it correctly falls
into `"Other"` — that's expected and correct behavior, not a bug. The original design's mistake
was computing the vocabulary from data that included the validation set, which lets validation
category frequencies quietly influence which categories exist as columns at all.

Everything else about this stage — `reindex(columns=saved_cols, fill_value=0)` at inference time,
raising a clear error if training artifacts don't exist yet — was correctly designed and should
stay as-is.

---

## 4. Stage 3 — Train / Validation / Test Split

Three-way split, not two-way. This is the single most important structural fix.

```python
X_trainval, X_test, y_trainval, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval, test_size=0.176, random_state=42, stratify=y_trainval
)  # 0.176 of the remaining 85% ≈ 15% of the original total → roughly 70/15/15 train/val/test
```

Why this matters here specifically: the validation set is used for two different jobs —
(a) telling XGBoost when to stop adding trees, and (b) telling you which ensemble weights to use.
Both of those are model-selection decisions. A model-selection decision made using a dataset,
followed by reporting that same dataset's performance as "how good the model is," is the textbook
definition of validation leakage — the number stops measuring generalization and starts measuring
how well the model was tuned to that particular slice of data. The literature on this is
unambiguous: <cite index="12-1">training set is what the model learns from, validation set is what tunes hyperparameters and architecture decisions, and test set is the final, unseen data used only once at the end for an unbiased estimate — skipping the validation set and tuning directly on the test set causes leakage and overly optimistic, unreliable performance metrics.</cite> The same principle applies one level down: if you tune early stopping *and* report metrics on the same "val" set, you've effectively used your test set for tuning by another name.

For a dataset this size (single-drug runs limited to ~500 API results, or a few thousand for
multi-drug pulls), the standard mid-size guidance of roughly 60/20/20 or 70/15/15 is appropriate;
don't go smaller on test than you need to get a stable estimate — a test set with only a handful
of positive (serious) cases will make your reported recall/precision numbers noisy and
untrustworthy regardless of how good the model actually is. If per-drug sample sizes are too
small to support a stable three-way split, that's a signal the ingestion scope needs to expand
(multi-drug pull, §2a), not a reason to skip the held-out test set.

Stratification on `y` at both split points remains important — serious cases are the minority
class, and an unstratified split risks a val or test set with too few positives to evaluate
meaningfully.

---

## 5. Stage 4 — Model Training

### 5a. Two models, early stopping on val, evaluation on test

Random Forest and XGBoost stay as the two base learners — that part of the original design is
reasonable and doesn't need to change. What changes is *which split each stage is allowed to see*:

- **Training**: `X_train`/`y_train` only.
- **Early stopping** (XGBoost `eval_set`): `X_val`/`y_val` only. <cite index="11-1">Preprocessing steps like encoding should be fit on training folds only — fitting them on the full dataset before splitting creates data leakage.</cite>
- **Ensemble weight selection**: sweep candidate weight pairs (e.g. RF 0.3–0.7 in steps of 0.05)
  against `X_val`/`y_val`, pick the pair that maximizes your chosen metric (F1 or recall at the
  operating threshold — your call, but document which one), freeze it, log it.
- **Final reported metrics**: `X_test`/`y_test`, computed exactly once after the model and weights
  are frozen. Never re-tune anything based on test-set results — if test performance looks bad,
  that's a finding to investigate, not a cue to go back and adjust weights against the test set.

`class_weight="balanced"` for RF and a freshly-computed `scale_pos_weight` for XGBoost are both
fine as originally designed — legitimate, standard ways to handle FAERS's inherent class
imbalance (most reports aren't serious).

### 5b. Guardrails before training starts

Keep `MIN_TRAIN_SAMPLES` and `MIN_POSITIVE_RATE`, but log every guardrail failure (not just raise
and stop) with the drug/query, sample count, and positive rate actually observed. Over time this
log tells you what fraction of realistic PV queries this system can actually support — useful
both as an audit artifact and as a signal for whether `OPENFDA_LIMIT` needs to go up or ingestion
needs to broaden.

### 5c. What gets saved after training

Same artifact set as before (model files, ensemble weights, feature column lists), plus:
- which split sizes were used (train/val/test counts and positive rates for each)
- the ensemble weight sweep results, not just the winning pair
- a content hash of the training data snapshot, so a given model file can be tied back to
  exactly what data produced it

---

## 6. Stage 5 — Evaluation

Metrics computed **once**, on the held-out test set, after training and weight selection are
fully finished:

| Metric | What it means here |
|---|---|
| **AUC-ROC** | threshold-independent ranking ability |
| **F1** | precision/recall harmonic mean at the operating threshold |
| **Precision** | of cases flagged serious, what fraction actually were |
| **Recall** | of actually-serious cases, what fraction were caught |
| **Specificity** | of actually-non-serious cases, what fraction were correctly left unflagged |
| **Confusion matrix** | raw TN/FP/FN/TP counts |

Threshold: keep the sub-0.5 default (recall-favoring is the right call in a drug-safety context —
missing a genuinely serious case is worse than an extra false alarm), and keep the threshold-sweep
curve in the dashboard so the tradeoff is visible rather than hidden behind one fixed number. Just
make sure the sweep and the final reported metrics are both computed against test, not val.

Also report val-set metrics separately, labeled explicitly as "used for tuning" — this makes the
val/test gap visible, which is itself a useful diagnostic (a large gap between val and test
performance is a sign of overfitting to the validation set during model selection).

---

## 7. Stage 6 — Prediction

Unchanged from the original design — this part was sound:

```python
predictor = SAEPredictor()
result = predictor.predict(new_cases_df, threshold=0.35)
```

`is_ready()` checking all required artifacts exist before running, `transform()` re-applying the
saved train-derived category vocabulary (now correctly train-only per §3c), ensemble weights
loaded from disk rather than recalculated, `reload_weights()` for picking up a freshly retrained
model without restarting — all fine as originally specified.

---

## 8. Stage 7 — Audit Trail

The original design called this "GxP-style traceability" on the strength of writing timestamped
JSONL lines. That's a meaningful gap between claim and implementation worth being precise about.

**What plain JSONL logging actually gives you:** a timestamped record of events, readable by
anyone who can access the file.

**What it doesn't give you, that a real regulated audit trail requires:** <cite index="19-1">21 CFR Part 11 requires secure, computer-generated, time-stamped audit trails that independently record the date and time of operator entries and actions that create, modify, or delete electronic records, such that record changes don't obscure previously recorded information.</cite> <cite index="18-1">Audit trails must be computer-generated, automatic, time-stamped, and tamper-evident, with no user — including admins — able to modify entries.</cite> A plain append-only text file can be opened and edited by anyone with filesystem access, with no way to detect that it happened.

**Practical fix that fits this project's scope** (not full Part 11 compliance — see caveat below):
hash-chain the log. Each JSONL line includes a SHA-256 hash of the previous line's content; a
verification pass can walk the file and confirm no line was altered or removed without leaving a
detectable break in the chain. This is a meaningful, honest step up from plain JSONL and is
cheap to implement:

```python
import hashlib, json

def append_log(prev_hash: str, event: dict) -> str:
    event["prev_hash"] = prev_hash
    line = json.dumps(event, sort_keys=True)
    this_hash = hashlib.sha256((prev_hash + line).encode()).hexdigest()
    event["entry_hash"] = this_hash
    # append event to file
    return this_hash
```

**Caveat to be explicit about in your own docs:** hash-chaining gives you tamper-*evidence*
(you can detect if something changed), not the full set of Part 11 controls. <cite index="20-1">Real Part 11 compliance for a system also requires a validation program proving the system does what it claims, electronic signatures bound to a single individual with intent and meaning captured, and access controls constraining who can view or change records.</cite> This project doesn't have user authentication, role-based access, or electronic signatures — so call this what it is: "audit-trail-inspired," a good engineering practice for traceability, not a regulatory compliance claim. Overstating it in your own documentation is worse than not building it, because it sets an expectation the system can't back up under real scrutiny.

Keep the two-log split from the original design (`runs_log.jsonl` for training runs,
`ae_severity_log.jsonl` for operational steps) — that separation is reasonable.

---

## 9. Stage 8 — Dashboard (`app.py`, Streamlit)

Same 3-tab structure as before (Train / Predict / Audit Trail) is fine. Two additions given the
fixes above:

- **Train tab**: show train/val/test sample counts and positive rates before the user hits
  "Fetch & Train," so they can see up front whether the guardrails are likely to pass — don't
  make them wait through a full fetch cycle to find out.
- **Model registry, not single overwrite**: the original design stores one active model under
  `models/`, so training a second drug overwrites the first. If comparing across drugs is a real
  use case, key saved artifacts by drug/query (`models/{drug_slug}/...`) so multiple trained
  models can coexist and the dashboard can switch between them without retraining.

Keep the known cold-start note (`app.py` warns ~60s on cloud) and the existing plan to fix it
(lazy imports, `@st.cache_resource`, keep-alive pinging) — that diagnosis was correct.

---

## 10. Full Configuration Reference

**Data source**
`OPENFDA_BASE_URL` · `OPENFDA_LIMIT` · `API_TIMEOUT` · `INGESTOR_MODE` (`online`/`offline`) ·
`FAERS_CSV_DIR` · **new:** `INGESTION_SCOPE` (`single_drug` / `multi_drug`) · **new:** `DRUG_LIST`
(used only when `multi_drug`)

**Feature engineering**
`AGE_FILL_VALUE` · `MAX_AGE_YEARS` · `MAX_DRUG_COUNT` · `MAX_REACTION_COUNT` · `COUNTRY_TOP_N` ·
`DRUG_TOP_N` · `PT_TOP_N` · **new:** `INCLUDE_DRUG_NAME_FEATURE` (auto-set `False` when
`INGESTION_SCOPE=single_drug`)

**Random Forest** / **XGBoost** — unchanged from original.

**Ensemble & thresholds**
**changed:** `TEST_SIZE` split into `VAL_SIZE` + `TEST_SIZE` (e.g. 0.15/0.15) · `STRATIFY_SPLIT` ·
`PREDICTION_THRESHOLD` · **new:** `ENSEMBLE_WEIGHT_SWEEP_STEP` (e.g. 0.05, for the val-set weight
search in §5a) — `ENSEMBLE_RF_WEIGHT`/`ENSEMBLE_XGB_WEIGHT` become **outputs** of training, not
fixed inputs.

**Safety guardrails**
`MIN_TRAIN_SAMPLES` · `MIN_POSITIVE_RATE` · **new:** guardrail failures logged, not just raised.

**MLflow**
Either wire in real `mlflow.log_param`/`log_metric` calls inside `train()`, or delete
`MLFLOW_EXPERIMENT_NAME`/`MLFLOW_TRACKING_URI` and the unused `_tracking_uri()` method. Don't
leave config that implies a feature exists when it doesn't — that's exactly the kind of gap this
whole audit is trying to close.

---

## 11. File-by-File Map

```
ae-severity-model/
├── app.py                    Streamlit dashboard — 3 tabs, orchestrates all stages live
├── train.py                  CLI entry point — same pipeline, no UI, for scripted/batch training
├── config/
│   └── settings.py           Single source of truth for every constant, path, hyperparameter
├── pipeline/
│   ├── ingestor.py            Stage 1 — multi/single-drug modes, CASEID-version dedup
│   ├── feature_engineer.py    Stage 2 — fit_transform() on TRAIN split only, transform() elsewhere
│   ├── splitter.py            Stage 3 — NEW: explicit train/val/test split module
│   ├── trainer.py             Stage 4 — RF + XGBoost, early stop on val, weight sweep on val
│   ├── evaluator.py           Stage 5 — metrics on test only; val metrics reported separately
│   └── predictor.py           Stage 6 — loads saved models, scores new cases
├── audit/
│   └── logger.py              Stage 7 — hash-chained JSONL, verify() to check chain integrity
├── models/                    Generated at training time, keyed by drug/query if multi-drug registry used
├── data/faers_csv/            Offline mode input
└── tests/                     pytest suite — should include a leakage test (see §12)
```

---

## 12. Audit Checklist — Run This Against Your Actual Repo

Go through these in order; each maps to a section above.

1. [ ] Does `feature_engineer.fit_transform()` run before or after the train/val/test split? Must be **after** — vocab fit on train only (§3c).
2. [ ] Is there a real three-way split, or just train/val? Grep for `train_test_split` calls — should be two calls, three resulting sets (§4).
3. [ ] Does XGBoost's `eval_set` in `trainer.py` point to the same object that `evaluator.py` later scores? If yes, that's the leak (§5a) — they must be different objects (val vs. test).
4. [ ] Is `drug_name` a feature when ingestion is scoped to a single drug? If yes, it's degenerate — drop it or broaden ingestion (§2a).
5. [ ] Does the offline ingestor dedup by `CASEID`, keeping only the latest version? Check for a `groupby("caseid")` + version-max step before the merge (§2b).
6. [ ] Is `RI` (required intervention) included in `SERIOUS_OUTCOMES`? Check the literal list against FDA's seven outcome codes (§2b).
7. [ ] Are `ENSEMBLE_RF_WEIGHT`/`ENSEMBLE_XGB_WEIGHT` hardcoded constants, or outputs of a val-set sweep logged per training run? (§5a)
8. [ ] Does the audit log documentation call itself "GxP" or "Part 11 compliant" anywhere? If so, either implement hash-chaining and rewrite the claim precisely, or soften the language to match what's actually implemented (§8).
9. [ ] Is there a unit test that deliberately checks for leakage — e.g. asserts that fitting the feature vocab on val-inclusive data produces different columns than train-only, and that the pipeline uses the train-only path? If not, add one; this is the kind of bug that won't show up as an error, only as an inflated metric.
10. [ ] Does `MLflow` config exist without corresponding `log_param`/`log_metric` calls anywhere in the codebase? Resolve one way or the other (§10).

---

*This is a target-state reference, not a description of any specific commit. Audit your repo
section by section against it, and track findings against the checklist in §12 rather than trying
to fix everything in one pass.*
