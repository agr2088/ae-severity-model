import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from audit.logger import AuditLogger
from config import settings
from pipeline.evaluator import ModelEvaluator
from pipeline.feature_engineer import FeatureEngineer
from pipeline.ingestor import get_ingestor
from pipeline.predictor import SAEPredictor
from pipeline.splitter import DataSplitter
from pipeline.trainer import ModelTrainer

st.set_page_config(page_title=settings.APP_PAGE_TITLE, layout="wide")


def init_state():
    defaults = {
        "last_drug": settings.DEFAULT_DRUG,
        "train_metrics": None,
        "roc_df": None,
        "sweep_df": None,
        "scored_df": None,
        "threshold": settings.PREDICTION_THRESHOLD,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def plot_roc(roc_df: pd.DataFrame):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=roc_df["fpr"], y=roc_df["tpr"], mode="lines", name="ROC"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Reference", line={"dash": "dash"}))
    fig.update_layout(xaxis_title="FPR", yaxis_title="TPR")
    st.plotly_chart(fig, use_container_width=True)


def plot_confusion(cm: list[list[int]]):
    fig = px.imshow(
        cm,
        text_auto=True,
        labels={"x": "Predicted", "y": "Actual", "color": "Cases"},
        x=["Non-SAE", "SAE"],
        y=["Non-SAE", "SAE"],
        color_continuous_scale="Blues",
    )
    st.plotly_chart(fig, use_container_width=True)


def train_tab(drug_name: str):
    threshold = st.session_state.get("threshold", settings.PREDICTION_THRESHOLD)
    if st.button(settings.FETCH_TRAIN_BUTTON, type="primary"):
        progress = st.progress(0, text="Starting...")
        status = st.status("Fetching data from openFDA...", expanded=True)
        audit = AuditLogger(settings.TRAIN_RUN_LABEL)
        ingestor = get_ingestor()
        audit.log_step("fetching", "started", {"drug_name": drug_name})
        try:
            raw_df = ingestor.fetch_cases(drug_name)
        except (RuntimeError, FileNotFoundError) as exc:
            st.error(f"Data fetch failed: {exc}")
            st.info("Tip: Set INGESTOR_MODE=offline in .env and use local FAERS CSV files.")
            audit.log_step("fetching", "error", {"error": str(exc)})
            return
        progress.progress(10, text=f"Fetched {len(raw_df)} cases. Splitting data...")
        status.write("Data fetched. Splitting and engineering features...")
        if raw_df.empty:
            st.error(f"No cases found for {drug_name}.")
            audit.log_step("fetching", "empty", {"drug_name": drug_name})
            return
        audit.log_step("fetching", "success", {"n_cases": len(raw_df)})

        y = raw_df["outcome_code"].isin(settings.SERIOUS_OUTCOMES).astype(int)
        X_train_raw, X_val_raw, X_test_raw, y_train, y_val, y_test = DataSplitter().split(raw_df, y)

        st.session_state["split_stats"] = {
            "train": {"n": len(X_train_raw), "pos_rate": float(y_train.mean())},
            "val": {"n": len(X_val_raw), "pos_rate": float(y_val.mean())},
            "test": {"n": len(X_test_raw), "pos_rate": float(y_test.mean())},
        }

        progress.progress(25, text="Engineering features (vocab fit on train only)...")
        fe = FeatureEngineer()
        X_train, _ = fe.fit_transform(X_train_raw)
        X_val = fe.transform(X_val_raw)
        X_test = fe.transform(X_test_raw)

        progress.progress(40, text="Training Random Forest + XGBoost...")
        status.write("Features ready. Training Random Forest + XGBoost...")
        val_metrics, _ = ModelTrainer().train(X_train, X_val, y_train, y_val)

        progress.progress(70, text="Evaluating on held-out test set...")
        status.write("Evaluating on held-out test set...")
        predictor = SAEPredictor()
        test_probs = predictor.predict_proba_ensemble(X_test)
        evaluator = ModelEvaluator()
        test_metrics = evaluator.evaluate(y_test, test_probs)

        test_metrics["n_samples"] = int(len(raw_df))
        test_metrics["positive_rate"] = float(y.mean())
        test_metrics["val_auc_roc"] = val_metrics.get("auc_roc")
        test_metrics["val_f1"] = val_metrics.get("f1")
        test_metrics["val_precision"] = val_metrics.get("precision")
        test_metrics["val_recall"] = val_metrics.get("recall")

        st.session_state.train_metrics = test_metrics
        st.session_state.roc_df = evaluator.roc_curve_data(y_test, test_probs)
        st.session_state.sweep_df = evaluator.threshold_sweep(y_test, test_probs)
        st.session_state.last_drug = drug_name
        audit.log_training_result(drug_name, test_metrics)
        progress.progress(100, text="Training complete!")
        status.update(label="Training complete!", state="complete")

    metrics = st.session_state.train_metrics
    split_stats = st.session_state.get("split_stats")
    if split_stats:
        st.subheader("Data Split")
        scols = st.columns(3)
        for i, split_name in enumerate(["train", "val", "test"]):
            s = split_stats[split_name]
            scols[i].metric(
                f"{split_name.capitalize()} (n={s['n']})",
                f"SAE rate: {s['pos_rate']:.1%}",
            )
    if metrics:
        st.subheader("Final Metrics (Test Set)")
        cols = st.columns(4)
        cols[0].metric("AUC-ROC", f"{metrics['auc_roc']:.3f}")
        cols[1].metric("F1", f"{metrics['f1']:.3f}")
        cols[2].metric("Precision", f"{metrics['precision']:.3f}")
        cols[3].metric("Recall", f"{metrics['recall']:.3f}")

        if metrics.get("val_auc_roc") is not None:
            st.subheader("Tuning Metrics (Val Set) — used for early stopping & weight selection")
            vcols = st.columns(4)
            vcols[0].metric("Val AUC-ROC", f"{metrics['val_auc_roc']:.3f}")
            vcols[1].metric("Val F1", f"{metrics['val_f1']:.3f}")
            vcols[2].metric("Val Precision", f"{metrics['val_precision']:.3f}")
            vcols[3].metric("Val Recall", f"{metrics['val_recall']:.3f}")

            gap = metrics["auc_roc"] - metrics["val_auc_roc"]
            if abs(gap) > 0.05:
                st.warning(f"Val-Test AUC gap is {gap:+.3f}. Possible overfitting to validation set.")

        roc_col, sweep_col, cm_col = st.columns(3)
        with roc_col:
            plot_roc(st.session_state.roc_df)
        with sweep_col:
            st.plotly_chart(
                px.line(st.session_state.sweep_df, x="threshold", y=["f1", "precision", "recall"]),
                use_container_width=True,
            )
        with cm_col:
            plot_confusion(metrics["confusion_matrix"])


def predict_tab(drug_name: str):
    predictor = SAEPredictor()
    if not predictor.is_ready():
        st.warning(settings.MODEL_NOT_READY_LABEL)
        return
    if st.button(settings.SCORE_BUTTON, type="primary"):
        audit = AuditLogger(settings.PREDICT_RUN_LABEL)
        try:
            raw_df = get_ingestor().fetch_cases(drug_name)
        except (RuntimeError, FileNotFoundError) as exc:
            st.error(f"Data fetch failed: {exc}")
            st.info("Tip: Set INGESTOR_MODE=offline in .env and use local FAERS CSV files.")
            audit.log_step("fetching", "error", {"error": str(exc)})
            return
        if raw_df.empty:
            st.error(f"No cases found for {drug_name}.")
            return
        threshold = st.session_state.get("threshold", settings.PREDICTION_THRESHOLD)
        scored = predictor.predict(raw_df, threshold=threshold)
        st.session_state.scored_df = scored
        audit.log_prediction(drug_name, len(scored), int(scored["sae_predicted"].sum()))

    scored = st.session_state.scored_df
    if scored is not None:
        total = len(scored)
        predicted = int(scored["sae_predicted"].sum())
        cols = st.columns(3)
        cols[0].metric("Total cases", total)
        cols[1].metric("Predicted SAEs", predicted)
        cols[2].metric("SAE Rate %", f"{(predicted / max(total, 1)) * 100:.1f}")

        def highlight_sae(row):
            color = settings.COLOR_DANGER if row["sae_predicted"] == 1 else ""
            text_color = "white" if color else ""
            return [f"background-color: {color}; color: {text_color}" for _ in row]

        st.dataframe(scored.style.apply(highlight_sae, axis=1), use_container_width=True, height=400)
        top = scored.sort_values("sae_probability", ascending=False).head(10)
        st.plotly_chart(px.bar(top, x="primaryid", y="sae_probability"), use_container_width=True)
        st.download_button(
            settings.DOWNLOAD_SCORED_LABEL,
            scored.to_csv(index=False),
            settings.SCORED_CASES_FILENAME,
            settings.CSV_MIME_TYPE,
        )


def audit_tab():
    path = settings.AUDIT_LOG_PATH
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines()[-50:]:
            rows.append(json.loads(line))
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
        st.download_button(
            settings.DOWNLOAD_AUDIT_LABEL,
            path.read_text(encoding="utf-8"),
            settings.AUDIT_LOG_FILENAME,
            settings.JSONL_MIME_TYPE,
        )
    else:
        st.info("No audit entries yet.")


def main():
    init_state()
    predictor = SAEPredictor()
    st.markdown(
        f"""
        <style>
        .stApp {{ color: {settings.COLOR_TEXT}; }}
        section[data-testid="stSidebar"] {{ background-color: {settings.COLOR_SIDEBAR}; }}
        div[data-testid="stMetric"] {{ background: {settings.COLOR_CARD}; border: 1px solid {settings.COLOR_BORDER}; padding: 0.75rem; border-radius: 8px; }}
        </style>
        """,
        unsafe_allow_html=True,
    )
    col_title, col_status = st.columns([3, 1])
    with col_title:
        st.title(settings.APP_NAME)
        st.caption(settings.APP_SUBTITLE)
    with col_status:
        ready = predictor.is_ready()
        status_color = settings.COLOR_SUCCESS if ready else settings.COLOR_DANGER
        status_text = "Model Ready" if ready else "Not Trained"
        st.markdown(
            f'<div style="padding:0.5rem;border-radius:6px;background:{status_color};'
            f'color:white;text-align:center;margin-top:1rem">{status_text}</div>',
            unsafe_allow_html=True,
        )

    with st.sidebar:
        selected_example = st.selectbox("Examples", [""] + settings.EXAMPLE_DRUGS, index=0)
        if selected_example:
            st.session_state["last_drug"] = selected_example
            st.rerun()
        drug_name = st.text_input(
            settings.DRUG_INPUT_LABEL,
            value=st.session_state.get("last_drug", settings.DEFAULT_DRUG),
            key="drug_input",
        )
        st.session_state["last_drug"] = drug_name
        st.metric("Model status", settings.MODEL_READY_LABEL if predictor.is_ready() else settings.MODEL_NOT_READY_LABEL)
        st.session_state["threshold"] = st.slider(
            "Threshold",
            0.01,
            0.99,
            st.session_state.get("threshold", settings.PREDICTION_THRESHOLD),
        )
        if predictor.is_ready():
            weights = json.loads(settings.ENSEMBLE_WEIGHTS_PATH.read_text(encoding="utf-8"))
            st.markdown("---")
            st.caption(f"RF weight: {weights['rf']} | XGB weight: {weights['xgb']}")
            st.caption(f"Mode: {settings.INGESTOR_MODE.upper()}")

    tabs = st.tabs([settings.TRAIN_TAB_LABEL, settings.PREDICT_TAB_LABEL, settings.AUDIT_TAB_LABEL])
    with tabs[0]:
        train_tab(drug_name)
    with tabs[1]:
        predict_tab(drug_name)
    with tabs[2]:
        audit_tab()


if __name__ == "__main__":
    main()
