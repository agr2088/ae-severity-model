"""The Sovereign's Ledger — AE Severity Dashboard.

Three chambers: Train ("Convene the Court"), Predict ("Bring the Petition"),
Audit Trail ("The Royal Chronicle"). Pipeline logic is untouched; only the
presentation layer was rebuilt against DASHBOARD_ROYAL_BLUEPRINT.md.
"""

import json

import pandas as pd
import plotly.express as px
import streamlit as st

from audit.logger import AuditLogger
from config import settings
from dashboard.theme import (
    CRIMSON_SEAL,
    INK_THRONE,
    PARCHMENT,
    PARCHMENT_GRID,
    REGAL_GOLD,
    ROYAL_PURPLE,
    VERDIGRIS,
    census_bars_html,
    census_sankey,
    chain_svg_html,
    crown_gauge_svg,
    inject_theme,
    privy_council_chart,
    wax_seal_svg,
)
from pipeline.evaluator import ModelEvaluator
from pipeline.feature_engineer import FeatureEngineer
from pipeline.ingestor import get_ingestor
from pipeline.predictor import SAEPredictor
from pipeline.splitter import DataSplitter
from pipeline.trainer import ModelTrainer

st.set_page_config(page_title="AE Severity Tribunal", layout="wide")


def _render_log_table(entries: list[dict], max_rows: int = 100) -> str:
    """Render JSONL entries as a themed HTML table for dark background."""
    if not entries:
        return ""
    rows = entries[-max_rows:]
    headers = list(rows[0].keys())
    header_cells = "".join(
        f'<th style="background:{ROYAL_PURPLE}; color:{REGAL_GOLD}; '
        f'font-family:IBM Plex Mono,monospace; font-size:0.75rem; padding:0.4rem 0.6rem; '
        f'border-bottom:1px solid {REGAL_GOLD}55; text-align:left; white-space:nowrap;">'
        f'{h}</th>'
        for h in headers
    )
    body_rows = ""
    for row in rows:
        cells = ""
        for h in headers:
            val = row.get(h, "")
            if isinstance(val, dict):
                val = json.dumps(val, default=str)
            val_str = str(val)
            if len(val_str) > 60:
                val_str = val_str[:57] + "..."
            cells += (
                f'<td style="color:{PARCHMENT}; font-family:IBM Plex Mono,monospace; '
                f'font-size:0.7rem; padding:0.3rem 0.6rem; '
                f'border-bottom:1px solid {PARCHMENT}11; white-space:nowrap; max-width:300px; '
                f'overflow:hidden; text-overflow:ellipsis;" title="{str(val).replace(chr(34), "&quot;")}">'
                f'{val_str}</td>'
            )
        body_rows += f'<tr>{cells}</tr>'

    return (
        f'<div style="border:1px solid {REGAL_GOLD}33; border-radius:6px; '
        f'overflow-x:auto; margin:0.5rem 0; max-height:400px; overflow-y:auto;">'
        f'<table style="width:100%; border-collapse:collapse; background:{INK_THRONE};">'
        f'<thead><tr>{header_cells}</tr></thead>'
        f'<tbody>{body_rows}</tbody>'
        f'</table></div>'
    )


# ── Session defaults ─────────────────────────────────────────────
def init_state():
    defaults = {
        "drug_input": settings.DEFAULT_DRUG,
        "train_metrics": None,
        "val_metrics": None,
        "roc_df": None,
        "sweep_df": None,
        "sweep_results": None,
        "best_rf_weight": None,
        "split_stats": None,
        "scored_df": None,
        "threshold": settings.PREDICTION_THRESHOLD,
        "seal_verified": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


# ── Plotting helpers (unchanged from original) ──────────────────
def plot_roc(roc_df: pd.DataFrame):
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=roc_df["fpr"], y=roc_df["tpr"], mode="lines", name="ROC"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Reference",
                             line={"dash": "dash"}))
    fig.update_layout(
        xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Mono", color=PARCHMENT, size=11),
        xaxis=dict(gridcolor=PARCHMENT_GRID), yaxis=dict(gridcolor=PARCHMENT_GRID),
        margin=dict(l=40, r=20, t=10, b=40), height=300,
    )
    st.plotly_chart(fig, width="stretch")


def plot_confusion(cm: list[list[int]]):
    fig = px.imshow(
        cm, text_auto=True,
        labels={"x": "Predicted", "y": "Actual", "color": "Cases"},
        x=["Non-SAE", "SAE"], y=["Non-SAE", "SAE"],
        color_continuous_scale=[[0, ROYAL_PURPLE], [1, REGAL_GOLD]],
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Mono", color=PARCHMENT, size=11),
        margin=dict(l=40, r=20, t=10, b=40), height=300,
    )
    st.plotly_chart(fig, width="stretch")


# ══════════════════════════════════════════════════════════════════
# CHAMBER I — Train ("Convene the Court")
# ══════════════════════════════════════════════════════════════════
def chamber_train(drug_name: str):
    threshold = st.session_state.get("threshold", settings.PREDICTION_THRESHOLD)
    split_stats = st.session_state.get("split_stats")

    # ── Pre-flight Census ────────────────────────────────────────
    if split_stats and st.session_state.train_metrics is None:
        st.markdown("#### The Census")
        st.markdown(
            census_bars_html(
                split_stats["train"]["n"], split_stats["val"]["n"], split_stats["test"]["n"],
            ),
            unsafe_allow_html=True,
        )
        st.markdown("")

    # ── Fetch & Train ────────────────────────────────────────────
    if st.button("Fetch & Train", type="primary", key="train_btn"):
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
        X_train_raw, X_val_raw, X_test_raw, y_train, y_val, y_test = DataSplitter().split(
            raw_df, y
        )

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
        val_metrics, _, sweep_results = ModelTrainer().train(
            X_train, X_val, y_train, y_val
        )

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
        st.session_state.val_metrics = val_metrics
        st.session_state.sweep_results = sweep_results
        st.session_state.best_rf_weight = val_metrics.get(
            "ensemble_rf_weight", settings.ENSEMBLE_RF_WEIGHT
        )
        st.session_state.roc_df = evaluator.roc_curve_data(y_test, test_probs)
        st.session_state.sweep_df = evaluator.threshold_sweep(y_test, test_probs)
        audit.log_training_result(drug_name, test_metrics)
        progress.progress(100, text="Training complete!")
        status.update(label="Training complete!", state="complete")

    # ── Post-training visualizations ─────────────────────────────
    split_stats = st.session_state.get("split_stats")

    # Census Sankey
    if split_stats:
        st.markdown("#### The Census")
        st.plotly_chart(
            census_sankey(
                split_stats["train"]["n"], split_stats["val"]["n"], split_stats["test"]["n"],
                split_stats["train"]["pos_rate"], split_stats["val"]["pos_rate"],
                split_stats["test"]["pos_rate"],
            ),
            width="stretch",
        )

    metrics = st.session_state.train_metrics

    # Privy Council (weight sweep)
    sweep_results = st.session_state.get("sweep_results")
    best_rf = st.session_state.get("best_rf_weight", 0.5)
    if sweep_results:
        n_positions = len(sweep_results)
        st.markdown("#### The Privy Council Deliberation")
        st.plotly_chart(privy_council_chart(sweep_results, best_rf), width="stretch")
        st.markdown(
            f'<p style="font-family:Spectral,serif; color:{PARCHMENT}cc; font-size:0.9rem;">'
            f"The Council weighed <strong>{n_positions}</strong> positions; "
            f"the Crown ruled at RF&nbsp;=&nbsp;<strong>{best_rf:.2f}</strong>.</p>",
            unsafe_allow_html=True,
        )
        st.markdown("")

    # Verdict cards
    if metrics:
        val_auc = metrics.get("val_auc_roc")
        test_auc = metrics.get("auc_roc")
        gap = (test_auc - val_auc) if val_auc is not None else 0
        gap_warning = abs(gap) > 0.05

        c1, c2 = st.columns(2)

        # Validation card
        with c1:
            st.markdown(
                '<div class="sovereign-card">'
                '<span style="font-family:Cormorant Garamond,serif; font-size:1.15rem; '
                f'font-weight:600; color:{PARCHMENT};">Tuning Metrics (Validation)</span></div>',
                unsafe_allow_html=True,
            )
            if val_auc is not None:
                vcols = st.columns(4)
                vcols[0].metric("AUC-ROC", f"{val_auc:.3f}")
                vcols[1].metric("F1", f"{metrics.get('val_f1', 0):.3f}")
                vcols[2].metric("Precision", f"{metrics.get('val_precision', 0):.3f}")
                vcols[3].metric("Recall", f"{metrics.get('val_recall', 0):.3f}")

        # Test card — gold border, or crimson if gap > 0.05
        with c2:
            card_cls = "sovereign-card-crimson" if gap_warning else "sovereign-card-gold"
            st.markdown(
                f'<div class="{card_cls}">'
                '<span style="font-family:Cormorant Garamond,serif; font-size:1.15rem; '
                f'font-weight:600; color:{REGAL_GOLD};">Final Verdict (Test)</span></div>',
                unsafe_allow_html=True,
            )
            tcols = st.columns(4)
            tcols[0].metric("AUC-ROC", f"{metrics['auc_roc']:.3f}")
            tcols[1].metric("F1", f"{metrics['f1']:.3f}")
            tcols[2].metric("Precision", f"{metrics['precision']:.3f}")
            tcols[3].metric("Recall", f"{metrics['recall']:.3f}")

        if gap_warning:
            st.markdown(
                f'<div style="background:{CRIMSON_SEAL}22; border:1px solid {CRIMSON_SEAL}; '
                f'border-radius:6px; padding:0.6rem 1rem; margin-top:0.5rem;">'
                f'<span style="font-family:Spectral,serif; color:{CRIMSON_SEAL};">'
                f"The Council's read and the Crown's judgment disagree by more than expected "
                f"(gap&nbsp;=&nbsp;{gap:+.3f})&nbsp;&mdash; treat this verdict cautiously.</span></div>",
                unsafe_allow_html=True,
            )

        st.markdown("")

        # ROC + threshold sweep + confusion matrix
        roc_col, sweep_col, cm_col = st.columns(3)
        with roc_col:
            plot_roc(st.session_state.roc_df)
        with sweep_col:
            if st.session_state.sweep_df is not None:
                sweep_fig = px.line(
                    st.session_state.sweep_df, x="threshold", y=["f1", "precision", "recall"],
                )
                sweep_fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(family="IBM Plex Mono", color=PARCHMENT, size=11),
                    xaxis=dict(gridcolor=PARCHMENT_GRID),
                    yaxis=dict(gridcolor=PARCHMENT_GRID),
                    margin=dict(l=40, r=20, t=10, b=40), height=300,
                )
                st.plotly_chart(sweep_fig, width="stretch")
        with cm_col:
            plot_confusion(metrics["confusion_matrix"])

    elif not split_stats:
        st.markdown(
            '<div class="empty-state">No case has yet been heard.</div>',
            unsafe_allow_html=True,
        )


# ══════════════════════════════════════════════════════════════════
# CHAMBER II — Predict ("Bring the Petition")
# ══════════════════════════════════════════════════════════════════
def chamber_predict(drug_name: str):
    predictor = SAEPredictor()
    if not predictor.is_ready():
        st.warning(settings.MODEL_NOT_READY_LABEL)
        return

    # ── The Petition ─────────────────────────────────────────────
    st.markdown("#### The Petition")

    pcol1, pcol2 = st.columns(2)
    with pcol1:
        petition_drug = st.text_input("Drug name", value=drug_name)
    with pcol2:
        petition_threshold = st.slider(
            "Classification threshold",
            0.01, 0.99,
            st.session_state.get("threshold", settings.PREDICTION_THRESHOLD),
            key="petition_threshold",
        )
    st.session_state["threshold"] = petition_threshold

    # ── Score on button press ────────────────────────────────────
    if st.button("Score Cases", type="primary", key="score_btn"):
        audit = AuditLogger(settings.PREDICT_RUN_LABEL)
        with st.status("Fetching cases and scoring...", expanded=True) as status:
            try:
                with st.spinner("Fetching cases from openFDA..."):
                    raw_df = get_ingestor().fetch_cases(petition_drug)
            except (RuntimeError, FileNotFoundError) as exc:
                st.error(f"Data fetch failed: {exc}")
                st.info("Tip: Set INGESTOR_MODE=offline in .env and use local FAERS CSV files.")
                audit.log_step("fetching", "error", {"error": str(exc)})
                status.update(label="Fetch failed", state="error")
                return
            if raw_df.empty:
                st.error(f"No cases found for {petition_drug}.")
                status.update(label="No cases found", state="error")
                return
            with st.spinner("Scoring cases..."):
                scored = predictor.predict(raw_df, threshold=petition_threshold)
            st.session_state.scored_df = scored
            st.session_state.scored_drug = petition_drug
            audit.log_prediction(
                petition_drug, len(scored), int(scored["sae_predicted"].sum())
            )
            status.update(label="Scoring complete!", state="complete")

    scored = st.session_state.scored_df
    if scored is not None and len(scored) > 0:
        # Aggregate probability for the Crown Gauge
        mean_prob = float(scored["sae_probability"].mean())
        predicted_sae = int(scored["sae_predicted"].sum())
        total = len(scored)
        threshold = st.session_state.get("threshold", settings.PREDICTION_THRESHOLD)

        # ── Crown Gauge ──────────────────────────────────────────
        st.markdown(crown_gauge_svg(mean_prob), unsafe_allow_html=True)
        st.markdown("")

        # ── Verdict line ─────────────────────────────────────────
        is_sae = mean_prob >= threshold
        verdict_label = "Serious" if is_sae else "Not serious"
        verdict_cls = "verdict-sae" if is_sae else "verdict-safe"
        confidence = mean_prob if is_sae else (1 - mean_prob)
        st.markdown(
            f'<div class="verdict-text {verdict_cls}" style="text-align:center;">'
            f"{verdict_label}, {confidence:.0%} confidence</div>",
            unsafe_allow_html=True,
        )
        st.markdown("")

        # ── Summary metrics ──────────────────────────────────────
        mcols = st.columns(3)
        mcols[0].metric("Total cases", f"{total:,}")
        mcols[1].metric("Predicted SAEs", f"{predicted_sae:,}")
        mcols[2].metric("SAE Rate", f"{(predicted_sae / max(total, 1)) * 100:.1f}%")

        # ── Scored table ─────────────────────────────────────────
        st.markdown("#### Scored Cases")

        def highlight_sae(row):
            color = CRIMSON_SEAL if row["sae_predicted"] == 1 else ""
            text_color = "white" if color else ""
            return [f"background-color: {color}; color: {text_color}" for _ in row]

        st.dataframe(
            scored.style.apply(highlight_sae, axis=1),
            width="stretch", height=400,
        )

        top = scored.sort_values("sae_probability", ascending=False).head(10)
        bar_fig = px.bar(
            top, x="primaryid", y="sae_probability",
            color="sae_predicted",
            color_discrete_map={0: VERDIGRIS, 1: CRIMSON_SEAL},
        )
        bar_fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="IBM Plex Mono", color=PARCHMENT, size=11),
            xaxis=dict(gridcolor=PARCHMENT_GRID),
            yaxis=dict(gridcolor=PARCHMENT_GRID),
            margin=dict(l=40, r=20, t=10, b=40), height=300,
            showlegend=False,
        )
        st.plotly_chart(bar_fig, width="stretch")

        st.download_button(
            settings.DOWNLOAD_SCORED_LABEL,
            scored.to_csv(index=False),
            settings.SCORED_CASES_FILENAME,
            settings.CSV_MIME_TYPE,
        )


# ══════════════════════════════════════════════════════════════════
# CHAMBER III — Audit Trail ("The Royal Chronicle")
# ══════════════════════════════════════════════════════════════════
def chamber_audit():
    audit_path = settings.AUDIT_LOG_PATH
    runs_path = settings.RUNS_LOG_PATH

    # ── Log filter toggle ────────────────────────────────────────
    log_choice = st.radio(
        "Chronicle",
        ["Operational (ae_severity_log)", "Training Runs (runs_log)"],
        horizontal=True,
        key="audit_log_choice",
    )
    if "Operational" in log_choice:
        active_path = audit_path
    else:
        active_path = runs_path

    # ── Load entries ─────────────────────────────────────────────
    entries = []
    if active_path.exists():
        for line in active_path.read_text(encoding="utf-8").splitlines():
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    # ── Section 1: Title + Seal ──────────────────────────────────
    st.markdown("#### The Royal Chronicle")

    verify_result = AuditLogger.verify(audit_path)
    issues = verify_result["issues"]
    legacy_count = verify_result["legacy_count"]
    verified_count = verify_result["verified_count"]
    verified = len(issues) == 0
    st.session_state.seal_verified = verified

    st.markdown(wax_seal_svg(verified), unsafe_allow_html=True)

    # ── Section 2: Verify button ─────────────────────────────────
    if st.button("Verify the Chronicle", key="verify_btn"):
        verify_result = AuditLogger.verify(audit_path)
        issues = verify_result["issues"]
        legacy_count = verify_result["legacy_count"]
        verified_count = verify_result["verified_count"]
        verified = len(issues) == 0
        st.session_state.seal_verified = verified
        st.rerun()

    # ── Section 2.5: Legacy entry notice (informational, not failure)
    if legacy_count > 0:
        st.markdown(
            f'<div style="background:{ROYAL_PURPLE}; border:1px solid {PARCHMENT}33; '
            f'border-radius:6px; padding:0.6rem 1rem; margin:0.5rem 0;">'
            f'<span style="font-family:IBM Plex Mono,monospace; color:{PARCHMENT}aa; '
            f'font-size:0.85rem;">'
            f"{legacy_count} legacy entries predate hash-chaining and were not verified. "
            f"Chain integrity starts from entry {legacy_count + 1}.</span></div>",
            unsafe_allow_html=True,
        )

    # ── Section 3: Failure detail (only if real tampering) ───────
    seal_ok = st.session_state.seal_verified
    if not seal_ok:
        st.markdown(
            f'<div style="background:{CRIMSON_SEAL}22; border:1px solid {CRIMSON_SEAL}; '
            f'border-radius:6px; padding:0.6rem 1rem; margin:0.5rem 0;">'
            f'<span style="font-family:IBM Plex Mono,monospace; color:{CRIMSON_SEAL}; '
            f'font-size:0.85rem;">'
            f"Chain verification failed: {len(issues)} integrity issue(s) detected "
            f"in the operational log.</span></div>",
            unsafe_allow_html=True,
        )
        for issue in issues[:5]:
            st.markdown(
                f'<div style="font-family:IBM Plex Mono,monospace; font-size:0.8rem; '
                f'color:{CRIMSON_SEAL}; padding:0.15rem 0 0.15rem 1rem;">'
                f'Line {issue.get("line", "?")}: {issue.get("issue", "unknown")}</div>',
                unsafe_allow_html=True,
            )

    # ── Section 4: Chain visualization (operational log only) ────
    if "Operational" in log_choice and audit_path.exists():
        op_lines = audit_path.read_text(encoding="utf-8").splitlines()
        op_entries = []
        for line in op_lines:
            try:
                op_entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue

        broken_at = None
        if not seal_ok and issues:
            first_issue_line = issues[0].get("line", len(op_entries) + 1)
            broken_at = first_issue_line - 1

        st.markdown(
            chain_svg_html(op_entries, broken_at),
            unsafe_allow_html=True,
        )

    # ── Section 5: Log entries table (themed) ────────────────────
    if entries:
        styled_html = _render_log_table(entries)
        st.markdown(styled_html, unsafe_allow_html=True)
        st.download_button(
            settings.DOWNLOAD_AUDIT_LABEL,
            active_path.read_text(encoding="utf-8"),
            active_path.name,
            settings.JSONL_MIME_TYPE,
        )
    else:
        st.markdown(
            '<div class="empty-state">No entries yet in this chronicle.</div>',
            unsafe_allow_html=True,
        )


def _on_drug_example_change():
    """Sync the quick-pick selectbox value into the text_input widget key.

    Fires BEFORE the next script rerun, so writing to session_state["drug_input"]
    is safe — the text_input has not yet been instantiated in that run.
    """
    selected = st.session_state.get("drug_example", "")
    if selected:
        st.session_state["drug_input"] = selected


# ══════════════════════════════════════════════════════════════════
# GLOBAL CHROME — header, tabs, layout
# ══════════════════════════════════════════════════════════════════
def main():
    init_state()
    inject_theme()

    predictor = SAEPredictor()

    # ── Cold-start notice ────────────────────────────────────────
    st.markdown(
        '<div class="cold-start-banner">'
        "The court is convening &mdash; first load takes about a minute.</div>",
        unsafe_allow_html=True,
    )

    # ── Header ───────────────────────────────────────────────────
    st.markdown(
        f'<div style="display:flex; align-items:baseline; gap:0.8rem; margin-bottom:0.2rem;">'
        f'<span style="font-family:Cormorant Garamond,serif; font-weight:700; '
        f'font-size:1.8rem; color:{REGAL_GOLD};">&#9884; THE SOVEREIGN\'S LEDGER</span>'
        f'<span style="font-family:Spectral,serif; font-style:italic; '
        f'color:{PARCHMENT}88; font-size:0.9rem;">AE Severity Tribunal</span>'
        f"</div>",
        unsafe_allow_html=True,
    )

    # ── Compact controls bar ─────────────────────────────────────
    c1, c2, c3, c4 = st.columns([3, 2, 2, 1])
    with c1:
        drug_name = st.text_input(
            "Drug name",
            key="drug_input",
            label_visibility="collapsed",
            placeholder="Drug name...",
        )
    with c2:
        st.selectbox(
            "Examples", [""] + settings.EXAMPLE_DRUGS, index=0,
            key="drug_example",
            label_visibility="collapsed",
            on_change=_on_drug_example_change,
        )
    with c3:
        threshold = st.slider(
            "Threshold",
            0.01, 0.99,
            st.session_state.get("threshold", settings.PREDICTION_THRESHOLD),
            label_visibility="collapsed",
        )
        st.session_state["threshold"] = threshold
    with c4:
        ready = predictor.is_ready()
        status_color = VERDIGRIS if ready else CRIMSON_SEAL
        status_text = "Model Ready" if ready else "Not Trained"
        st.markdown(
            f'<div style="padding:0.5rem 0.8rem; border-radius:6px; background:{status_color}33; '
            f'border:1px solid {status_color}; color:{status_color}; text-align:center; '
            f'font-family:IBM Plex Mono,monospace; font-size:0.8rem; margin-top:0.3rem;">'
            f"{status_text}</div>",
            unsafe_allow_html=True,
        )

    # ── Ensemble weight display (if ready) ───────────────────────
    if ready:
        try:
            weights = json.loads(settings.ENSEMBLE_WEIGHTS_PATH.read_text(encoding="utf-8"))
            st.markdown(
                f'<p style="font-family:IBM Plex Mono,monospace; font-size:0.75rem; '
                f'color:{PARCHMENT}66; margin:0;">'
                f"RF weight: {weights['rf']:.2f} | XGB weight: {weights['xgb']:.2f} | "
                f"Mode: {settings.INGESTOR_MODE.upper()}</p>",
                unsafe_allow_html=True,
            )
        except Exception:
            pass

    st.markdown("")

    # ── Three Chambers ───────────────────────────────────────────
    tabs = st.tabs(["Convene the Court", "Bring the Petition", "The Royal Chronicle"])

    with tabs[0]:
        chamber_train(drug_name)

    with tabs[1]:
        chamber_predict(drug_name)

    with tabs[2]:
        chamber_audit()


if __name__ == "__main__":
    main()
