"""
AI-Based Scrum Bottleneck & Sprint Risk Detector
Main Streamlit Application (Presentation Layer)

Orchestrates UI workflow; business logic lives in core/ and utils/ modules.
This module is presentation-only: it reads analysis results and renders them.
It performs no analytics and changes no computed value.
"""

import time
from datetime import datetime

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from core.analysis_service import build_metrics_summary, run_sprint_analysis
from core.ai_assessment import build_ai_assessment
from core.decision_fusion import fuse_decision
from core.ml_features import FEATURE_COLUMNS
from core.data_processor import (
    apply_column_mapping,
    auto_apply_column_mapping,
    load_data,
    suggest_column_mapping,
    validate_data,
)
from utils.export_handler import export_analysis_pdf, export_metrics_csv
from utils.file_handler import get_sample_data_path
from utils.logging_config import get_logger
from utils.history_storage import (
    clear_sprint_history,
    get_trend_data,
    load_sprint_history,
    save_sprint_analysis,
)
from utils.visualizations import (
    plot_blocked_pie,
    plot_completion_ratio_pie,
    plot_historical_completion_trend,
    plot_historical_health_trend,
    plot_historical_risk_trend,
    plot_historical_velocity_trend,
    plot_sprint_stage_distribution,
    plot_story_points_distribution,
    plot_task_status_distribution,
)


from core.config import (
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_RED,
    COLOR_YELLOW,
    HEALTH_SCORE_EXCELLENT,
    HEALTH_SCORE_GOOD,
)

logger = get_logger()


st.set_page_config(
    page_title="Scrum Risk Detector",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------- #
# Design system
# --------------------------------------------------------------------------- #
# Status name -> (text/accent color, soft background). One palette, used
# consistently across every card, badge, and chart for visual coherence.
PALETTE = {
    'green':  ('#15803d', '#e7f4ec'),
    'orange': ('#b45309', '#fbeede'),
    'red':    ('#b91c1c', '#fbeaea'),
    'blue':   ('#1d4ed8', '#e8effc'),
    'gray':   ('#566573', '#eef1f4'),
}

st.markdown(
    """
    <style>
    :root {
        --card:#ffffff; --border:#e6e8eb; --text:#1f2933; --muted:#6b7480;
    }
    .block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1320px; }
    .app-head { border-bottom:1px solid var(--border); padding-bottom:.85rem; margin-bottom:.4rem; }
    .app-title { font-size:1.7rem; font-weight:800; color:var(--text); margin:0; letter-spacing:-.01em; }
    .app-sub { font-size:.95rem; color:var(--muted); margin:.2rem 0 0 0; }
    .status-bar { display:flex; gap:.5rem; flex-wrap:wrap; margin:.7rem 0 .4rem 0; }
    .status-chip { font-size:.8rem; color:var(--muted); background:#f4f6f8;
        border:1px solid var(--border); border-radius:7px; padding:.22rem .65rem; }
    .status-chip b { color:var(--text); font-weight:600; }
    .sec-head { margin:1.7rem 0 .9rem 0; border-bottom:1px solid var(--border); padding-bottom:.35rem; }
    .sec-title { font-size:1.15rem; font-weight:700; color:var(--text);
        border-left:4px solid #1d4ed8; padding-left:.6rem; }
    .sec-sub { font-size:.85rem; color:var(--muted); margin-top:.25rem; padding-left:.66rem; }
    .kpi-card { background:var(--card); border:1px solid var(--border); border-left:4px solid #566573;
        border-radius:10px; padding:.8rem 1rem; min-height:108px; }
    .kpi-label { font-size:.72rem; font-weight:700; color:var(--muted);
        text-transform:uppercase; letter-spacing:.05em; }
    .kpi-value { font-size:1.9rem; font-weight:800; color:var(--text); line-height:1.15; margin-top:.12rem; }
    .kpi-sub { font-size:.82rem; color:var(--muted); margin-top:.12rem; }
    .kpi-delta { font-size:.82rem; font-weight:700; margin-top:.18rem; }
    .badge { display:inline-block; font-size:.78rem; font-weight:700;
        padding:.13rem .65rem; border-radius:999px; margin-right:.3rem; }
    .hero { border:1px solid var(--border); border-radius:12px; padding:1.1rem 1.3rem;
        background:#fbfcfe; border-left:6px solid #566573; }
    .hero-label { font-size:.74rem; font-weight:700; color:var(--muted);
        text-transform:uppercase; letter-spacing:.05em; }
    .hero-value { font-size:1.7rem; font-weight:800; margin:.15rem 0 .45rem 0; }
    .infocard { border:1px solid var(--border); border-radius:10px; padding:.85rem 1.05rem;
        background:var(--card); }
    .infocard .lbl { font-size:.74rem; font-weight:700; color:var(--muted);
        text-transform:uppercase; letter-spacing:.05em; margin-bottom:.35rem; }
    .welcome { border:1px solid var(--border); border-radius:14px; padding:1.8rem 2rem;
        background:linear-gradient(180deg,#fbfcff,#f3f7fc); }
    .welcome h2 { margin:0 0 .3rem 0; font-size:1.5rem; color:var(--text); }
    .welcome p { margin:0; color:var(--muted); font-size:1rem; }
    .feature-card { border:1px solid var(--border); border-radius:10px; padding:1rem 1.1rem;
        background:var(--card); min-height:158px; }
    .feature-card h4 { margin:.15rem 0 .4rem 0; font-size:1rem; color:var(--text); }
    .feature-card p { margin:0; font-size:.88rem; color:var(--muted); line-height:1.45; }
    .rec-card { border:1px solid var(--border); border-radius:10px; padding:.7rem .95rem;
        background:var(--card); margin-bottom:.55rem; }
    section[data-testid="stSidebar"] .sb-h { font-size:.74rem; font-weight:800; color:#6b7480;
        text-transform:uppercase; letter-spacing:.06em; margin:.2rem 0 .1rem 0; }
    </style>
    """,
    unsafe_allow_html=True,
)


def init_session_state() -> None:
    """Initialize Streamlit session state keys used across the app."""
    defaults = {
        'analysis_complete': False,
        'original_df': None,
        'mapping_complete': False,
        'saved_mappings': {},
        'current_analysis': None,
        'current_sprint_name': 'Sprint',
        'last_uploaded_file': None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# --------------------------------------------------------------------------- #
# Presentation helpers (no business logic)
# --------------------------------------------------------------------------- #
def section_header(title: str, subtitle: str = "") -> None:
    """Render a styled section header with an optional subtitle."""
    sub = f'<div class="sec-sub">{subtitle}</div>' if subtitle else ''
    st.markdown(
        f'<div class="sec-head"><div class="sec-title">{title}</div>{sub}</div>',
        unsafe_allow_html=True,
    )


def badge(text: str, status: str) -> str:
    """Return HTML for a colored pill badge."""
    color, bg = PALETTE.get(status, PALETTE['gray'])
    return f'<span class="badge" style="color:{color};background:{bg}">{text}</span>'


def kpi_card(container, label, value, sub="", status="blue", tooltip="", delta=None) -> None:
    """Render a single KPI card with a status accent and optional delta."""
    color, _ = PALETTE.get(status, PALETTE['gray'])
    delta_html = ""
    if delta is not None:
        dcolor = PALETTE['green'][0] if delta >= 0 else PALETTE['red'][0]
        arrow = "▲" if delta >= 0 else "▼"
        delta_html = f'<div class="kpi-delta" style="color:{dcolor}">{arrow} {delta:+.1f}</div>'
    sub_html = f'<div class="kpi-sub" style="color:{color}">{sub}</div>' if sub else ''
    container.markdown(
        f'<div class="kpi-card" style="border-left-color:{color}" title="{tooltip}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'{sub_html}{delta_html}</div>',
        unsafe_allow_html=True,
    )


def _risk_status(level: str) -> str:
    return {'High': 'red', 'Medium': 'orange', 'Low': 'green'}.get(level, 'gray')


def _health_status(score: float) -> str:
    if score >= HEALTH_SCORE_EXCELLENT:
        return 'green'
    if score >= HEALTH_SCORE_GOOD:
        return 'orange'
    return 'red'


def _confidence_status(level: str) -> str:
    return {'High': 'green', 'Medium': 'orange', 'Low': 'gray'}.get(level, 'gray')


def _agreement_status(text: str) -> str:
    return {'Agreement': 'green', 'Disagreement': 'orange', 'ML Unavailable': 'gray'}.get(text, 'gray')


def _completion_status(ratio: float) -> str:
    return 'green' if ratio >= 0.8 else 'orange' if ratio >= 0.6 else 'red'


def _blocked_status(ratio: float) -> str:
    return 'red' if ratio > 0.3 else 'orange' if ratio > 0.15 else 'green'


def get_health_score_description(score: float) -> str:
    """Return human-readable health score description."""
    if score >= HEALTH_SCORE_EXCELLENT:
        return "Excellent — sprint is performing very well"
    if score >= HEALTH_SCORE_GOOD:
        return "Good — on track with minor improvements needed"
    return "Needs Attention — sprint requires immediate attention"


def get_risk_level_description(risk_level: str, risk_factors: list) -> str:
    """Return human-readable risk level explanation."""
    if risk_level == "High":
        factors_text = ", ".join(risk_factors[:2]) if risk_factors else "multiple issues"
        return (
            f"This sprint shows a **High Risk** level due to {factors_text}. "
            "Immediate action is recommended."
        )
    if risk_level == "Medium":
        factors_text = ", ".join(risk_factors[:1]) if risk_factors else "some concerns"
        return (
            f"This sprint shows a **Medium Risk** level with {factors_text}. "
            "Monitor progress closely."
        )
    return (
        "This sprint shows a **Low Risk** level. "
        "The sprint is progressing well with minimal concerns."
    )


def get_bottleneck_description(stage: str, severity: str) -> str:
    """Return human-readable bottleneck explanation."""
    if stage == "None":
        return "No significant bottlenecks detected. Task distribution across stages appears balanced."
    if severity == "High":
        return (
            f"The **{stage}** stage is a critical bottleneck with high task concentration. "
            "This may be significantly impacting sprint velocity."
        )
    if severity == "Medium":
        return (
            f"The **{stage}** stage shows elevated task concentration. "
            "Consider reviewing processes in this stage."
        )
    return (
        f"The **{stage}** stage shows minor bottleneck characteristics. "
        "Monitor this stage to prevent further issues."
    )


def _selectbox_index(options: list, preferred: str) -> int:
    """Return the index of preferred value in options, or 0."""
    if preferred and preferred in options:
        return options.index(preferred)
    return 0


def _as_float(value, default: float = 0.0) -> float:
    """Coerce a value to float for display, tolerating strings/None."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def render_app_header() -> "st.delta_generator.DeltaGenerator":
    """Render the compact dashboard header and return a placeholder for the status bar."""
    st.markdown(
        '<div class="app-head">'
        '<div class="app-title">AI-Based Scrum Bottleneck &amp; Sprint Risk Detector</div>'
        '<div class="app-sub">Explainable, ML-assisted decision support for Scrum sprint health, '
        'risk, and bottlenecks.</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    return st.empty()


def render_status_bar(placeholder, sprint_name: str, status_text: str, status_kind: str) -> None:
    """Fill the header status bar with sprint, analysis status, and timestamp chips."""
    color, _ = PALETTE.get(status_kind, PALETTE['gray'])
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    placeholder.markdown(
        '<div class="status-bar">'
        f'<span class="status-chip">Sprint: <b>{sprint_name}</b></span>'
        f'<span class="status-chip">Status: <b style="color:{color}">{status_text}</b></span>'
        f'<span class="status-chip">Updated: <b>{timestamp}</b></span>'
        '</div>',
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
# Data ingestion helpers (unchanged logic)
# --------------------------------------------------------------------------- #
def show_column_mapping_ui(original_df: pd.DataFrame, file_key: str) -> pd.DataFrame | None:
    """
    Display column mapping UI with auto-suggestions and session persistence.

    Args:
        original_df: Uploaded DataFrame with source column names.
        file_key: Unique key (file name) for remembering mappings.

    Returns:
        Mapped DataFrame or None if mapping is incomplete.
    """
    section_header("Column Mapping",
                   "Match your file's columns to the system fields. Mappings are remembered this session.")
    st.info(
        "Your file uses different column names. Map each field below. "
        "Mappings are remembered for this file during the session."
    )

    with st.expander("View Your CSV Structure", expanded=False):
        st.write(f"**Found {len(original_df.columns)} columns:**")
        st.write(", ".join(original_df.columns.tolist()))
        st.dataframe(original_df.head(), use_container_width=True)

    suggestions = suggest_column_mapping(list(original_df.columns))
    available_columns = [''] + list(original_df.columns)

    col1, col2 = st.columns(2)

    field_config = [
        ('task_id', 'Task ID *', col1),
        ('status', 'Status *', col1),
        ('story_points', 'Story Points *', col1),
        ('assignee', 'Assignee *', col1),
        ('created_date', 'Created Date *', col2),
        ('completed_date', 'Completed Date (Optional)', col2),
        ('blocked', 'Blocked *', col2),
        ('stage', 'Stage *', col2),
    ]

    selections: dict[str, str] = {}
    for field, label, column in field_config:
        with column:
            selections[field] = st.selectbox(
                label,
                options=available_columns,
                index=_selectbox_index(available_columns, suggestions.get(field, '')),
                key=f"map_{file_key}_{field}",
                help=f"Map to system field: {field}",
            )

    required_fields = [
        'task_id', 'status', 'story_points', 'assignee',
        'created_date', 'blocked', 'stage',
    ]
    missing = [f for f in required_fields if not selections[f]]
    if missing:
        st.warning(f"Please map all required fields: {', '.join(missing)}")
        return None

    mapping = {field: selections[field] for field in selections if selections[field]}
    st.session_state.saved_mappings[file_key] = mapping

    mapped_df = apply_column_mapping(original_df, mapping)
    st.success("Column mapping complete.")
    with st.expander("Preview Mapped Data", expanded=False):
        st.dataframe(mapped_df.head(), use_container_width=True)

    return mapped_df


def resolve_dataframe(df: pd.DataFrame, file_key: str) -> pd.DataFrame | None:
    """
    Validate and map columns if needed; uses saved session mappings when available.

    Args:
        df: Raw uploaded DataFrame.
        file_key: File name used as mapping cache key.

    Returns:
        Mapped valid DataFrame or None if mapping is pending.
    """
    is_valid, _ = validate_data(df)
    if is_valid:
        return df

    if file_key in st.session_state.saved_mappings:
        mapped = apply_column_mapping(df, st.session_state.saved_mappings[file_key])
        is_valid, missing = validate_data(mapped)
        if is_valid:
            return mapped

    mapped_df = show_column_mapping_ui(df, file_key)
    return mapped_df


def process_file_to_history(uploaded_file, sprint_label: str) -> bool:
    """
    Load, map, analyze, and save a single file to sprint history.

    Uses automatic column mapping for batch imports.

    Args:
        uploaded_file: Streamlit uploaded file object.
        sprint_label: Name to store in history.

    Returns:
        bool: True if analysis was saved successfully.
    """
    try:
        df = load_data(uploaded_file)
        is_valid, _ = validate_data(df)
        if not is_valid:
            df = auto_apply_column_mapping(df)
        analysis = run_sprint_analysis(df)
        metrics = build_metrics_summary(analysis, sprint_label)
        save_sprint_analysis(
            sprint_label,
            metrics,
            analysis.get('recommendations', []),
        )
        return True
    except ValueError as exc:
        logger.warning("Batch import rejected '%s': %s", sprint_label, exc)
        st.sidebar.error(f"{sprint_label}: {exc}")
        return False
    except Exception as exc:
        logger.error("Batch import failed for '%s': %s", sprint_label, exc)
        st.sidebar.error(f"{sprint_label}: Unexpected error — {exc}")
        return False


# --------------------------------------------------------------------------- #
# Dashboard sections
# --------------------------------------------------------------------------- #
def render_overview(analysis: dict) -> None:
    """Render the Overview section with headline KPI cards."""
    section_header("Overview", "Headline indicators for the current sprint at a glance.")
    features = analysis['features']

    health = analysis['health_score']
    completion = features.get('completion_ratio', 0.0)
    blocked = features.get('blocked_ratio', 0.0)
    band = ("Excellent" if health >= HEALTH_SCORE_EXCELLENT
            else "Good" if health >= HEALTH_SCORE_GOOD else "Needs Attention")

    col1, col2, col3, col4 = st.columns(4)
    kpi_card(col1, "Health Score", f"{health:.1f}", band, _health_status(health),
             get_health_score_description(health))
    kpi_card(col2, "Risk Level", analysis['risk_level'], f"Risk score {analysis['risk_score']:.1f}",
             _risk_status(analysis['risk_level']), "Authoritative rule-based risk classification")
    kpi_card(col3, "Completion", f"{completion:.1%}", "Story points completed",
             _completion_status(completion), "Completed ÷ total story points")
    kpi_card(col4, "Blocked Ratio", f"{blocked:.1%}", "Tasks blocked",
             _blocked_status(blocked), "Blocked ÷ total tasks")


def render_decision_support(
    analysis: dict,
    fused: dict,
    ml_result: dict,
    importance: dict,
    performance: dict,
) -> None:
    """
    Render the unified Decision Support section.

    Consolidates the rule-engine result, ML prediction, agreement, fused
    confidence, the decision-fusion output, the executive recommendation, the
    model's feature importance, and runtime/model performance information.
    """
    section_header("Decision Support",
                   "The unified verdict — rule engine, Explainable AI, and ML combined.")

    # Hero summary card — the final, authoritative decision.
    final = fused['final_risk_level']
    color, _bg = PALETTE[_risk_status(final)]
    badges = (
        badge(fused['agreement_status'], _agreement_status(fused['agreement_status']))
        + badge(f"Confidence: {fused['overall_confidence']}",
                _confidence_status(fused['overall_confidence']))
    )
    st.markdown(
        f'<div class="hero" style="border-left-color:{color}">'
        f'<div class="hero-label">Final Decision — Rule Engine (authoritative)</div>'
        f'<div class="hero-value" style="color:{color}">{final} Risk</div>'
        f'<div>{badges}</div>'
        f'<div class="kpi-sub" style="margin-top:.55rem">{fused["final_decision"]}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    if fused.get('notes'):
        st.caption(fused['notes'])

    st.write("")
    col1, col2, col3, col4 = st.columns(4)
    kpi_card(col1, "Rule Engine Risk", fused['rule_risk'], "Authoritative",
             _risk_status(fused['rule_risk']), "Primary source of truth")
    kpi_card(col2, "ML Prediction", fused['ml_risk'] or "N/A", "Advisory",
             _risk_status(fused['ml_risk']) if fused['ml_risk'] else 'gray', "Secondary opinion")
    kpi_card(col3, "Agreement", fused['agreement_status'], "Rule vs ML",
             _agreement_status(fused['agreement_status']))
    kpi_card(col4, "Overall Confidence", fused['overall_confidence'], "Fused",
             _confidence_status(fused['overall_confidence']))

    st.write("")
    with st.container(border=True):
        st.markdown("**Executive Recommendation**")
        st.markdown(fused['unified_recommendation'])

    st.markdown("**ML Feature Importance**")
    if importance.get('available'):
        ranking = importance['ranking']
        importance_df = pd.DataFrame(
            [
                {
                    'Feature': item['feature'],
                    'Importance %': item['percent'],
                    'Meaning': item['meaning'],
                }
                for item in ranking
            ]
        )
        st.dataframe(
            importance_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                'Importance %': st.column_config.ProgressColumn(
                    'Importance %', min_value=0, max_value=100, format="%.1f%%"
                ),
            },
        )
        st.caption(importance['explanation'])
    else:
        st.caption(importance.get('message', 'Feature importance unavailable.'))

    with st.expander("Performance & Model Info"):
        perf1, perf2, perf3 = st.columns(3)
        kpi_card(perf1, "Analysis Time", f"{performance['analysis_time_ms']:.0f} ms")
        kpi_card(perf2, "Prediction Time", f"{performance['prediction_time_ms']:.0f} ms")
        kpi_card(perf3, "Tasks Analyzed", str(performance['num_tasks']))
        perf4, perf5, perf6 = st.columns(3)
        kpi_card(perf4, "Features", str(performance['num_features']))
        kpi_card(perf5, "Model Version", performance['model_version'])
        kpi_card(perf6, "Training Date", str(performance['model_trained_at']))


def render_ai_insights(ai: dict) -> None:
    """
    Render the Explainable AI insights panel.

    Displays the interpretive decision-support layer — executive summary, overall
    condition, confidence, root causes, key insights, and prioritized explainable
    recommendations. This panel only interprets analytics results; it does not
    change any computed metric.
    """
    section_header("AI Assessment",
                   "Natural-language interpretation of the analytics — every statement is metric-backed.")

    top1, top2 = st.columns(2)
    kpi_card(top1, "Overall Condition", ai['overall_condition'], "AI assessment",
             _risk_status('Low') if ai['overall_condition'] == 'On Track'
             else 'orange' if ai['overall_condition'] == 'Needs Attention' else 'red')
    kpi_card(top2, "AI Confidence", ai['confidence'], "Consistency of analytics",
             _confidence_status(ai['confidence']), ai['confidence_rationale'])

    with st.container(border=True):
        st.markdown("**Executive Summary**")
        st.markdown(ai['executive_summary'])

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown("**Root Causes**")
            if ai['root_causes']:
                for cause in ai['root_causes']:
                    st.markdown(
                        f"- **{cause['factor']}** — {cause['explanation']} "
                        f"_({cause['metric']})_"
                    )
            else:
                st.markdown("- No dominant root cause identified.")
    with right:
        with st.container(border=True):
            st.markdown("**Key Insights**")
            for insight in ai['key_insights']:
                st.markdown(f"- {insight}")

    st.markdown("**Recommended Actions**")
    for rec in ai['recommendations']:
        pr_status = {'High': 'red', 'Medium': 'orange', 'Low': 'gray'}.get(rec['priority'], 'gray')
        st.markdown(
            f'<div class="rec-card">{badge(rec["priority"] + " priority", pr_status)} '
            f'<b>{rec["action"]}</b><br/>'
            f'<span class="kpi-sub"><i>Reason:</i> {rec["reason"]}<br/>'
            f'<i>Expected impact:</i> {rec["expected_impact"]}</span></div>',
            unsafe_allow_html=True,
        )

    with st.expander("Full AI Sprint Assessment"):
        st.markdown(ai['assessment'])


def render_ml_prediction(analysis: dict, ml_result: dict) -> None:
    """
    Render the supplementary Machine Learning risk prediction section.

    Shows the ML-predicted risk, prediction confidence, the authoritative
    rule-based risk, and whether the two agree. The rule engine remains the
    primary decision-support result; the ML output is a secondary predictive
    opinion. Degrades gracefully when no model is available.
    """
    section_header("Machine Learning Prediction",
                   "Advisory Decision Tree opinion — the rule engine remains authoritative.")
    rule_risk = analysis.get('risk_level', 'Unknown')

    if not ml_result.get('model_available'):
        st.info(ml_result.get('message', 'ML model is not available.'))
        st.caption(f"Rule-based risk (authoritative): **{rule_risk}**")
        return

    predicted = ml_result.get('predicted_risk', 'Unknown')
    confidence = ml_result.get('confidence')
    agree = predicted == rule_risk

    col1, col2, col3 = st.columns(3)
    kpi_card(col1, "Predicted Risk (ML)", predicted, "Advisory", _risk_status(predicted))
    kpi_card(col2, "Prediction Confidence",
             f"{confidence:.0%}" if isinstance(confidence, (int, float)) else "N/A",
             "Model certainty", 'blue')
    kpi_card(col3, "Rule-Based Risk", rule_risk, "Authoritative", _risk_status(rule_risk))

    st.write("")
    if agree:
        st.success(f"Rule engine and ML model agree: **{rule_risk}** risk.")
    else:
        st.warning(
            f"ML predicts **{predicted}** while the rule engine reports **{rule_risk}**. "
            "The ML prediction is supplementary — the rule-based engine remains the "
            "authoritative decision-support result."
        )

    probabilities = ml_result.get('probabilities') or {}
    if probabilities:
        st.markdown("**Class probabilities**")
        prob_df = pd.DataFrame(
            [{'Risk Level': label, 'Probability': prob * 100}
             for label, prob in probabilities.items()]
        ).sort_values('Probability', ascending=False)
        st.dataframe(
            prob_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                'Probability': st.column_config.ProgressColumn(
                    'Probability', min_value=0.0, max_value=100.0, format="%.0f%%"
                ),
            },
        )

    trained_at = ml_result.get('model_trained_at')
    caption = (
        "Secondary predictive opinion (Decision Tree). "
        "The rule engine is the primary source of truth."
    )
    if trained_at:
        caption += f" Model trained: {trained_at}."
    st.caption(caption)


def render_sprint_metrics(analysis: dict) -> None:
    """Render detailed sprint metrics table and health breakdown."""
    section_header("Sprint Metrics", "Detailed figures and progress against the sprint commitment.")
    features = analysis['features']

    col1, col2 = st.columns(2)
    with col1:
        metrics_data = {
            "Metric": [
                "Total Story Points",
                "Completed Story Points",
                "Velocity (Completed SP)",
                "Total Tasks",
                "Completed Tasks",
                "Blocked Tasks",
                "Work in Progress",
                "Average Completion Time (days)",
            ],
            "Value": [
                features.get('total_story_points', 0),
                features.get('completed_story_points', 0),
                features.get('velocity', 0),
                features.get('total_tasks', 0),
                features.get('completed_tasks', 0),
                features.get('blocked_tasks', 0),
                features.get('work_in_progress', 0),
                f"{features.get('average_completion_time', 0):.1f}",
            ],
        }
        st.dataframe(
            pd.DataFrame(metrics_data),
            use_container_width=True,
            hide_index=True,
            column_config={
                'Metric': st.column_config.TextColumn('Metric', width='large'),
                'Value': st.column_config.TextColumn('Value', width='small'),
            },
        )

    with col2:
        with st.container(border=True):
            st.markdown("**Sprint Health Breakdown**")
            st.progress(min(features.get('completion_ratio', 0.0), 1.0), text="Completion Progress")
            st.progress(max(0.0, 1.0 - features.get('blocked_ratio', 0.0)), text="Unblocked Tasks Ratio")
            velocity_ratio = (
                features.get('velocity', 0) / features.get('total_story_points', 1)
                if features.get('total_story_points', 0) > 0 else 0
            )
            st.progress(min(velocity_ratio, 1.0), text="Velocity Progress")


def render_risk_analysis(analysis: dict) -> None:
    """Render risk analysis section."""
    section_header("Risk Analysis", "Why the sprint earned its risk rating, and the contributing factors.")
    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown(get_risk_level_description(
            analysis['risk_level'], analysis['risk_factors']
        ))
        if analysis['risk_factors']:
            st.markdown("**Identified Risk Factors:**")
            for factor in analysis['risk_factors']:
                st.markdown(f"- {factor}")
        else:
            st.info("No significant risk factors detected.")

    with col2:
        risk_color = {
            'High': COLOR_RED,
            'Medium': COLOR_YELLOW,
            'Low': COLOR_GREEN,
        }.get(analysis['risk_level'], COLOR_BLUE)

        fig, ax = plt.subplots(figsize=(6, 1.8))
        fig.set_facecolor('white')
        score = analysis['risk_score']
        ax.barh(['Risk'], [100], color='#eef1f4', height=0.5)  # track
        ax.barh(['Risk'], [score], color=risk_color, height=0.5)  # value
        ax.set_xlim(0, 100)
        ax.set_yticks([])
        for spine in ('top', 'right', 'left'):
            ax.spines[spine].set_visible(False)
        ax.spines['bottom'].set_color('#e6e8eb')
        ax.tick_params(colors='#6b7480', labelsize=9, length=0)
        ax.set_title(f"Risk Score: {score:.1f} / 100", fontsize=12, fontweight='bold',
                     color='#1f2933', loc='left', pad=10)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


def render_bottleneck_analysis(analysis: dict, df_clean: pd.DataFrame) -> None:
    """Render bottleneck analysis with stage chart."""
    section_header("Bottleneck Analysis", "The workflow stage most responsible for stalled work.")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown(get_bottleneck_description(
            analysis['bottleneck_stage'], analysis['bottleneck_severity']
        ))
        if analysis['bottleneck_stage'] != "None":
            mcol1, mcol2 = st.columns(2)
            sev_status = {'High': 'red', 'Medium': 'orange', 'Low': 'orange'}.get(
                analysis['bottleneck_severity'], 'gray')
            kpi_card(mcol1, "Bottleneck Stage", analysis['bottleneck_stage'], "", 'blue')
            kpi_card(mcol2, "Severity", analysis['bottleneck_severity'], "", sev_status)

    with col2:
        fig = plot_sprint_stage_distribution(df_clean)
        st.pyplot(fig)
        plt.close(fig)


def render_recommendations(analysis: dict) -> None:
    """Render actionable recommendations."""
    section_header("Recommendations", "Prioritized, metric-driven actions for the team.")
    recommendations = analysis.get('recommendations', [])
    if recommendations:
        for index, rec in enumerate(recommendations, 1):
            st.markdown(
                f'<div class="rec-card">{badge(str(index), "blue")} {rec}</div>',
                unsafe_allow_html=True,
            )
    else:
        st.info("No specific recommendations at this time.")


def render_visualizations(analysis: dict, df_clean: pd.DataFrame) -> None:
    """Render matplotlib visual analysis charts."""
    section_header("Visual Analysis", "Distribution of tasks, story points, completion, and blockers.")
    features = analysis['features']

    row1_col1, row1_col2 = st.columns(2)
    with row1_col1:
        fig = plot_task_status_distribution(df_clean)
        st.pyplot(fig)
        plt.close(fig)
    with row1_col2:
        fig = plot_story_points_distribution(df_clean)
        st.pyplot(fig)
        plt.close(fig)

    row2_col1, row2_col2 = st.columns(2)
    with row2_col1:
        fig = plot_completion_ratio_pie(features)
        if fig:
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("No story points data available for completion chart.")
    with row2_col2:
        fig = plot_blocked_pie(features)
        if fig:
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("No task data available for blocked chart.")


def render_historical_comparison() -> None:
    """Render historical sprint trend comparison from file storage."""
    section_header("Historical Comparison", "Trends across previously analyzed sprints.")
    history = load_sprint_history()

    if len(history) < 2:
        if history:
            st.info(
                f"**{history[0].get('sprint_name', 'Unknown')}** is the only stored sprint. "
                "Analyze at least **two sprints** to unlock trend comparison."
            )
        else:
            st.info(
                "No sprint history yet. Each completed analysis is saved automatically — "
                "analyze **two or more sprints** to see trends here."
            )
        return

    trend = get_trend_data()
    st.caption(f"Comparing {len(history)} stored sprint analyses.")

    m1, m2, m3, m4 = st.columns(4)
    health_latest = _as_float(trend['health_scores'][-1])
    health_prev = _as_float(trend['health_scores'][-2])
    kpi_card(m1, "Latest Health Score", f"{health_latest:.1f}", "vs previous",
             _health_status(health_latest), delta=health_latest - health_prev)
    kpi_card(m2, "Latest Risk Level", trend['risk_levels'][-1], "Most recent",
             _risk_status(trend['risk_levels'][-1]))
    completion_latest = _as_float(trend['completion_ratios'][-1])
    kpi_card(m3, "Latest Completion", f"{completion_latest:.1%}", "Story points",
             _completion_status(completion_latest))
    kpi_card(m4, "Latest Velocity", f"{_as_float(trend['velocities'][-1]):.0f} SP", "Completed", 'blue')

    st.write("")
    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        fig = plot_historical_health_trend(trend['sprint_names'], trend['health_scores'])
        st.pyplot(fig)
        plt.close(fig)
    with chart_col2:
        fig = plot_historical_risk_trend(
            trend['sprint_names'], trend['risk_scores'], trend['risk_levels']
        )
        st.pyplot(fig)
        plt.close(fig)

    chart_col3, chart_col4 = st.columns(2)
    with chart_col3:
        fig = plot_historical_completion_trend(
            trend['sprint_names'], trend['completion_ratios']
        )
        st.pyplot(fig)
        plt.close(fig)
    with chart_col4:
        fig = plot_historical_velocity_trend(trend['sprint_names'], trend['velocities'])
        st.pyplot(fig)
        plt.close(fig)

    with st.expander("View Stored Sprint Records"):
        records = []
        for record in history:
            metrics = record.get('metrics', {})
            records.append({
                'Sprint': record.get('sprint_name'),
                'Saved At': record.get('saved_at'),
                'Health': metrics.get('health_score'),
                'Risk': metrics.get('risk_level'),
                'Completion': f"{metrics.get('completion_ratio', 0):.1%}",
                'Velocity': metrics.get('velocity'),
            })
        st.dataframe(pd.DataFrame(records), use_container_width=True, hide_index=True)


def render_export_section(analysis: dict, metrics: dict, sprint_name: str) -> None:
    """Render export download buttons for PDF and CSV."""
    section_header("Export", "Download the analysis for sharing or reporting.")
    col1, col2 = st.columns(2)

    with col1:
        csv_bytes = export_metrics_csv(metrics)
        st.download_button(
            label="⬇  Download Metrics (CSV)",
            data=csv_bytes,
            file_name=f"{sprint_name}_metrics.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with col2:
        pdf_bytes = export_analysis_pdf(sprint_name, analysis, metrics)
        st.download_button(
            label="⬇  Download Summary (PDF)",
            data=pdf_bytes,
            file_name=f"{sprint_name}_report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )


def render_architecture_page() -> None:
    """
    Render the presentation-friendly System Architecture page.

    Describes the layered design and the data, analytics, AI, and decision flows
    that connect the components. Read-only; shows no sprint data.
    """
    section_header("System Architecture",
                   "A layered design with a trusted rule core; AI and ML build on top of it.")

    st.markdown("#### System Layers")
    st.markdown(
        """
| Layer | Modules | Responsibility |
|-------|---------|----------------|
| Presentation | `app.py` | Streamlit UI, dashboard, architecture page |
| Service / Orchestration | `core/analysis_service.py` | Runs the analysis pipeline |
| Analytics Engines (authoritative) | `health_engine`, `risk_engine`, `bottleneck_detector`, `feature_engineering` | Rule-based scoring |
| Explainable AI | `ai_assessment`, `ai_root_cause`, `ai_recommendations`, `ai_confidence` | Interprets analytics into narrative + reasons |
| ML Preparation | `ml_features`, `ml_dataset` | Builds/validates training data |
| ML Model | `ml_synthetic`, `ml_model`, `ml_predictor` | Trains + serves the Decision Tree (advisory) |
| Decision Fusion | `decision_fusion` | Combines rule + XAI + ML into one result |
| Storage / Utilities | `utils/*`, `core/config.py` | History, export, charts, config, logging |
        """
    )

    cols = st.columns(2)
    with cols[0]:
        st.markdown("#### Data Flow")
        st.code(
            "Upload (CSV/Excel)\n"
            "  -> load_data -> column mapping -> validate -> clean_data\n"
            "  -> compute_features (SprintFeatures)",
            language="text",
        )
        st.markdown("#### Analytics Flow (authoritative)")
        st.code(
            "SprintFeatures\n"
            "  -> compute_health_score  -> health_score\n"
            "  -> compute_risk          -> risk_level / risk_score\n"
            "  -> detect_bottleneck     -> stage / severity\n"
            "  -> generate_recommendations",
            language="text",
        )
    with cols[1]:
        st.markdown("#### AI Flow (interpretive)")
        st.code(
            "analysis result\n"
            "  -> ai_confidence      -> Low / Medium / High\n"
            "  -> ai_root_cause      -> why this health / risk\n"
            "  -> ai_recommendations -> reason / impact / priority\n"
            "  -> ai_assessment      -> assessment + executive summary",
            language="text",
        )
        st.markdown("#### Decision Flow (fusion)")
        st.code(
            "Rule Engine (source of truth)  ─┐\n"
            "Explainable AI                 ─┼─> decision_fusion -> Final Decision\n"
            "ML Prediction (advisory)       ─┘                     Overall Confidence\n"
            "                                                      Agreement Status\n"
            "                                                      Unified Recommendation",
            language="text",
        )


def render_welcome() -> None:
    """Render the professional empty-state / welcome screen."""
    st.markdown(
        '<div class="welcome"><h2>Welcome to the Scrum Sprint Risk Detector</h2>'
        '<p>Upload your sprint data to receive an objective health score, a transparent '
        'risk classification, the workflow bottleneck, AI-explained reasoning, and an '
        'advisory machine-learning prediction — all on one screen.</p></div>',
        unsafe_allow_html=True,
    )

    st.write("")
    c1, c2, c3 = st.columns(3)
    c1.markdown(
        '<div class="feature-card"><h4>Transparent Analytics</h4>'
        '<p>Rule-based health, risk, and bottleneck scoring with documented, '
        'configurable thresholds — every result is reproducible.</p></div>',
        unsafe_allow_html=True,
    )
    c2.markdown(
        '<div class="feature-card"><h4>Explainable AI</h4>'
        '<p>Plain-language assessment, root causes, prioritized recommendations, '
        'and a confidence level — backed by the actual numbers.</p></div>',
        unsafe_allow_html=True,
    )
    c3.markdown(
        '<div class="feature-card"><h4>ML + Decision Fusion</h4>'
        '<p>An advisory Decision Tree prediction is fused with the rules into one '
        'verdict — the rule engine always stays authoritative.</p></div>',
        unsafe_allow_html=True,
    )

    st.write("")
    st.markdown("**Get started in three steps**")
    st.markdown(
        "1. Use the **sidebar** to upload a CSV/Excel file, or tick **Use Sample Data**.\n"
        "2. Map your columns if prompted (auto-suggested).\n"
        "3. Review the dashboard, then export a PDF or CSV report."
    )

    with st.expander("Expected Data Format"):
        st.markdown(
            """
            Required fields (or map your columns after upload):

            | Field | Description |
            |-------|-------------|
            | task_id | Unique task identifier |
            | status | To Do / In Progress / Done |
            | story_points | Numeric estimate |
            | assignee | Team member name |
            | created_date | Task creation date |
            | blocked | true/false or yes/no |
            | stage | Planning / Development / Testing |
            | completed_date | *(optional)* Completion date |
            """
        )

    render_historical_comparison()


def render_sidebar_controls():
    """
    Render the grouped sidebar control panel and return the user's selections.

    Returns:
        tuple: (uploaded_file, batch_files, use_sample, sample_choice,
                sprint_name, save_to_history)
    """
    st.sidebar.markdown('<div class="sb-h">Data Source</div>', unsafe_allow_html=True)
    with st.sidebar.container(border=True):
        uploaded_file = st.file_uploader(
            "Upload Sprint Data (CSV / Excel)",
            type=['csv', 'xlsx', 'xls'],
            help="Supports universal CSV formats with column mapping.",
        )
        use_sample = st.checkbox("Use Sample Data", value=False)
        sample_choice = st.selectbox(
            "Sample Dataset",
            [
                "sample_sprint.csv",
                "low_risk_sprint.csv",
                "medium_risk_sprint.csv",
                "high_risk_sprint.csv",
                "test_different_columns.csv",
            ],
            disabled=not use_sample,
        )

    st.sidebar.markdown('<div class="sb-h">Sprint Settings</div>', unsafe_allow_html=True)
    with st.sidebar.container(border=True):
        sprint_name = st.text_input(
            "Sprint Name",
            value="Sprint",
            help="Label used when saving to history and exports.",
        )
        save_to_history = st.checkbox("Save to Sprint History", value=True)

    st.sidebar.markdown('<div class="sb-h">History</div>', unsafe_allow_html=True)
    with st.sidebar.container(border=True):
        batch_files = st.file_uploader(
            "Import Multiple Sprints",
            type=['csv', 'xlsx', 'xls'],
            accept_multiple_files=True,
            help="Upload several sprint files to build historical comparison trends.",
        )
        analyze_batch = batch_files and st.button(
            "Analyze All Uploaded Sprints", use_container_width=True)
        if st.button("Clear Sprint History", type="secondary", use_container_width=True):
            clear_sprint_history()
            st.success("History cleared.")
            st.rerun()

    if analyze_batch:
        success_count = 0
        with st.sidebar.status("Processing sprint files..."):
            for batch_file in batch_files:
                label = batch_file.name.rsplit('.', 1)[0]
                if process_file_to_history(batch_file, label):
                    success_count += 1
        st.sidebar.success(f"Saved {success_count}/{len(batch_files)} sprint(s) to history.")
        st.rerun()

    return uploaded_file, batch_files, use_sample, sample_choice, sprint_name, save_to_history


def main() -> None:
    """Main application entry point."""
    init_session_state()

    status_placeholder = render_app_header()

    # --- Sidebar: navigation ---
    st.sidebar.markdown('<div class="sb-h">Navigation</div>', unsafe_allow_html=True)
    view = st.sidebar.radio(
        "View",
        ["Decision Dashboard", "System Architecture"],
        label_visibility="collapsed",
    )
    if view == "System Architecture":
        render_status_bar(status_placeholder, "—", "Architecture view", "gray")
        render_architecture_page()
        return

    # --- Sidebar: grouped control panel ---
    (uploaded_file, batch_files, use_sample, sample_choice,
     sprint_name, save_to_history) = render_sidebar_controls()

    # --- Load primary dataset ---
    df = None
    is_sample = False
    file_key = "sample"

    if use_sample:
        try:
            sample_path = str(
                __import__('pathlib').Path(get_sample_data_path()).parent / sample_choice
            )
            df = pd.read_csv(sample_path)
            st.sidebar.success(f"Loaded {sample_choice}")
            is_sample = True
            st.session_state.mapping_complete = True
            file_key = sample_choice
            if sprint_name == "Sprint":
                sprint_name = sample_choice.replace('.csv', '').replace('_', ' ').title()
        except Exception as exc:
            st.sidebar.error(f"Error loading sample data: {exc}")

    elif uploaded_file is not None:
        file_key = uploaded_file.name
        if st.session_state.last_uploaded_file != file_key:
            st.session_state.mapping_complete = False
            st.session_state.last_uploaded_file = file_key
        if sprint_name == "Sprint":
            sprint_name = file_key.rsplit('.', 1)[0]

        try:
            df = load_data(uploaded_file)
            st.session_state.original_df = df.copy()
            st.sidebar.success("File uploaded successfully.")
        except ValueError as exc:
            st.sidebar.error(str(exc))
            st.stop()

    if df is None:
        render_status_bar(status_placeholder, "—", "Awaiting data", "gray")
        render_welcome()
        return

    # --- Column mapping ---
    if not is_sample:
        mapped_df = resolve_dataframe(
            st.session_state.original_df if st.session_state.original_df is not None else df,
            file_key,
        )
        if mapped_df is None:
            render_status_bar(status_placeholder, sprint_name, "Mapping required", "orange")
            st.stop()
        df = mapped_df

    is_valid, missing_columns = validate_data(df)
    if not is_valid:
        render_status_bar(status_placeholder, sprint_name, "Invalid data", "red")
        st.error(f"Missing required columns: {', '.join(missing_columns)}")
        st.stop()

    # --- Run analysis pipeline ---
    analysis_time_ms = 0.0
    with st.spinner("Analyzing sprint data…"):
        try:
            analysis_start = time.perf_counter()
            analysis = run_sprint_analysis(df)
            analysis_time_ms = (time.perf_counter() - analysis_start) * 1000.0
            metrics = build_metrics_summary(analysis, sprint_name)
            st.session_state.current_analysis = analysis
            st.session_state.current_sprint_name = sprint_name
            st.session_state.analysis_complete = True

            if save_to_history:
                save_sprint_analysis(
                    sprint_name,
                    metrics,
                    analysis.get('recommendations', []),
                )
        except ValueError as exc:
            logger.warning("Sprint analysis rejected input: %s", exc)
            render_status_bar(status_placeholder, sprint_name, "Analysis failed", "red")
            st.error(str(exc))
            st.stop()
        except Exception as exc:
            logger.error("Unexpected error during analysis: %s", exc)
            render_status_bar(status_placeholder, sprint_name, "Analysis failed", "red")
            st.error(f"Unexpected error during analysis: {exc}")
            st.stop()

    df_clean = analysis['df_clean']
    ai_assessment = build_ai_assessment(analysis, sprint_name)

    # Optional ML prediction + explainability — loaded defensively so the dashboard
    # never breaks if scikit-learn or a trained model is unavailable.
    prediction_time_ms = 0.0
    try:
        from core.ml_predictor import feature_importance, predict_risk
        prediction_start = time.perf_counter()
        ml_result = predict_risk(analysis)
        prediction_time_ms = (time.perf_counter() - prediction_start) * 1000.0
        importance = feature_importance()
    except Exception as exc:
        logger.error("ML prediction unavailable: %s", exc)
        ml_result = {
            'model_available': False,
            'message': f"ML prediction unavailable: {exc}",
        }
        importance = {'available': False, 'message': 'Feature importance unavailable.'}

    fused = fuse_decision(analysis, ai_assessment, ml_result)
    performance = {
        'analysis_time_ms': analysis_time_ms,
        'prediction_time_ms': prediction_time_ms,
        'num_tasks': analysis['features'].get('total_tasks', len(df_clean)),
        'num_features': len(FEATURE_COLUMNS),
        'model_version': ml_result.get('model_version', 'N/A'),
        'model_trained_at': ml_result.get('model_trained_at', 'N/A'),
    }

    render_status_bar(status_placeholder, sprint_name, "Analysis complete", "green")

    # --- Dashboard sections ---
    render_overview(analysis)
    render_decision_support(analysis, fused, ml_result, importance, performance)
    render_ai_insights(ai_assessment)
    render_ml_prediction(analysis, ml_result)
    render_sprint_metrics(analysis)
    render_risk_analysis(analysis)
    render_bottleneck_analysis(analysis, df_clean)
    render_recommendations(analysis)
    render_visualizations(analysis, df_clean)
    render_historical_comparison()
    render_export_section(analysis, metrics, sprint_name)

    with st.expander("View Raw Data Table", expanded=False):
        st.dataframe(df_clean, use_container_width=True)


if __name__ == "__main__":
    main()
