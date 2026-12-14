"""Main Streamlit entry point and SaaS landing page for CampusPulse-AI."""

from __future__ import annotations

import streamlit as st

from database import fetch_feedback, init_db, seed_sample_feedback
from predict import load_model_metrics
from utils.analytics import compute_kpis
from utils.preprocessing import CATEGORY_LABELS
from utils.ui import inject_saas_styles, render_hero, render_kpi_card, render_sidebar_brand

st.set_page_config(
    page_title="CampusPulse-AI | Feedback Intelligence",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_saas_styles()
render_sidebar_brand()

# Initialize database schema non-destructively and seed demo records only if empty
init_db()
seed_sample_feedback()

df = fetch_feedback()
kpis = compute_kpis(df)
metrics = load_model_metrics()

render_hero(
    badge="AI-POWERED CAMPUS INTELLIGENCE",
    title="CampusPulse-AI",
    subtitle=(
        "Turn student feedback and complaints into real-time, actionable campus insights "
        "using TF-IDF vectorization, Logistic Regression classification, and interactive analytics."
    ),
)

nav_col1, nav_col2, _ = st.columns([1.3, 1.3, 2.4])
with nav_col1:
    st.page_link(
        "pages/1_Student_Portal.py",
        label="Open Student Portal",
        icon="📝",
        width="stretch",
    )
with nav_col2:
    st.page_link(
        "pages/2_Admin_Dashboard.py",
        label="Open Admin Dashboard",
        icon="📊",
        width="stretch",
    )

st.markdown("### Live Campus Pulse Snapshot")
cat_acc = (
    f"{metrics['category_model']['accuracy'] * 100:.1f}%"
    if metrics
    else "Trained"
)
sent_acc = (
    f"{metrics['sentiment_model']['accuracy'] * 100:.1f}%"
    if metrics
    else "Trained"
)

kpi_cols = st.columns(4)
with kpi_cols[0]:
    render_kpi_card(
        "Total Submissions",
        kpis["total_complaints"],
        f"{kpis['negative_count']} negative · {kpis['positive_count']} positive",
        "#6D28D9",
    )
with kpi_cols[1]:
    render_kpi_card(
        "Pending Review",
        kpis["pending_complaints"],
        f"{kpis['open_complaints']} Open · {kpis['in_review_complaints']} In Review",
        "#F59E0B",
    )
with kpi_cols[2]:
    render_kpi_card(
        "Resolved Issues",
        kpis["resolved_complaints"],
        f"{kpis['resolution_rate']}% resolution rate",
        "#10B981",
    )
with kpi_cols[3]:
    render_kpi_card(
        "ML Classifier Accuracy",
        cat_acc,
        f"Category {cat_acc} · Sentiment {sent_acc}",
        "#1E3A8A",
    )

st.markdown("### How CampusPulse-AI Works")
step_cols = st.columns(3)
steps = [
    (
        "1. Student Submission",
        "Students submit department feedback or complaints—with full privacy via optional anonymous mode—and instant input validation.",
    ),
    (
        "2. Real-Time ML Analysis",
        "Saved TF-IDF + Logistic Regression pipelines clean text, classify Sentiment (Positive/Negative/Neutral), and predict Category with confidence %.",
    ),
    (
        "3. Admin Intelligence",
        "Administrators filter complaints, inspect Plotly trends, prioritize urgent negative tickets, update resolution status, and export CSV reports.",
    ),
]
for col, (heading, body) in zip(step_cols, steps):
    with col:
        st.markdown(
            f"""
            <div class="cp-card">
                <h4 style="margin-top:0;color:#1E1B4B;">{heading}</h4>
                <p style="color:#475569;margin-bottom:0;font-size:0.93rem;">{body}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown("### Supported Campus Categories & Model Transparency")
left_col, right_col = st.columns([1.2, 1.3])
with left_col:
    st.markdown(
        """
        <div class="cp-card">
            <h4 style="margin-top:0;color:#1E1B4B;">8 Automated Complaint Categories</h4>
            <p style="color:#475569;font-size:0.92rem;">
                Every submission is automatically routed into one of eight campus domains:
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    badge_cols = st.columns(4)
    for idx, cat in enumerate(CATEGORY_LABELS):
        badge_cols[idx % 4].info(cat)

with right_col:
    if metrics:
        ds = metrics["dataset"]
        sm = metrics["sentiment_model"]
        cm = metrics["category_model"]
        st.markdown(
            f"""
            <div class="cp-card">
                <h4 style="margin-top:0;color:#1E1B4B;">Verified Model Evaluation Report</h4>
                <p style="color:#475569;font-size:0.9rem;margin-bottom:0.6rem;">
                    Evaluated on held-out test set ({ds['test_rows']} of {ds['total_rows']} labeled samples, seed={metrics['random_state']}):
                </p>
                <ul style="color:#0F172A;font-size:0.9rem;margin-bottom:0.5rem;">
                    <li><strong>Sentiment Model:</strong> {sm['accuracy']*100:.2f}% Accuracy · {sm['f1_weighted']*100:.2f}% Weighted F1</li>
                    <li><strong>Category Model:</strong> {cm['accuracy']*100:.2f}% Accuracy · {cm['f1_weighted']*100:.2f}% Weighted F1</li>
                </ul>
                <p style="color:#64748B;font-size:0.82rem;margin-bottom:0;">
                    Note: Trained on a curated 480-row student dataset; mixed-topic or sarcastic text may yield lower confidence.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.warning("Model metrics file not found. Run `python train_model.py` to view evaluation stats.")
