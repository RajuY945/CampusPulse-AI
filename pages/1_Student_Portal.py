"""Student Feedback & Complaint Submission Portal for CampusPulse-AI."""

from __future__ import annotations

import re

import streamlit as st

from database import init_db, insert_feedback
from predict import predict_feedback
from utils.preprocessing import (
    CATEGORY_LABELS,
    DEPARTMENTS,
    validate_feedback_text,
)
from utils.ui import (
    inject_saas_styles,
    render_hero,
    render_sidebar_brand,
    sentiment_pill_html,
)

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

st.set_page_config(
    page_title="Student Portal | CampusPulse-AI",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_saas_styles()
render_sidebar_brand()
init_db()

render_hero(
    badge="STUDENT FEEDBACK PORTAL",
    title="Share Your Campus Feedback",
    subtitle=(
        "Submit academic suggestions, facility issues, or general feedback. "
        "Our ML engine automatically detects sentiment and routes your ticket to the right department."
    ),
)

is_anonymous = st.checkbox(
    "Submit Anonymously (hide my name and email address)",
    value=False,
    help="When enabled, your identity is stored strictly as Anonymous.",
)

with st.form("student_complaint_form", clear_on_submit=False):
    col_left, col_right = st.columns(2)
    with col_left:
        student_name = st.text_input(
            "Student Name *",
            placeholder="e.g., Aarav Sharma" if not is_anonymous else "Hidden (Anonymous mode)",
            disabled=is_anonymous,
        )
        department = st.selectbox(
            "Department *",
            options=list(DEPARTMENTS),
        )
    with col_right:
        student_email = st.text_input(
            "Student Email *",
            placeholder="e.g., aarav@college.edu" if not is_anonymous else "Hidden (Anonymous mode)",
            disabled=is_anonymous,
        )
        selected_category = st.selectbox(
            "Feedback Category",
            options=["Auto-Detect (AI Recommended)", *CATEGORY_LABELS],
            help="Choose a category or let CampusPulse-AI detect it automatically.",
        )

    feedback_text = st.text_area(
        "Complaint / Feedback Description *",
        height=150,
        max_chars=2000,
        placeholder=(
            "Describe your experience clearly (at least 10 characters). "
            "Example: Hostel block C hot water geysers have not been working since Monday."
        ),
    )

    submitted = st.form_submit_button("Analyze & Submit Feedback", type="primary", width="stretch")

if submitted:
    errors: list[str] = []

    if not is_anonymous:
        if len(student_name.strip()) < 2:
            errors.append("Please enter your full name (at least 2 characters), or enable Anonymous mode.")
        if not EMAIL_RE.match(student_email.strip()):
            errors.append("Please enter a valid student email address (e.g., name@college.edu).")

    is_valid_text, text_msg = validate_feedback_text(feedback_text)
    if not is_valid_text:
        errors.append(text_msg)

    if errors:
        for err in errors:
            st.error(err)
    else:
        try:
            prediction = predict_feedback(feedback_text)
            ticket_id = insert_feedback(
                department=department,
                selected_category=selected_category,
                feedback_text=feedback_text,
                predicted_sentiment=prediction["sentiment"],
                sentiment_confidence=prediction["sentiment_confidence"],
                predicted_category=prediction["category"],
                category_confidence=prediction["category_confidence"],
                is_anonymous=is_anonymous,
                student_name="Anonymous" if is_anonymous else student_name.strip(),
                student_email="" if is_anonymous else student_email.strip(),
                status="Open",
            )
        except FileNotFoundError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Could not submit feedback right now: {exc}")
        else:
            st.success(
                f"Feedback #{ticket_id} submitted successfully! Saved to database and analyzed by CampusPulse-AI."
            )

            st.markdown("### Instant AI Classification Results")
            res_col1, res_col2 = st.columns(2)
            with res_col1:
                pill = sentiment_pill_html(prediction["sentiment"])
                st.markdown(
                    f"""
                    <div class="cp-card">
                        <div class="cp-kpi-label">Predicted Sentiment</div>
                        <div style="margin: 0.4rem 0;">{pill}</div>
                        <div class="cp-kpi-sub">Confidence: <strong>{prediction['sentiment_confidence']:.2f}%</strong></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with res_col2:
                st.markdown(
                    f"""
                    <div class="cp-card">
                        <div class="cp-kpi-label">Predicted Category</div>
                        <div class="cp-kpi-value" style="font-size:1.45rem;color:#5B21B6;">{prediction['category']}</div>
                        <div class="cp-kpi-sub">Confidence: <strong>{prediction['category_confidence']:.2f}%</strong> (Selected: {selected_category})</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("#### Confidence Breakdown")
            prob_col1, prob_col2 = st.columns(2)
            with prob_col1:
                st.caption("Sentiment Probabilities")
                for label, pct in prediction["sentiment_probabilities"].items():
                    st.write(f"**{label}** — {pct:.2f}%")
                    st.progress(min(max(pct / 100.0, 0.0), 1.0))
            with prob_col2:
                st.caption("Top 3 Category Probabilities")
                for label, pct in list(prediction["category_probabilities"].items())[:3]:
                    st.write(f"**{label}** — {pct:.2f}%")
                    st.progress(min(max(pct / 100.0, 0.0), 1.0))
