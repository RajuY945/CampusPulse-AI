"""Authenticated Admin Intelligence Dashboard for CampusPulse-AI."""

from __future__ import annotations

import hmac
import os

import streamlit as st

from database import (
    ALLOWED_STATUSES,
    fetch_feedback,
    init_db,
    seed_sample_feedback,
    update_feedback_status,
)
from predict import load_model_metrics
from utils.analytics import (
    build_category_chart,
    build_department_chart,
    build_sentiment_chart,
    build_trend_chart,
    category_statistics,
    compute_kpis,
    get_recent_records,
    identify_priority_issues,
)
from utils.preprocessing import CATEGORY_LABELS, DEPARTMENTS, SENTIMENT_LABELS
from utils.ui import (
    inject_saas_styles,
    render_hero,
    render_kpi_card,
    render_sidebar_brand,
)

st.set_page_config(
    page_title="Admin Dashboard | CampusPulse-AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_saas_styles()
render_sidebar_brand()
init_db()
seed_sample_feedback()


def _get_admin_credentials() -> tuple[str | None, str | None]:
    """Load admin credentials securely from st.secrets or environment variables."""
    username: str | None = None
    password: str | None = None

    try:
        if "admin" in st.secrets:
            username = st.secrets["admin"].get("username")
            password = st.secrets["admin"].get("password")
        elif "ADMIN_USERNAME" in st.secrets and "ADMIN_PASSWORD" in st.secrets:
            username = st.secrets["ADMIN_USERNAME"]
            password = st.secrets["ADMIN_PASSWORD"]
    except Exception:
        pass

    username = username or os.environ.get("ADMIN_USERNAME")
    password = password or os.environ.get("ADMIN_PASSWORD")
    return username, password


def _render_login_gate() -> bool:
    """Authenticate administrators before granting access to dashboard data."""
    if st.session_state.get("admin_authenticated", False):
        return True

    render_hero(
        badge="ADMINISTRATOR ACCESS",
        title="Admin Intelligence Portal",
        subtitle="Sign in with your administrator credentials configured in Streamlit Secrets.",
    )

    configured_user, configured_pass = _get_admin_credentials()
    if not configured_user or not configured_pass:
        st.error(
            "Admin credentials are not configured. Add `[admin]` (`username` and `password`) "
            "to `.streamlit/secrets.toml` locally or in Streamlit Community Cloud Secrets."
        )
        return False

    _, form_col, _ = st.columns([1, 1.3, 1])
    with form_col:
        with st.form("admin_login_form"):
            st.subheader("Sign In")
            entered_user = st.text_input("Username")
            entered_pass = st.text_input("Password", type="password")
            login_clicked = st.form_submit_button("Sign In to Dashboard", type="primary", width="stretch")

        if login_clicked:
            user_ok = hmac.compare_digest(entered_user.strip(), configured_user)
            pass_ok = hmac.compare_digest(entered_pass, configured_pass)
            if user_ok and pass_ok:
                st.session_state["admin_authenticated"] = True
                st.rerun()
            else:
                st.error("Invalid username or password.")
    return False


if not _render_login_gate():
    st.stop()

with st.sidebar:
    st.success("Signed in as Admin")
    if st.button("Sign Out", width="stretch"):
        st.session_state["admin_authenticated"] = False
        st.rerun()
    st.divider()
    st.subheader("Dashboard Filters")

    selected_depts = st.multiselect("Department", options=list(DEPARTMENTS))
    selected_cats = st.multiselect("Predicted Category", options=list(CATEGORY_LABELS))
    selected_sents = st.multiselect("Sentiment", options=list(SENTIMENT_LABELS))
    selected_statuses = st.multiselect("Ticket Status", options=list(ALLOWED_STATUSES))
    search_query = st.text_input("Search Complaint Text", placeholder="e.g., wifi, bus, library")

render_hero(
    badge="CAMPUSPULSE-AI ADMIN ANALYTICS",
    title="Feedback & Complaint Intelligence Dashboard",
    subtitle="Monitor campus sentiment trends, detect high-priority complaint hotspots, manage ticket statuses, and export reports.",
)

filtered_df = fetch_feedback(
    departments=selected_depts or None,
    categories=selected_cats or None,
    sentiments=selected_sents or None,
    statuses=selected_statuses or None,
    search_query=search_query or None,
)

kpis = compute_kpis(filtered_df)

kpi_cols = st.columns(5)
with kpi_cols[0]:
    render_kpi_card("Total Complaints", kpis["total_complaints"], "Matching current filters", "#6D28D9")
with kpi_cols[1]:
    render_kpi_card(
        "Pending Action",
        kpis["pending_complaints"],
        f"{kpis['open_complaints']} Open · {kpis['in_review_complaints']} In Review",
        "#F59E0B",
    )
with kpi_cols[2]:
    render_kpi_card(
        "Resolved",
        kpis["resolved_complaints"],
        f"{kpis['resolution_rate']}% resolved",
        "#10B981",
    )
with kpi_cols[3]:
    render_kpi_card(
        "Negative Feedback",
        kpis["negative_count"],
        f"Avg AI conf: {kpis['avg_sentiment_confidence']}%",
        "#EF4444",
    )
with kpi_cols[4]:
    render_kpi_card(
        "Positive / Neutral",
        f"{kpis['positive_count']} / {kpis['neutral_count']}",
        f"Cat conf: {kpis['avg_category_confidence']}%",
        "#1E3A8A",
    )

if filtered_df.empty:
    st.info("No feedback records match your current filter criteria. Try clearing one or more sidebar filters.")
    st.stop()

st.markdown("### Visual Intelligence & Trends")
chart_row1_col1, chart_row1_col2 = st.columns([1.4, 1])
with chart_row1_col1:
    st.plotly_chart(build_category_chart(filtered_df), width="stretch")
with chart_row1_col2:
    st.plotly_chart(build_sentiment_chart(filtered_df), width="stretch")

trend_granularity = st.radio(
    "Time Trend Granularity",
    options=["Monthly", "Daily"],
    horizontal=True,
)
chart_row2_col1, chart_row2_col2 = st.columns([1.2, 1.1])
with chart_row2_col1:
    st.plotly_chart(build_trend_chart(filtered_df, granularity=trend_granularity), width="stretch")
with chart_row2_col2:
    st.plotly_chart(build_department_chart(filtered_df), width="stretch")

st.markdown("### Priority Issues & Frequently Reported Problems")
prio_col1, prio_col2 = st.columns([1, 1.35])
with prio_col1:
    st.caption("Most Frequently Reported Categories (with Negative & Pending Counts)")
    cat_stats_df = category_statistics(filtered_df)
    st.dataframe(cat_stats_df, width="stretch", hide_index=True)

with prio_col2:
    st.caption("Top Urgent Open Negative Complaints (Ranked by AI Confidence)")
    urgent_df = identify_priority_issues(filtered_df, top_n=5)
    if urgent_df.empty:
        st.success("No unresolved negative complaints in the filtered view.")
    else:
        st.dataframe(
            urgent_df[
                [
                    "id",
                    "department",
                    "predicted_category",
                    "sentiment_confidence",
                    "status",
                    "feedback_text",
                ]
            ],
            width="stretch",
            hide_index=True,
        )

st.markdown("### Manage Complaints & Export Data")
manage_col, export_col = st.columns([1.8, 1])

with manage_col:
    with st.form("update_ticket_status_form"):
        st.subheader("Update Complaint Status")
        ticket_options = filtered_df["id"].tolist()
        sel_col1, sel_col2 = st.columns(2)
        with sel_col1:
            selected_ticket_id = st.selectbox(
                "Complaint ID",
                options=ticket_options,
                format_func=lambda tid: (
                    f"#{tid} — {filtered_df.loc[filtered_df['id'] == tid, 'predicted_category'].iloc[0]} "
                    f"({filtered_df.loc[filtered_df['id'] == tid, 'status'].iloc[0]})"
                ),
            )
        with sel_col2:
            current_status = filtered_df.loc[
                filtered_df["id"] == selected_ticket_id, "status"
            ].iloc[0]
            new_status = st.selectbox(
                "New Status",
                options=list(ALLOWED_STATUSES),
                index=list(ALLOWED_STATUSES).index(current_status),
            )
        update_clicked = st.form_submit_button("Update Status", type="primary")

    if update_clicked:
        updated = update_feedback_status(int(selected_ticket_id), new_status)
        if updated:
            st.success(f"Complaint #{selected_ticket_id} updated to '{new_status}'.")
            st.rerun()
        else:
            st.error(f"Complaint #{selected_ticket_id} could not be updated.")

with export_col:
    st.markdown(
        """
        <div class="cp-card">
            <h4 style="margin-top:0;color:#1E1B4B;">Export Filtered Records</h4>
            <p style="color:#475569;font-size:0.9rem;">
                Download the currently filtered complaint records and ML predictions as a CSV file for offline reporting.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Filtered CSV",
        data=csv_bytes,
        file_name="campuspulse_feedback_export.csv",
        mime="text/csv",
        width="stretch",
    )

st.markdown("### Recent Feedback & Complaint Records")
recent_df = get_recent_records(filtered_df, limit=100)
st.dataframe(recent_df, width="stretch", hide_index=True)

with st.expander("ML Model Evaluation Report & Limitations"):
    metrics = load_model_metrics()
    if metrics:
        m_col1, m_col2 = st.columns(2)
        with m_col1:
            sm = metrics["sentiment_model"]
            st.write("**Sentiment Classifier (TF-IDF + Logistic Regression)**")
            st.write(
                f"Accuracy: `{sm['accuracy']*100:.2f}%` | Precision: `{sm['precision_weighted']*100:.2f}%` | "
                f"Recall: `{sm['recall_weighted']*100:.2f}%` | F1: `{sm['f1_weighted']*100:.2f}%`"
            )
        with m_col2:
            cm = metrics["category_model"]
            st.write("**Category Classifier (TF-IDF + Logistic Regression)**")
            st.write(
                f"Accuracy: `{cm['accuracy']*100:.2f}%` | Precision: `{cm['precision_weighted']*100:.2f}%` | "
                f"Recall: `{cm['recall_weighted']*100:.2f}%` | F1: `{cm['f1_weighted']*100:.2f}%`"
            )
        st.caption("Dataset Limitations:")
        for note in metrics["dataset"]["limitations"]:
            st.write(f"- {note}")
    else:
        st.info("No saved metrics found in `models/model_metrics.json`.")
