"""Shared SaaS UI styling and component helpers for CampusPulse-AI."""

from __future__ import annotations

import html
import streamlit as st

SAAS_CSS = """
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1220px;
    }

    .cp-hero {
        background: linear-gradient(135deg, #0F172A 0%, #1E1B4B 52%, #5B21B6 100%);
        color: #F8FAFC;
        padding: 2rem 2.25rem;
        border-radius: 16px;
        box-shadow: 0 12px 30px rgba(15, 23, 42, 0.16);
        margin-bottom: 1.5rem;
        border: 1px solid rgba(139, 92, 246, 0.28);
    }

    .cp-hero-badge {
        display: inline-block;
        background: rgba(139, 92, 246, 0.24);
        border: 1px solid rgba(196, 181, 253, 0.35);
        color: #E9D5FF;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        margin-bottom: 0.75rem;
    }

    .cp-hero h1 {
        color: #FFFFFF;
        font-size: 2.15rem;
        font-weight: 700;
        margin: 0 0 0.5rem 0;
        line-height: 1.2;
    }

    .cp-hero p {
        color: #CBD5E1;
        font-size: 1.02rem;
        margin: 0;
        max-width: 760px;
        line-height: 1.55;
    }

    .cp-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.15rem 1.25rem;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
        height: 100%;
    }

    .cp-kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 4px solid #6D28D9;
        border-radius: 14px;
        padding: 1rem 1.15rem;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
    }

    .cp-kpi-label {
        color: #475569;
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.35rem;
    }

    .cp-kpi-value {
        color: #0F172A;
        font-size: 1.85rem;
        font-weight: 700;
        line-height: 1.15;
    }

    .cp-kpi-sub {
        color: #64748B;
        font-size: 0.8rem;
        margin-top: 0.3rem;
    }

    .cp-pill {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }

    .cp-pill-positive {
        background: #DCFCE7;
        color: #166534;
        border: 1px solid #86EFAC;
    }

    .cp-pill-negative {
        background: #FEE2E2;
        color: #991B1B;
        border: 1px solid #FCA5A5;
    }

    .cp-pill-neutral {
        background: #E0E7FF;
        color: #3730A3;
        border: 1px solid #A5B4FC;
    }

    .cp-sidebar-brand {
        padding: 0.75rem 0.5rem 1rem 0.5rem;
        border-bottom: 1px solid rgba(148, 163, 184, 0.25);
        margin-bottom: 1rem;
    }

    .cp-sidebar-brand h3 {
        color: #F8FAFC;
        margin: 0;
        font-size: 1.15rem;
    }

    .cp-sidebar-brand p {
        color: #94A3B8;
        margin: 0.2rem 0 0 0;
        font-size: 0.8rem;
    }
</style>
"""


def inject_saas_styles() -> None:
    """Inject shared SaaS CSS styling once per page render."""
    st.markdown(SAAS_CSS, unsafe_allow_html=True)


def render_sidebar_brand() -> None:
    """Render consistent CampusPulse-AI sidebar branding and quick links."""
    with st.sidebar:
        st.markdown(
            """
            <div class="cp-sidebar-brand">
                <h3>CampusPulse-AI</h3>
                <p>College Feedback & Complaint Intelligence</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        try:
            st.page_link("app.py", label="Home Overview", icon="🏠")
            st.page_link("pages/1_Student_Portal.py", label="Student Portal", icon="📝")
            st.page_link("pages/2_Admin_Dashboard.py", label="Admin Dashboard", icon="📊")
        except Exception:
            # Standalone page execution (e.g. AppTest on a subpage) has no root entrypoint registry
            pass
        st.divider()
        st.caption("Powered by TF-IDF + Logistic Regression & SQLite")


def render_hero(badge: str, title: str, subtitle: str) -> None:
    """Render a styled navy-to-purple SaaS hero banner."""
    st.markdown(
        f"""
        <div class="cp-hero">
            <div class="cp-hero-badge">{html.escape(badge)}</div>
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str | int,
    subtitle: str = "",
    accent_color: str = "#6D28D9",
) -> None:
    """Render a clean SaaS KPI metric card."""
    sub_html = f'<div class="cp-kpi-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="cp-kpi-card" style="border-top-color: {html.escape(accent_color)};">
            <div class="cp-kpi-label">{html.escape(label)}</div>
            <div class="cp-kpi-value">{html.escape(str(value))}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def sentiment_pill_html(sentiment: str) -> str:
    """Return an HTML badge styled according to sentiment."""
    css_map = {
        "Positive": "cp-pill-positive",
        "Negative": "cp-pill-negative",
        "Neutral": "cp-pill-neutral",
    }
    css_class = css_map.get(sentiment, "cp-pill-neutral")
    return f'<span class="cp-pill {css_class}">{html.escape(sentiment)}</span>'
