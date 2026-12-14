"""Reusable analytics aggregations and Plotly chart builders for CampusPulse-AI."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

SENTIMENT_COLORS: dict[str, str] = {
    "Positive": "#10B981",
    "Negative": "#EF4444",
    "Neutral": "#6366F1",
}

PALETTE = ["#6D28D9", "#1E3A8A", "#8B5CF6", "#3B82F6", "#0EA5E9", "#10B981", "#F59E0B", "#EF4444"]


def _prepare_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with parsed datetime column for time-series grouping."""
    if df.empty:
        return df.copy()
    prepared = df.copy()
    prepared["_dt"] = pd.to_datetime(prepared["created_at"], errors="coerce")
    return prepared.dropna(subset=["_dt"])


def compute_kpis(df: pd.DataFrame) -> dict[str, Any]:
    """Compute core complaint and sentiment KPIs from feedback records."""
    if df.empty:
        return {
            "total_complaints": 0,
            "pending_complaints": 0,
            "open_complaints": 0,
            "in_review_complaints": 0,
            "resolved_complaints": 0,
            "positive_count": 0,
            "negative_count": 0,
            "neutral_count": 0,
            "resolution_rate": 0.0,
            "avg_sentiment_confidence": 0.0,
            "avg_category_confidence": 0.0,
        }

    total = int(len(df))
    open_count = int((df["status"] == "Open").sum())
    in_review_count = int((df["status"] == "In Review").sum())
    resolved_count = int((df["status"] == "Resolved").sum())
    pending_count = open_count + in_review_count

    positive_count = int((df["predicted_sentiment"] == "Positive").sum())
    negative_count = int((df["predicted_sentiment"] == "Negative").sum())
    neutral_count = int((df["predicted_sentiment"] == "Neutral").sum())

    return {
        "total_complaints": total,
        "pending_complaints": pending_count,
        "open_complaints": open_count,
        "in_review_complaints": in_review_count,
        "resolved_complaints": resolved_count,
        "positive_count": positive_count,
        "negative_count": negative_count,
        "neutral_count": neutral_count,
        "resolution_rate": round((resolved_count / total) * 100.0, 1) if total else 0.0,
        "avg_sentiment_confidence": round(float(df["sentiment_confidence"].mean()), 1),
        "avg_category_confidence": round(float(df["category_confidence"].mean()), 1),
    }


def category_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute complaint counts, negative counts, and pending counts per category."""
    if df.empty:
        return pd.DataFrame(
            columns=["category", "total", "negative", "pending", "avg_confidence"]
        )

    grouped = (
        df.groupby("predicted_category", as_index=False)
        .agg(
            total=("id", "count"),
            negative=("predicted_sentiment", lambda s: int((s == "Negative").sum())),
            pending=("status", lambda s: int(s.isin(["Open", "In Review"]).sum())),
            avg_confidence=("category_confidence", "mean"),
        )
        .rename(columns={"predicted_category": "category"})
        .sort_values(by=["total", "negative"], ascending=[False, False])
        .reset_index(drop=True)
    )
    grouped["avg_confidence"] = grouped["avg_confidence"].round(1)
    return grouped


def sentiment_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Compute counts and percentages across Positive, Negative, and Neutral."""
    if df.empty:
        return pd.DataFrame(columns=["sentiment", "count", "percentage"])

    counts = (
        df["predicted_sentiment"]
        .value_counts()
        .reindex(["Positive", "Negative", "Neutral"], fill_value=0)
        .reset_index()
    )
    counts.columns = ["sentiment", "count"]
    total = int(counts["count"].sum())
    counts["percentage"] = (
        (counts["count"] / total * 100.0).round(1) if total > 0 else 0.0
    )
    return counts


def department_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute total and negative complaint counts per academic department."""
    if df.empty:
        return pd.DataFrame(columns=["department", "total", "negative"])

    return (
        df.groupby("department", as_index=False)
        .agg(
            total=("id", "count"),
            negative=("predicted_sentiment", lambda s: int((s == "Negative").sum())),
        )
        .sort_values(by="total", ascending=False)
        .reset_index(drop=True)
    )


def daily_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute daily submission counts grouped by date and sentiment."""
    prepared = _prepare_dates(df)
    if prepared.empty:
        return pd.DataFrame(columns=["period", "sentiment", "count"])

    prepared["period"] = prepared["_dt"].dt.strftime("%Y-%m-%d")
    return (
        prepared.groupby(["period", "predicted_sentiment"], as_index=False)
        .agg(count=("id", "count"))
        .rename(columns={"predicted_sentiment": "sentiment"})
        .sort_values("period")
        .reset_index(drop=True)
    )


def monthly_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute monthly submission counts grouped by YYYY-MM and sentiment."""
    prepared = _prepare_dates(df)
    if prepared.empty:
        return pd.DataFrame(columns=["period", "sentiment", "count"])

    prepared["period"] = prepared["_dt"].dt.strftime("%Y-%m")
    return (
        prepared.groupby(["period", "predicted_sentiment"], as_index=False)
        .agg(count=("id", "count"))
        .rename(columns={"predicted_sentiment": "sentiment"})
        .sort_values("period")
        .reset_index(drop=True)
    )


def identify_priority_issues(df: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    """Identify urgent unresolved negative complaints ranked by confidence and recency."""
    if df.empty:
        return pd.DataFrame()

    urgent = df[
        (df["predicted_sentiment"] == "Negative")
        & (df["status"].isin(["Open", "In Review"]))
    ].copy()
    if urgent.empty:
        return urgent

    urgent = urgent.sort_values(
        by=["sentiment_confidence", "created_at"],
        ascending=[False, False],
    ).head(top_n)
    return urgent.reset_index(drop=True)


def get_recent_records(df: pd.DataFrame, limit: int = 25) -> pd.DataFrame:
    """Return formatted recent complaint records for table display."""
    if df.empty:
        return df.copy()

    columns = [
        "id",
        "created_at",
        "student_name",
        "department",
        "predicted_category",
        "predicted_sentiment",
        "sentiment_confidence",
        "category_confidence",
        "status",
        "feedback_text",
    ]
    available = [col for col in columns if col in df.columns]
    return df[available].head(limit).reset_index(drop=True)


def _apply_chart_theme(fig: go.Figure, height: int = 350) -> go.Figure:
    """Apply consistent transparent SaaS styling to Plotly figures."""
    fig.update_layout(
        height=height,
        margin=dict(l=16, r=16, t=42, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(248,250,252,0.7)",
        font=dict(color="#0F172A", family="sans-serif"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=False, linecolor="#CBD5E1")
    fig.update_yaxes(gridcolor="#E2E8F0", zerolinecolor="#CBD5E1")
    return fig


def build_category_chart(df: pd.DataFrame) -> go.Figure:
    """Create a category-wise stacked sentiment bar chart."""
    if df.empty:
        return _apply_chart_theme(go.Figure())

    grouped = (
        df.groupby(["predicted_category", "predicted_sentiment"], as_index=False)
        .agg(count=("id", "count"))
    )
    fig = px.bar(
        grouped,
        x="predicted_category",
        y="count",
        color="predicted_sentiment",
        color_discrete_map=SENTIMENT_COLORS,
        title="Category-wise Feedback Breakdown",
        labels={
            "predicted_category": "Category",
            "count": "Submissions",
            "predicted_sentiment": "Sentiment",
        },
        barmode="stack",
    )
    return _apply_chart_theme(fig)


def build_sentiment_chart(df: pd.DataFrame) -> go.Figure:
    """Create a donut chart showing sentiment distribution."""
    dist = sentiment_distribution(df)
    if dist.empty or int(dist["count"].sum()) == 0:
        return _apply_chart_theme(go.Figure())

    fig = px.pie(
        dist,
        names="sentiment",
        values="count",
        color="sentiment",
        color_discrete_map=SENTIMENT_COLORS,
        hole=0.52,
        title="Sentiment Distribution",
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    return _apply_chart_theme(fig)


def build_department_chart(df: pd.DataFrame) -> go.Figure:
    """Create a horizontal bar chart of submissions by department."""
    dept_df = department_statistics(df)
    if dept_df.empty:
        return _apply_chart_theme(go.Figure())

    fig = px.bar(
        dept_df.sort_values("total", ascending=True),
        x="total",
        y="department",
        orientation="h",
        color="negative",
        color_continuous_scale=["#6D28D9", "#EF4444"],
        title="Department-wise Volume (Colored by Negative Count)",
        labels={"total": "Total Feedback", "department": "Department", "negative": "Negative"},
    )
    return _apply_chart_theme(fig)


def build_trend_chart(df: pd.DataFrame, granularity: str = "Monthly") -> go.Figure:
    """Create a line/area trend chart at Daily or Monthly granularity."""
    trend_df = (
        daily_statistics(df) if granularity == "Daily" else monthly_statistics(df)
    )
    if trend_df.empty:
        return _apply_chart_theme(go.Figure())

    fig = px.line(
        trend_df,
        x="period",
        y="count",
        color="sentiment",
        color_discrete_map=SENTIMENT_COLORS,
        markers=True,
        title=f"{granularity} Feedback & Sentiment Trends",
        labels={"period": "Date", "count": "Submissions", "sentiment": "Sentiment"},
    )
    return _apply_chart_theme(fig)
