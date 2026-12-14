"""SQLite persistence layer for CampusPulse-AI."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterator, Iterable

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "data" / "campuspulse.db"

ALLOWED_STATUSES: tuple[str, ...] = ("Open", "In Review", "Resolved")

_SAMPLE_SUBMISSIONS: tuple[tuple[str, str, str, str, int, bool, str], ...] = (
    (
        "Computer Science",
        "Hostel",
        "Hostel wifi disconnects every evening and water supply stops in the morning.",
        "Anonymous",
        135,
        True,
        "Open",
    ),
    (
        "Information Technology",
        "Faculty",
        "Our algorithms professor explains difficult topics clearly and answers doubts patiently.",
        "Riya Patel",
        125,
        False,
        "Resolved",
    ),
    (
        "Mechanical Engineering",
        "Canteen",
        "Canteen lunch queues are too long and food trays near the bin are unhygienic.",
        "Anonymous",
        112,
        True,
        "In Review",
    ),
    (
        "Electronics & Communication",
        "Infrastructure",
        "Smart classrooms have bright projectors and reliable air conditioning.",
        "Arjun Mehta",
        98,
        False,
        "Resolved",
    ),
    (
        "Civil Engineering",
        "Transportation",
        "Route 7 college bus arrives twenty minutes late almost every morning.",
        "Anonymous",
        86,
        True,
        "Open",
    ),
    (
        "Computer Science",
        "Library",
        "Central library reading hall opens at eight AM from Monday through Saturday.",
        "Sneha Nair",
        74,
        False,
        "Resolved",
    ),
    (
        "Management (MBA)",
        "Administration",
        "Getting a bonafide certificate from the admin office takes five days of signatures.",
        "Anonymous",
        62,
        True,
        "Open",
    ),
    (
        "Electrical Engineering",
        "Academics",
        "Lab sessions give practical hands-on practice alongside classroom theory.",
        "Karan Verma",
        50,
        False,
        "Resolved",
    ),
    (
        "Information Technology",
        "Infrastructure",
        "Campus wifi drops every ten minutes inside the third floor computer lab.",
        "Anonymous",
        41,
        True,
        "In Review",
    ),
    (
        "Science & Humanities",
        "Library",
        "Popular core textbooks run out of stock before exams and seating is inadequate.",
        "Anonymous",
        30,
        True,
        "Open",
    ),
    (
        "Computer Science",
        "Canteen",
        "Digital UPI billing counters and fresh breakfast items make the canteen fast and affordable.",
        "Ananya Rao",
        18,
        False,
        "Resolved",
    ),
    (
        "Mechanical Engineering",
        "Hostel",
        "Hot water heaters in hostel block C have been non-functional throughout winter.",
        "Anonymous",
        9,
        True,
        "Open",
    ),
    (
        "Electronics & Communication",
        "Transportation",
        "Live GPS bus tracking on the transport app makes morning commutes smooth.",
        "Vikram Joshi",
        4,
        False,
        "Resolved",
    ),
    (
        "Civil Engineering",
        "Administration",
        "Scholarship application forms are accepted at counter three in the admin block.",
        "Anonymous",
        2,
        True,
        "In Review",
    ),
)


@contextmanager
def _get_connection(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection and guarantee it is closed on exit."""
    target_path = db_path or DB_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target_path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def init_db(db_path: Path | None = None) -> None:
    """Create the feedback table and query indexes if they do not exist."""
    with _get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                is_anonymous INTEGER NOT NULL DEFAULT 1,
                student_name TEXT NOT NULL DEFAULT 'Anonymous',
                department TEXT NOT NULL,
                selected_category TEXT NOT NULL,
                feedback_text TEXT NOT NULL,
                predicted_sentiment TEXT NOT NULL,
                sentiment_confidence REAL NOT NULL,
                predicted_category TEXT NOT NULL,
                category_confidence REAL NOT NULL,
                status TEXT NOT NULL DEFAULT 'Open'
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_feedback_created_at ON feedback(created_at)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_feedback_department ON feedback(department)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_feedback_sentiment ON feedback(predicted_sentiment)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_feedback_category ON feedback(predicted_category)"
        )
        existing_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(feedback)").fetchall()
        }
        if "student_email" not in existing_cols:
            conn.execute(
                "ALTER TABLE feedback ADD COLUMN student_email TEXT NOT NULL DEFAULT ''"
            )
        conn.commit()


def insert_feedback(
    *,
    department: str,
    selected_category: str,
    feedback_text: str,
    predicted_sentiment: str,
    sentiment_confidence: float,
    predicted_category: str,
    category_confidence: float,
    is_anonymous: bool = True,
    student_name: str = "Anonymous",
    student_email: str = "",
    status: str = "Open",
    created_at: str | None = None,
    db_path: Path | None = None,
) -> int:
    """Insert a validated feedback record with its ML predictions into SQLite."""
    init_db(db_path)

    clean_dept = department.strip()
    clean_selected_cat = selected_category.strip()
    clean_text_val = feedback_text.strip()
    if not clean_dept or not clean_selected_cat or not clean_text_val:
        raise ValueError("Department, category, and feedback text are required.")

    if status not in ALLOWED_STATUSES:
        raise ValueError(f"Invalid status '{status}'. Allowed: {ALLOWED_STATUSES}")

    effective_name = "Anonymous" if is_anonymous else (student_name.strip() or "Anonymous")
    effective_email = "" if is_anonymous else student_email.strip().lower()
    timestamp = created_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with _get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO feedback (
                created_at,
                is_anonymous,
                student_name,
                student_email,
                department,
                selected_category,
                feedback_text,
                predicted_sentiment,
                sentiment_confidence,
                predicted_category,
                category_confidence,
                status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp,
                1 if is_anonymous else 0,
                effective_name,
                effective_email,
                clean_dept,
                clean_selected_cat,
                clean_text_val,
                predicted_sentiment,
                round(float(sentiment_confidence), 2),
                predicted_category,
                round(float(category_confidence), 2),
                status,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def get_feedback_count(db_path: Path | None = None) -> int:
    """Return total number of stored feedback submissions."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        row = conn.execute("SELECT COUNT(*) AS total FROM feedback").fetchone()
    return int(row["total"]) if row else 0


def fetch_feedback(
    *,
    departments: Iterable[str] | None = None,
    categories: Iterable[str] | None = None,
    sentiments: Iterable[str] | None = None,
    statuses: Iterable[str] | None = None,
    search_query: str | None = None,
    db_path: Path | None = None,
) -> pd.DataFrame:
    """Query feedback records with optional multi-value filters, newest first."""
    init_db(db_path)

    clauses: list[str] = []
    params: list[object] = []

    def _add_in_clause(column: str, values: Iterable[str] | None) -> None:
        if values is None:
            return
        items = [v for v in values if v]
        if items:
            placeholders = ", ".join("?" for _ in items)
            clauses.append(f"{column} IN ({placeholders})")
            params.extend(items)

    _add_in_clause("department", departments)
    _add_in_clause("predicted_category", categories)
    _add_in_clause("predicted_sentiment", sentiments)
    _add_in_clause("status", statuses)

    if search_query and search_query.strip():
        clauses.append("LOWER(feedback_text) LIKE ?")
        params.append(f"%{search_query.strip().lower()}%")

    sql = "SELECT * FROM feedback"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY created_at DESC, id DESC"

    with _get_connection(db_path) as conn:
        df = pd.read_sql_query(sql, conn, params=params)

    return df


def update_feedback_status(
    feedback_id: int,
    new_status: str,
    db_path: Path | None = None,
) -> bool:
    """Update the administrative resolution status of a feedback record."""
    if new_status not in ALLOWED_STATUSES:
        raise ValueError(f"Invalid status '{new_status}'. Allowed: {ALLOWED_STATUSES}")

    init_db(db_path)
    with _get_connection(db_path) as conn:
        cursor = conn.execute(
            "UPDATE feedback SET status = ? WHERE id = ?",
            (new_status, int(feedback_id)),
        )
        conn.commit()
        return cursor.rowcount > 0


def seed_sample_feedback(db_path: Path | None = None, force: bool = False) -> int:
    """Populate initial demo feedback analyzed by the real ML models if DB is empty."""
    init_db(db_path)
    if not force and get_feedback_count(db_path) > 0:
        return 0

    from predict import predict_feedback

    now = datetime.now()
    inserted = 0
    for dept, selected_cat, text, name, days_ago, is_anon, status in _SAMPLE_SUBMISSIONS:
        prediction = predict_feedback(text)
        timestamp = (now - timedelta(days=days_ago)).strftime("%Y-%m-%d %H:%M:%S")
        insert_feedback(
            department=dept,
            selected_category=selected_cat,
            feedback_text=text,
            predicted_sentiment=prediction["sentiment"],
            sentiment_confidence=prediction["sentiment_confidence"],
            predicted_category=prediction["category"],
            category_confidence=prediction["category_confidence"],
            is_anonymous=is_anon,
            student_name=name,
            status=status,
            created_at=timestamp,
            db_path=db_path,
        )
        inserted += 1

    return inserted


if __name__ == "__main__":
    init_db()
    seeded = seed_sample_feedback()
    total = get_feedback_count()
    df_all = fetch_feedback()
    print(f"Database initialized at: {DB_PATH}")
    print(f"Demo rows seeded on this run: {seeded}")
    print(f"Total rows in database: {total}")
    print("\nLatest 5 rows preview:")
    print(
        df_all[
            [
                "id",
                "created_at",
                "student_name",
                "department",
                "predicted_sentiment",
                "predicted_category",
                "status",
            ]
        ].head(5).to_string(index=False)
    )
