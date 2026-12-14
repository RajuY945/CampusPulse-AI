"""Train and evaluate TF-IDF + Logistic Regression models for CampusPulse-AI."""

from __future__ import annotations

import inspect
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from utils.preprocessing import CATEGORY_LABELS, SENTIMENT_LABELS, clean_text

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "feedback_dataset.csv"
MODELS_DIR = BASE_DIR / "models"
SENTIMENT_MODEL_PATH = MODELS_DIR / "sentiment_pipeline.joblib"
CATEGORY_MODEL_PATH = MODELS_DIR / "category_pipeline.joblib"
METRICS_PATH = MODELS_DIR / "model_metrics.json"

RANDOM_STATE = 42
TEST_SIZE = 0.25


def load_and_validate_dataset(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the labeled feedback dataset and verify schema and completeness."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {csv_path}")

    df = pd.read_csv(csv_path)
    required_cols = {"feedback_id", "feedback_text", "category", "sentiment"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_cols)}")

    df = df.dropna(subset=["feedback_text", "category", "sentiment"]).copy()
    df["feedback_text"] = df["feedback_text"].astype(str).str.strip()
    df = df[df["feedback_text"].str.len() > 0].reset_index(drop=True)

    df["cleaned_text"] = df["feedback_text"].apply(clean_text)
    df = df[df["cleaned_text"].str.len() > 0].reset_index(drop=True)

    unexpected_sentiments = set(df["sentiment"].unique()) - set(SENTIMENT_LABELS)
    if unexpected_sentiments:
        raise ValueError(f"Unexpected sentiment labels: {sorted(unexpected_sentiments)}")

    unexpected_categories = set(df["category"].unique()) - set(CATEGORY_LABELS)
    if unexpected_categories:
        raise ValueError(f"Unexpected category labels: {sorted(unexpected_categories)}")

    return df


def build_text_classifier(c_value: float = 6.0) -> Pipeline:
    """Build a leak-free TF-IDF + Logistic Regression classification pipeline.

    Note: stop_words=None preserves negation terms ('not', 'no', 'never') that
    are critical for distinguishing Positive vs. Negative student feedback.
    """
    lr_params: dict[str, Any] = {
        "max_iter": 1000,
        "class_weight": "balanced",
        "random_state": RANDOM_STATE,
    }
    if "alpha" in inspect.signature(LogisticRegression).parameters:
        lr_params["alpha"] = round(1.0 / c_value, 6)
    else:
        lr_params["C"] = c_value

    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=1,
                    max_df=0.9,
                    sublinear_tf=True,
                    stop_words=None,
                ),
            ),
            ("clf", LogisticRegression(**lr_params)),
        ]
    )


def evaluate_classifier(
    pipeline: Pipeline,
    x_train: pd.Series,
    y_train: pd.Series,
    x_test: pd.Series,
    y_test: pd.Series,
    labels: tuple[str, ...],
) -> dict[str, Any]:
    """Fit on training split only, run 5-fold CV on train, and evaluate on test."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_f1_scores = cross_val_score(
        pipeline,
        x_train,
        y_train,
        cv=cv,
        scoring="f1_weighted",
    )

    pipeline.fit(x_train, y_train)
    y_pred = pipeline.predict(x_test)

    accuracy = float(accuracy_score(y_test, y_pred))
    precision_w = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
    recall_w = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
    f1_w = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
    f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

    report = classification_report(
        y_test,
        y_pred,
        labels=list(labels),
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_test, y_pred, labels=list(labels)).tolist()

    return {
        "accuracy": round(accuracy, 4),
        "precision_weighted": round(precision_w, 4),
        "recall_weighted": round(recall_w, 4),
        "f1_weighted": round(f1_w, 4),
        "f1_macro": round(f1_macro, 4),
        "cv_5fold_f1_mean": round(float(np.mean(cv_f1_scores)), 4),
        "cv_5fold_f1_std": round(float(np.std(cv_f1_scores)), 4),
        "labels": list(labels),
        "confusion_matrix": matrix,
        "classification_report": report,
    }


def train_and_save_models(
    csv_path: Path = DATA_PATH,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Train both Sentiment and Category models, evaluate them, and save artifacts."""
    df = load_and_validate_dataset(csv_path)

    # Stratify jointly on (category, sentiment) so both tasks get balanced splits
    # from the exact same leak-free train/test partition.
    joint_stratum = df["category"] + "__" + df["sentiment"]

    train_idx, test_idx = train_test_split(
        df.index,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=joint_stratum,
    )

    train_df = df.loc[train_idx].reset_index(drop=True)
    test_df = df.loc[test_idx].reset_index(drop=True)

    sentiment_pipeline = build_text_classifier(c_value=6.0)
    category_pipeline = build_text_classifier(c_value=8.0)

    sentiment_metrics = evaluate_classifier(
        pipeline=sentiment_pipeline,
        x_train=train_df["cleaned_text"],
        y_train=train_df["sentiment"],
        x_test=test_df["cleaned_text"],
        y_test=test_df["sentiment"],
        labels=SENTIMENT_LABELS,
    )

    category_metrics = evaluate_classifier(
        pipeline=category_pipeline,
        x_train=train_df["cleaned_text"],
        y_train=train_df["category"],
        x_test=test_df["cleaned_text"],
        y_test=test_df["category"],
        labels=CATEGORY_LABELS,
    )

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(sentiment_pipeline, models_dir / "sentiment_pipeline.joblib")
    joblib.dump(category_pipeline, models_dir / "category_pipeline.joblib")

    metrics_payload: dict[str, Any] = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "dataset": {
            "total_rows": int(len(df)),
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "sentiment_distribution": df["sentiment"].value_counts().to_dict(),
            "category_distribution": df["category"].value_counts().to_dict(),
            "limitations": [
                f"Curated educational dataset ({len(df)} samples) designed for a college mini-project.",
                "Short, single-topic English sentences; sarcasm, regional slang, or multi-topic complaints can reduce confidence.",
                "Should be periodically retrained on real anonymized campus submissions for production use.",
            ],
        },
        "sentiment_model": sentiment_metrics,
        "category_model": category_metrics,
    }

    (models_dir / "model_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2),
        encoding="utf-8",
    )
    return metrics_payload


def print_evaluation_report(metrics: dict[str, Any]) -> None:
    """Print a clear summary of dataset split and model evaluation metrics."""
    ds = metrics["dataset"]
    print("=" * 68)
    print("CampusPulse-AI | Machine Learning Training & Evaluation Report")
    print("=" * 68)
    print(
        f"Dataset Rows: {ds['total_rows']} "
        f"(Train: {ds['train_rows']}, Test: {ds['test_rows']}, "
        f"Seed: {metrics['random_state']})"
    )
    print(f"Sentiments  : {ds['sentiment_distribution']}")
    print(f"Categories  : {ds['category_distribution']}")
    print("-" * 68)

    for title, key in (
        ("Sentiment Model (Positive / Negative / Neutral)", "sentiment_model"),
        ("Category Model (8 Campus Categories)", "category_model"),
    ):
        m = metrics[key]
        print(f"\n[{title}]")
        print(f"  Test Accuracy       : {m['accuracy'] * 100:.2f}%")
        print(f"  Precision (Weighted): {m['precision_weighted'] * 100:.2f}%")
        print(f"  Recall (Weighted)   : {m['recall_weighted'] * 100:.2f}%")
        print(f"  F1-Score (Weighted) : {m['f1_weighted'] * 100:.2f}%")
        print(f"  F1-Score (Macro)    : {m['f1_macro'] * 100:.2f}%")
        print(
            f"  Train 5-Fold CV F1  : {m['cv_5fold_f1_mean'] * 100:.2f}% "
            f"(+/- {m['cv_5fold_f1_std'] * 100:.2f}%)"
        )

    print("\nSaved Artifacts:")
    print(f"  - {SENTIMENT_MODEL_PATH}")
    print(f"  - {CATEGORY_MODEL_PATH}")
    print(f"  - {METRICS_PATH}")
    print("=" * 68)


if __name__ == "__main__":
    report_data = train_and_save_models()
    print_evaluation_report(report_data)
