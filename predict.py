"""Inference module for CampusPulse-AI sentiment and category prediction."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib

from utils.preprocessing import clean_text, validate_feedback_text

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
SENTIMENT_MODEL_PATH = MODELS_DIR / "sentiment_pipeline.joblib"
CATEGORY_MODEL_PATH = MODELS_DIR / "category_pipeline.joblib"
METRICS_PATH = MODELS_DIR / "model_metrics.json"


@lru_cache(maxsize=1)
def load_models() -> tuple[Any, Any]:
    """Load and cache the trained sentiment and category pipelines."""
    if not SENTIMENT_MODEL_PATH.exists() or not CATEGORY_MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model files were not found in 'models/'. "
            "Run `python train_model.py` first to train and save the models."
        )

    sentiment_model = joblib.load(SENTIMENT_MODEL_PATH)
    category_model = joblib.load(CATEGORY_MODEL_PATH)
    return sentiment_model, category_model


def load_model_metrics() -> dict[str, Any] | None:
    """Return saved training evaluation metrics if available."""
    if not METRICS_PATH.exists():
        return None
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def _format_probabilities(classes: Any, probabilities: Any) -> dict[str, float]:
    """Map class labels to percentage confidence scores sorted descending."""
    pairs = [
        (str(label), round(float(prob) * 100.0, 2))
        for label, prob in zip(classes, probabilities)
    ]
    pairs.sort(key=lambda item: item[1], reverse=True)
    return dict(pairs)


def predict_feedback(text: str) -> dict[str, Any]:
    """Validate, preprocess, and classify feedback sentiment and category."""
    is_valid, validation_message = validate_feedback_text(text)
    if not is_valid:
        raise ValueError(validation_message)

    cleaned = clean_text(text)
    sentiment_model, category_model = load_models()

    sentiment_probs_raw = sentiment_model.predict_proba([cleaned])[0]
    sentiment_probs = _format_probabilities(sentiment_model.classes_, sentiment_probs_raw)
    predicted_sentiment = next(iter(sentiment_probs))
    sentiment_confidence = sentiment_probs[predicted_sentiment]

    category_probs_raw = category_model.predict_proba([cleaned])[0]
    category_probs = _format_probabilities(category_model.classes_, category_probs_raw)
    predicted_category = next(iter(category_probs))
    category_confidence = category_probs[predicted_category]

    return {
        "raw_text": text.strip(),
        "cleaned_text": cleaned,
        "sentiment": predicted_sentiment,
        "sentiment_confidence": sentiment_confidence,
        "sentiment_probabilities": sentiment_probs,
        "category": predicted_category,
        "category_confidence": category_confidence,
        "category_probabilities": category_probs,
    }


if __name__ == "__main__":
    sample_inputs = [
        "The hostel bathroom water supply stops every morning and wifi keeps disconnecting.",
        "Our data structures lecturer explains algorithms clearly and answers doubts patiently.",
        "Central library reading hall remains open from eight AM to eight PM on weekdays.",
        "Canteen samosas are fresh and affordable, and digital QR payment is fast.",
        "Bus route 4 arrived thirty minutes late again causing students to miss morning lab.",
        "Getting a bonafide certificate from the admin counter takes five days of signatures.",
    ]

    print("Testing CampusPulse-AI Predictions on Unseen Feedback:\n")
    for idx, sample in enumerate(sample_inputs, start=1):
        result = predict_feedback(sample)
        print(f"[{idx}] Input: {result['raw_text']}")
        print(
            f"    Sentiment: {result['sentiment']} "
            f"({result['sentiment_confidence']:.2f}% confidence)"
        )
        print(
            f"    Category : {result['category']} "
            f"({result['category_confidence']:.2f}% confidence)"
        )
        print(f"    Sentiment Breakdown: {result['sentiment_probabilities']}")
        print()
