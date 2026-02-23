"""
Sentiment analysis service — routes EN/TR texts to appropriate model,
applies confidence-based neutral detection at configurable threshold.
"""

import logging

import numpy as np

from app.config import settings
from app.models.loader import get_session, get_tokenizer

logger = logging.getLogger(__name__)


def _softmax(logits: np.ndarray) -> np.ndarray:
    exp = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    return exp / np.sum(exp, axis=-1, keepdims=True)


def analyze_sentiment(text: str, language: str) -> dict:
    """
    Analyze sentiment of a single text.

    Returns:
        {
            "label": "positive" | "negative" | "neutral",
            "score": float (-1.0 to 1.0),
            "confidence": float (0.0 to 1.0)
        }
    """
    model_name = f"sentiment_{language}"
    session = get_session(model_name)
    tokenizer = get_tokenizer(model_name)

    inputs = tokenizer(
        text,
        return_tensors="np",
        truncation=True,
        max_length=512,
        padding=True,
    )

    ort_inputs = {k: v for k, v in inputs.items() if k in [i.name for i in session.get_inputs()]}
    logits = session.run(None, ort_inputs)[0]
    probs = _softmax(logits)[0]

    confidence = float(np.max(probs))
    predicted_idx = int(np.argmax(probs))

    # Both EN (siebert) and TR (savasy) models use the same label order:
    # index 1 = positive, index 0 = negative
    raw_label = "positive" if predicted_idx == 1 else "negative"

    # Confidence-based neutral detection
    if confidence < settings.neutral_confidence_threshold:
        label = "neutral"
        score = 0.0
    else:
        label = raw_label
        score = float(probs[1]) - float(probs[0])  # positive - negative → [-1, 1]

    return {
        "label": label,
        "score": round(score, 4),
        "confidence": round(confidence, 4),
    }


def analyze_sentiment_batch(texts: list[str], language: str) -> list[dict]:
    """Batch sentiment analysis — single ONNX forward pass for all texts.

    All texts must share the same language. The tokenizer pads/truncates
    them into a single tensor and ONNX runs one session.run() call.
    """
    if not texts:
        return []

    model_name = f"sentiment_{language}"
    session = get_session(model_name)
    tokenizer = get_tokenizer(model_name)

    inputs = tokenizer(
        texts,
        return_tensors="np",
        truncation=True,
        max_length=512,
        padding=True,
    )

    ort_inputs = {k: v for k, v in inputs.items() if k in [i.name for i in session.get_inputs()]}
    logits = session.run(None, ort_inputs)[0]  # (N, 2)
    probs = _softmax(logits)  # (N, 2)

    results = []
    for i in range(len(texts)):
        p = probs[i]
        confidence = float(np.max(p))
        predicted_idx = int(np.argmax(p))
        raw_label = "positive" if predicted_idx == 1 else "negative"

        if confidence < settings.neutral_confidence_threshold:
            label = "neutral"
            score = 0.0
        else:
            label = raw_label
            score = float(p[1]) - float(p[0])

        results.append({
            "label": label,
            "score": round(score, 4),
            "confidence": round(confidence, 4),
        })

    return results
