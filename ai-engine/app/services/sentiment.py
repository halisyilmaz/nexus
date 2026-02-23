"""
Sentiment analysis service — LogReg head on frozen mmBERT-base embeddings.

Replaces the previous ONNX-per-language approach with a single multilingual
backbone + trained LogReg classifier (head_sentiment). The language parameter
is informational only — the unified model handles all languages.
"""

import logging

import numpy as np

from app.config import settings
from app.models.loader import is_loaded, get_classifier, get_label_map
from app.services.embedding import embed_texts

logger = logging.getLogger(__name__)

_NEUTRAL = {"label": "neutral", "score": 0.0, "confidence": 0.0}


def analyze_sentiment_batch(
    texts: list[str],
    language: str = "en",
    embeddings: np.ndarray | None = None,
) -> list[dict]:
    """Batch sentiment analysis using LogReg on pre-computed or fresh embeddings.

    Args:
        texts:      list of input texts (used only when embeddings is None)
        language:   informational only \u2014 single multilingual backbone handles all
        embeddings: optional pre-computed (N, 768) embeddings; avoids re-embedding

    Returns:
        list of {"label": str, "score": float, "confidence": float}
    """
    n = len(embeddings) if embeddings is not None else len(texts)
    if n == 0:
        return []

    if not is_loaded("head_sentiment"):
        logger.warning("head_sentiment classifier not loaded, returning neutral for all")
        return [_NEUTRAL.copy() for _ in range(n)]

    if embeddings is None:
        embeddings = embed_texts(texts)  # (N, 768)

    clf = get_classifier("head_sentiment")
    label_map = get_label_map("head_sentiment")

    probs = clf.predict_proba(embeddings)  # (N, num_classes)

    # Resolve positive/negative indices once per call.
    pos_idx = next((i for i, v in label_map.items() if v == "positive"), None)
    neg_idx = next((i for i, v in label_map.items() if v == "negative"), None)

    results = []
    for i in range(n):
        p = probs[i]
        predicted_idx = int(np.argmax(p))
        confidence = float(p[predicted_idx])
        raw_label = label_map[predicted_idx]

        if confidence < settings.neutral_confidence_threshold:
            label = "neutral"
            score = 0.0
        else:
            label = raw_label
            pos_prob = float(p[pos_idx]) if pos_idx is not None else 0.0
            neg_prob = float(p[neg_idx]) if neg_idx is not None else 0.0
            score = pos_prob - neg_prob

        results.append({
            "label": label,
            "score": round(score, 4),
            "confidence": round(confidence, 4),
        })

    return results
