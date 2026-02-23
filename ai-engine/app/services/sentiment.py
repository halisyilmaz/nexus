"""
Sentiment analysis service — language-routed direct ONNX inference.

  EN → en_sentiment (cardiffnlp/twitter-roberta-base-sentiment-latest)
       3-class output: negative(0) / neutral(1) / positive(2)
       Native neutral class; no confidence threshold needed.

  TR → tr_sentiment (savasy/bert-base-turkish-sentiment-cased)
       2-class output: LABEL_0=negative / LABEL_1=positive
       No neutral class; confidence threshold applied (neutral_confidence_threshold).

Mixed-language batches are split by language, inferred per model, then
recombined in original order.  All ONNX calls must be made under the
caller's _inference_lock (see routers/ai.py).
"""

import logging

import numpy as np

from app.config import settings
from app.models.loader import get_session, get_session_input_names, get_tokenizer, get_sentiment_id2label, is_loaded

logger = logging.getLogger(__name__)

_NEUTRAL = {"label": "neutral", "score": 0.0, "confidence": 0.0}

_LANG_TO_MODEL = {
    "en": "en_sentiment",
    "tr": "tr_sentiment",
}
_DEFAULT_MODEL = "en_sentiment"


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Row-wise softmax for a 2-D logits array."""
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def _run_sentiment_model(model_name: str, texts: list[str]) -> list[dict]:
    """Run a single sentiment ONNX model on a list of same-language texts.

    Returns list of {"label": str, "score": float, "confidence": float}.
    """
    if not is_loaded(model_name):
        logger.warning("Sentiment model '%s' not loaded — returning neutral", model_name)
        return [_NEUTRAL.copy() for _ in texts]

    session = get_session(model_name)
    tokenizer = get_tokenizer(model_name)
    id2label = get_sentiment_id2label(model_name)

    inputs = tokenizer(
        texts,
        return_tensors="np",
        truncation=True,
        max_length=settings.sentiment_max_length,
        padding="longest",
    )
    input_names = get_session_input_names(model_name)
    ort_inputs = {k: v for k, v in inputs.items() if k in input_names}

    logits = session.run(None, ort_inputs)[0]  # (N, num_classes)
    probs = _softmax(logits.astype(np.float32))  # (N, num_classes)

    # Locate positive / negative column indices from id2label.
    # Primary: substring match.  Fallback: last class = positive, first = negative
    # (standard HuggingFace convention for sentiment models).
    pos_idx = next((i for i, v in id2label.items() if "positive" in v.lower()), None)
    neg_idx = next((i for i, v in id2label.items() if "negative" in v.lower()), None)
    num_classes = probs.shape[1]
    if pos_idx is None or neg_idx is None:
        logger.warning(
            "id2label for '%s' lacks 'positive'/'negative' strings (%s) "
            "— falling back to positional convention (0=neg, last=pos)",
            model_name, id2label,
        )
        neg_idx = neg_idx if neg_idx is not None else 0
        pos_idx = pos_idx if pos_idx is not None else (num_classes - 1)

    # Build a canonical label map: int index → "negative"/"neutral"/"positive"
    _canonical = {}
    for idx, raw in id2label.items():
        low = raw.lower()
        if "positive" in low:
            _canonical[idx] = "positive"
        elif "negative" in low:
            _canonical[idx] = "negative"
        elif "neutral" in low:
            _canonical[idx] = "neutral"
        else:
            _canonical[idx] = "positive" if idx == pos_idx else "negative"

    is_tr = (model_name == "tr_sentiment")

    results = []
    for i in range(len(texts)):
        p = probs[i]
        predicted_idx = int(np.argmax(p))
        confidence = float(p[predicted_idx])
        raw_label = _canonical.get(predicted_idx, "neutral")

        if is_tr and confidence < settings.neutral_confidence_threshold:
            label = "neutral"
            score = 0.0
        else:
            label = raw_label
            score = float(p[pos_idx]) - float(p[neg_idx])

        results.append({
            "label": label,
            "score": round(score, 4),
            "confidence": round(confidence, 4),
        })

    return results


def analyze_sentiment_batch(
    texts: list[str],
    language_hints: list[str] | None = None,
) -> list[dict]:
    """Batch sentiment analysis with per-item language routing.

    Args:
        texts:          list of input texts
        language_hints: per-item language codes ("en" / "tr"); falls back to
                        "en" if None or unknown.

    Returns:
        list of {"label": str, "score": float, "confidence": float}
    """
    n = len(texts)
    if n == 0:
        return []

    if language_hints is None:
        language_hints = ["en"] * n

    # Group indices by model name.
    model_groups: dict[str, list[int]] = {}
    for idx, lang in enumerate(language_hints):
        model_name = _LANG_TO_MODEL.get(lang, _DEFAULT_MODEL)
        model_groups.setdefault(model_name, []).append(idx)

    results: list[dict | None] = [None] * n

    for model_name, indices in model_groups.items():
        batch_texts = [texts[i] for i in indices]
        batch_results = _run_sentiment_model(model_name, batch_texts)
        for j, original_idx in enumerate(indices):
            results[original_idx] = batch_results[j]

    return results  # type: ignore[return-value]
