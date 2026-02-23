import gc
import logging
import threading

from fastapi import APIRouter, HTTPException

from app.config import settings
from app.schemas.requests import AnalyzeBatchRequest, EmbedRequest, EmbedBatchRequest
from app.schemas.responses import (
    AnalyzeResponse, AnalyzeBatchResponse, EmbedResponse, EmbedBatchResponse,
)
from app.services.sentiment import analyze_sentiment_batch
from app.services.embedding import (
    embed_texts,
    classify_articles_batch_hierarchical,
)

logger = logging.getLogger(__name__)

# Global lock preventing concurrent ONNX inference.
# Covers all three sessions (gte_embeddings, en_sentiment, tr_sentiment).
# On a 2-core Pi 5, sequential execution under one lock is faster than
# context-switching between parallel sessions.
_inference_lock = threading.Lock()

router = APIRouter(prefix="/ai", tags=["ai"])


@router.post("/analyze/batch", response_model=AnalyzeBatchResponse)
def analyze_batch(req: AnalyzeBatchRequest):
    """Batch analysis: embedding + sentiment + classification.

    Three-model architecture:
    - _inference_lock covers both the GTE embedding pass AND both sentiment
      ONNX passes (all three sessions share the same lock).
    - LogReg classification (head_primary, head_secondary) and cosine mood
      scoring run after the lock is released — CPU-only, no ONNX session.
    - gc.collect() only on larger batches (≥8) to avoid latency on small ones.

    Token budget: effective_max_length = embedding_max_length // len(items)
    so peak memory stays flat regardless of batch size.
    """
    try:
        texts = [item.text for item in req.items]
        language_hints = [item.language for item in req.items]
        effective_max = settings.embedding_max_length // max(len(texts), 1)

        with _inference_lock:
            embeddings = embed_texts(texts, max_length=effective_max)
            sentiments = analyze_sentiment_batch(texts, language_hints=language_hints)

        # Classification via LogReg heads + cosine moods — no ONNX, no lock.
        category_hints = [
            (item.primary_category_hint, item.secondary_category_hint)
            for item in req.items
        ]
        classifications = classify_articles_batch_hierarchical(
            embeddings,
            category_hints=category_hints,
        )

        result = AnalyzeBatchResponse(
            results=[
                AnalyzeResponse(
                    sentiment=sentiments[i],
                    classification=classifications[i],
                    embedding=embeddings[i].tolist(),
                )
                for i in range(len(texts))
            ]
        )
        if len(texts) >= 8:
            gc.collect()
        return result
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))


@router.post("/embed", response_model=EmbedResponse)
def embed(req: EmbedRequest):
    """Generate embedding for a single text.

    Sync handler — auto-threadpooled by FastAPI to avoid blocking the event loop.
    Single text always gets the full embedding_max_length (8192 tokens).
    """
    try:
        with _inference_lock:
            emb = embed_texts([req.text])[0]
        return EmbedResponse(embedding=emb.tolist())
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))


@router.post("/embed/batch", response_model=EmbedBatchResponse)
def embed_batch(req: EmbedBatchRequest):
    """Generate embeddings for a batch of texts.

    Sync handler — auto-threadpooled by FastAPI to avoid blocking the event loop.
    Token budget applied: each text gets embedding_max_length // batch_size tokens.
    """
    try:
        effective_max = settings.embedding_max_length // max(len(req.texts), 1)
        with _inference_lock:
            embeddings = embed_texts(req.texts, max_length=effective_max)

        result = EmbedBatchResponse(embeddings=[e.tolist() for e in embeddings])
        if len(req.texts) >= 8:
            gc.collect()
        return result
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
