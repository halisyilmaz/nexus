import gc
import logging
import threading

from fastapi import APIRouter, HTTPException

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

# Global lock to prevent concurrent ONNX inference.
# Single backbone session — one lock suffices for all tasks.
_inference_lock = threading.Lock()

router = APIRouter(prefix="/ai", tags=["ai"])


@router.post("/analyze/batch", response_model=AnalyzeBatchResponse)
def analyze_batch(req: AnalyzeBatchRequest):
    """Batch analysis: embedding + sentiment + classification in minimal passes.

    Unified mmBERT-base backbone:
    - _inference_lock wraps only the ONNX forward pass (embed_texts).
    - Sentiment (LogReg) and classification (LogReg/cosine) run after the lock
      is released — they do not touch the ONNX session.
    """
    try:
        texts = [item.text for item in req.items]

        # Lock only the ONNX session — releases before LogReg/cosine work.
        with _inference_lock:
            embeddings = embed_texts(texts)

        # Sentiment via LogReg on pre-computed embeddings (no ONNX, no lock).
        sentiments = analyze_sentiment_batch(texts, embeddings=embeddings)

        # Classification — always pass hints; function partitions hinted/unhinted.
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
        gc.collect()
        return result
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))


@router.post("/embed", response_model=EmbedResponse)
def embed(req: EmbedRequest):
    """Generate embedding for a single text.

    Sync handler — auto-threadpooled by FastAPI to avoid blocking the event loop.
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
    """
    try:
        with _inference_lock:
            embeddings = embed_texts(req.texts)

        result = EmbedBatchResponse(embeddings=[e.tolist() for e in embeddings])
        gc.collect()
        return result
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
