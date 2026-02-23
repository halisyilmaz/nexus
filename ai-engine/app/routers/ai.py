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
    embed_passage, embed_query, embed_texts,
    classify_articles_batch_hierarchical,
)

logger = logging.getLogger(__name__)

# Global lock to prevent ONNX from simultaneously processing multiple heavy batches.
# This ensures that our peak RAM usage remains around ~3GB even if 40 concurrent requests arrive,
# completely avoiding a 4GB Docker OOM crash.
_inference_lock = threading.Lock()

router = APIRouter(prefix="/ai", tags=["ai"])


@router.post("/analyze/batch", response_model=AnalyzeBatchResponse)
def analyze_batch(req: AnalyzeBatchRequest):
    """Batch analysis: sentiment + embedding + classification in minimal forward passes.

    Declared as a sync handler so FastAPI runs it in a threadpool,
    preventing blocking ONNX inference from stalling the event loop.

    - Single ONNX forward pass for all embeddings
    - One ONNX forward pass per language for sentiment
    - Single matrix multiply for all classifications
    """
    try:
        texts = [item.text for item in req.items]
        languages = [item.language for item in req.items]

        with _inference_lock:
            # Single forward pass for all embeddings
            prefixed = [f"passage: {t}" for t in texts]
            embeddings = embed_texts(prefixed)

            # One forward pass per language for sentiment
            sentiments: list[dict | None] = [None] * len(texts)
            for lang in set(languages):
                indices = [i for i, l in enumerate(languages) if l == lang]
                lang_texts = [texts[i] for i in indices]
                lang_results = analyze_sentiment_batch(lang_texts, lang)
                for idx, result in zip(indices, lang_results):
                    sentiments[idx] = result

            # Classification with optional feed-level hints
            category_hints = [
                (item.primary_category_hint, item.secondary_category_hint)
                for item in req.items
            ]
            # Only pass hints if any are actually set (preserves vectorized fast path)
            has_hints = any(h[0] or h[1] for h in category_hints)
            classifications = classify_articles_batch_hierarchical(
                embeddings,
                category_hints=category_hints if has_hints else None,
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
            if req.is_query:
                emb = embed_query(req.text)
            else:
                emb = embed_passage(req.text)
        return EmbedResponse(embedding=emb.tolist())
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))


@router.post("/embed/batch", response_model=EmbedBatchResponse)
def embed_batch(req: EmbedBatchRequest):
    """Generate embeddings for a batch of texts.

    Sync handler — auto-threadpooled by FastAPI to avoid blocking the event loop.
    """
    try:
        prefix = "query: " if req.is_query else "passage: "
        prefixed = [f"{prefix}{t}" for t in req.texts]
        
        with _inference_lock:
            embeddings = embed_texts(prefixed)
            
        result = EmbedBatchResponse(embeddings=[e.tolist() for e in embeddings])
        gc.collect()
        return result
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
