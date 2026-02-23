"""
Embedding service — Alibaba-NLP/gte-multilingual-base backbone.

GTE ONNX output structure (torch.onnx.export wrapper, download_models.py):
  outputs[0] = sentence_embedding  (batch × 768)  ← single output, use this
  The GTEEmbeddingWrapper bakes CLS pooling (last_hidden_state[:, 0, :]) and
  L2-normalisation directly into the ONNX graph, so no post-processing needed.
  Inputs: input_ids, attention_mask  (no token_type_ids — GTE omits them).

Dynamic token budget: effective_max_length = embedding_max_length // len(texts)
so a 16-item batch gets 512 tokens each (same as sentiment cap) while a
single long transcript gets the full 8192.
"""

import logging

import numpy as np

from app.config import settings
from app.models.loader import get_session, get_session_input_names, get_tokenizer, is_loaded, get_classifier, get_label_map
from app.taxonomy import (
    get_primary_names, get_subcategory_names,
    get_primary_embeddings, get_subcategory_embeddings,
    get_moods, get_mood_embeddings,
)

logger = logging.getLogger(__name__)


def embed_texts(texts: list[str], max_length: int | None = None) -> np.ndarray:
    """Embed a list of texts using GTE-multilingual-base.

    Uses the torch.onnx.export GTE model; output[0] is the sentence embedding
    (CLS pooling + L2-norm baked into the ONNX graph — no post-processing needed).

    Args:
        texts:      list of input strings
        max_length: token truncation limit; if None, computes dynamically as
                    ``embedding_max_length // len(texts)`` to honour the token
                    budget (num_items × max_length ≤ 8192).

    Returns:
        numpy array of shape (N, 768), L2-normalised.
    """
    session = get_session("gte_embeddings")
    tokenizer = get_tokenizer("gte_embeddings")

    effective_max = max_length if max_length is not None else (
        settings.embedding_max_length // max(len(texts), 1)
    )
    effective_max = max(effective_max, 1)

    inputs = tokenizer(
        texts,
        return_tensors="np",
        truncation=True,
        max_length=effective_max,
        padding="longest",
    )

    # Filter to only input tensors the model actually accepts (e.g. no token_type_ids).
    input_names = get_session_input_names("gte_embeddings")
    ort_inputs = {k: v for k, v in inputs.items() if k in input_names}

    # outputs[0] = sentence_embedding (batch × 768).
    # CLS pooling + L2-norm are baked into the ONNX graph by GTEEmbeddingWrapper.
    embeddings = session.run(None, ort_inputs)[0]

    return embeddings.astype(np.float32)


def _primary_scores(
    emb_1d: np.ndarray,
    primary_names: list[str],
    primary_embs: np.ndarray,
) -> np.ndarray:
    """Compute per-primary scores via LogReg head (preferred) or cosine fallback."""
    if is_loaded("head_primary"):
        head = get_classifier("head_primary")
        lmap = get_label_map("head_primary")
        probs = head.predict_proba(emb_1d.reshape(1, -1))[0]
        # Map through clf.classes_ — predict_proba columns align with classes_, not 0..N
        scores = np.zeros(len(primary_names), dtype=np.float32)
        for col_idx, prob in enumerate(probs):
            cat_name = lmap[int(head.classes_[col_idx])]
            if cat_name in primary_names:
                scores[primary_names.index(cat_name)] = float(prob)
        return scores
    return (primary_embs @ emb_1d).astype(np.float32)


def _secondary_scores_for_primary(
    emb_1d: np.ndarray,
    primary_idx: int,
) -> np.ndarray:
    """Compute per-subcategory scores within one primary via zero-shot cosine similarity
    against taxonomy description embeddings.
    """
    sub_names = get_subcategory_names(primary_idx)
    if not sub_names:
        return np.empty(0, dtype=np.float32)

# TODO: Re-enable this when head_secondary is available
#    if is_loaded("head_secondary"):
#        head = get_classifier("head_secondary")
#        lmap = get_label_map("head_secondary")
#        all_probs = head.predict_proba(emb_1d.reshape(1, -1))[0]
#        # Map through clf.classes_ — predict_proba columns align with classes_, not 0..N
#        col_names = [lmap[int(c)] for c in head.classes_]
#        scores = np.zeros(len(sub_names), dtype=np.float32)
#        for j, niche in enumerate(sub_names):
#            if niche in col_names:
#                scores[j] = float(all_probs[col_names.index(niche)])
#        return scores

    sub_embs = get_subcategory_embeddings(primary_idx)
    return (sub_embs @ emb_1d).astype(np.float32)


def _best_secondary_across_candidates(
    emb_1d: np.ndarray,
    candidates: list[int],
) -> tuple[int | None, float, np.ndarray | None]:
    """Pick the (primary, secondary) pair with the highest score across candidate primaries.

    Returns (best_primary_idx, best_sub_score, winning_sub_scores_array).
    """
    best_primary_idx: int | None = None
    best_sub_score = -1.0
    winning_sub_scores: np.ndarray | None = None

    for pidx in candidates:
        sub_scores = _secondary_scores_for_primary(emb_1d, pidx)
        if sub_scores.size == 0:
            continue
        top_val = float(sub_scores.max())
        if top_val > best_sub_score:
            best_primary_idx = pidx
            best_sub_score = top_val
            winning_sub_scores = sub_scores

    return best_primary_idx, best_sub_score, winning_sub_scores


def _classify_moods(emb_1d: np.ndarray, top_k: int = 3) -> list[dict]:
    """Classify mood for a single normalized (768,) embedding."""
    moods = get_moods()
    mood_emb = get_mood_embeddings()
    if mood_emb is None:
        return []
    mood_scores = mood_emb @ emb_1d  # (N_moods,)
    mood_sorted = np.argsort(mood_scores)[::-1][:top_k]
    return [
        {"name": moods[int(i)]["name"], "score": round(float(mood_scores[i]), 4)}
        for i in mood_sorted
    ]


def _resolve_subcategory(
    emb_1d: np.ndarray, primary_idx: int, top_k: int = 3,
) -> tuple[str | None, float | None, list[dict]]:
    """Find best subcategory within a locked primary.

    Uses head_secondary LogReg when loaded (masked to valid niches under this
    primary), falls back to cosine similarity against taxonomy embeddings.

    Returns (secondary_name, secondary_score, top_secondaries).
    """
    sub_names = get_subcategory_names(primary_idx)
    if not sub_names:
        return None, None, []

    sub_scores = _secondary_scores_for_primary(emb_1d, primary_idx)
    sub_sorted = np.argsort(sub_scores)[::-1][:top_k]
    best_idx = int(sub_sorted[0])
    top_secondaries = [
        {"name": sub_names[int(j)], "score": round(float(sub_scores[j]), 4)}
        for j in sub_sorted
    ]
    return sub_names[best_idx], round(float(sub_scores[best_idx]), 4), top_secondaries


def _classify_single_emb(
    emb_1d: np.ndarray,
    top_k: int = 3,
    primary_hint: str | None = None,
    secondary_hint: str | None = None,
) -> dict:
    """Core two-stage hierarchical classification for one normalized (768,) embedding.

    Hint behaviour:
      - Both hints set  → use them directly, skip cosine classification
      - Primary only    → lock primary, resolve subcategory via cosine
      - No hints        → full gap-based two-stage classification

    Mood is always computed via cosine similarity regardless of hints.
    """
    primary_names = get_primary_names()
    primary_embs = get_primary_embeddings()

    empty = {
        "primary_category": None,
        "secondary_category": None,
        "primary_score": None,
        "secondary_score": None,
        "top_primaries": [],
        "top_secondaries": [],
        "moods": [],
        "primary_mood": None,
    }

    if primary_embs is None or get_mood_embeddings() is None:
        return empty

    # ── Mood (always computed) ────────────────────────────────────────────
    top_moods = _classify_moods(emb_1d, top_k)

    # ── Both hints: skip classification entirely ─────────────────────────
    if primary_hint and secondary_hint:
        return {
            "primary_category": primary_hint,
            "secondary_category": secondary_hint,
            "primary_score": None,
            "secondary_score": None,
            "top_primaries": [{"name": primary_hint, "score": 1.0}],
            "top_secondaries": [{"name": secondary_hint, "score": 1.0}],
            "moods": top_moods,
            "primary_mood": top_moods[0]["name"] if top_moods else None,
        }

    # ── Primary hint only: lock primary, resolve subcategory ─────────────
    if primary_hint and primary_hint in primary_names:
        pidx = primary_names.index(primary_hint)
        secondary_cat, secondary_score, top_secondaries = _resolve_subcategory(
            emb_1d, pidx, top_k,
        )
        return {
            "primary_category": primary_hint,
            "secondary_category": secondary_cat,
            "primary_score": None,
            "secondary_score": secondary_score,
            "top_primaries": [{"name": primary_hint, "score": 1.0}],
            "top_secondaries": top_secondaries,
            "moods": top_moods,
            "primary_mood": top_moods[0]["name"] if top_moods else None,
        }

    # ── No hints: full gap-based two-stage classification ────────────────
    gap_threshold = settings.classification_gap_threshold

    # Stage 1: Primary scores (LogReg head → cosine fallback)
    primary_scores = _primary_scores(emb_1d, primary_names, primary_embs)
    sorted_idx = np.argsort(primary_scores)[::-1]

    gap_1_2 = float(primary_scores[sorted_idx[0]] - primary_scores[sorted_idx[1]])
    gap_1_3 = float(primary_scores[sorted_idx[0]] - primary_scores[sorted_idx[2]]) \
        if len(primary_names) > 2 else gap_1_2

    if gap_1_2 >= gap_threshold:
        candidates = [int(sorted_idx[0])]
    elif gap_1_3 >= gap_threshold:
        candidates = [int(sorted_idx[0]), int(sorted_idx[1])]
    else:
        candidates = [int(sorted_idx[0]), int(sorted_idx[1]), int(sorted_idx[2])]

    top_primaries = [
        {"name": primary_names[int(i)], "score": round(float(primary_scores[i]), 4)}
        for i in sorted_idx[:top_k]
    ]

    # Stage 2: Subcategory resolution (LogReg head → cosine fallback)
    best_primary_idx, best_sub_score, winning_sub_scores = _best_secondary_across_candidates(
        emb_1d, candidates,
    )

    top_secondaries: list[dict] = []
    if best_primary_idx is not None and winning_sub_scores is not None:
        sub_names = get_subcategory_names(best_primary_idx)
        sub_sorted = np.argsort(winning_sub_scores)[::-1][:top_k]
        top_secondaries = [
            {"name": sub_names[int(j)], "score": round(float(winning_sub_scores[j]), 4)}
            for j in sub_sorted
        ]

    if best_primary_idx is None:
        best_primary_idx = int(sorted_idx[0])

    primary_cat = primary_names[best_primary_idx]
    sub_names = get_subcategory_names(best_primary_idx)
    secondary_cat = None
    if winning_sub_scores is not None:
        secondary_cat = sub_names[int(np.argmax(winning_sub_scores))]

    return {
        "primary_category": primary_cat,
        "secondary_category": secondary_cat,
        "primary_score": round(float(primary_scores[best_primary_idx]), 4),
        "secondary_score": round(best_sub_score, 4) if best_sub_score > -1.0 else None,
        "top_primaries": top_primaries,
        "top_secondaries": top_secondaries,
        "moods": top_moods,
        "primary_mood": top_moods[0]["name"] if top_moods else None,
    }


def classify_article_hierarchical(
    embedding: np.ndarray,
    top_k: int = 3,
    primary_hint: str | None = None,
    secondary_hint: str | None = None,
) -> dict:
    """Hierarchical classification for a single article.

    Args:
        embedding: 768-dim L2-normalised embedding (from ONNX graph)
        top_k: number of top entries to return for UI display
        primary_hint: if set, locks primary category (from feed metadata)
        secondary_hint: if set with primary_hint, skips classification entirely
    """
    emb = embedding.reshape(-1)  # (768,) — already L2-normalised by ONNX graph
    return _classify_single_emb(emb, top_k=top_k, primary_hint=primary_hint, secondary_hint=secondary_hint)


def _classify_batch_no_hints(embs: np.ndarray, top_k: int) -> list[dict]:
    """Vectorised Stage-1 (single matmul) + per-article Stage-2 for a slice of
    *unhinted* articles.  `embs` must already be L2-normalised.
    """
    n = embs.shape[0]
    primary_embs = get_primary_embeddings()
    mood_emb = get_mood_embeddings()
    primary_names = get_primary_names()
    moods_list = get_moods()
    gap_threshold = settings.classification_gap_threshold
    num_primaries = len(primary_names)

    if is_loaded("head_primary"):
        head_primary = get_classifier("head_primary")
        label_map = get_label_map("head_primary")
        probs = head_primary.predict_proba(embs)  # (N, len(classes_))
        all_primary_scores = np.zeros((n, num_primaries), dtype=np.float32)
        # Map through clf.classes_ — predict_proba columns align with classes_
        for col_idx, cls_val in enumerate(head_primary.classes_):
            cat_name = label_map[int(cls_val)]
            if cat_name in primary_names:
                tax_idx = primary_names.index(cat_name)
                all_primary_scores[:, tax_idx] = probs[:, col_idx]
    else:
        all_primary_scores = embs @ primary_embs.T  # (N, P)

    all_sorted_idx = np.argsort(all_primary_scores, axis=1)[:, ::-1]

    all_mood_scores = embs @ mood_emb.T  # (N, M)
    all_mood_sorted = np.argsort(all_mood_scores, axis=1)[:, ::-1][:, :top_k]

    results = []
    for i in range(n):
        p_scores = all_primary_scores[i]
        s_idx = all_sorted_idx[i]

        gap_1_2 = float(p_scores[s_idx[0]] - p_scores[s_idx[1]])
        gap_1_3 = float(p_scores[s_idx[0]] - p_scores[s_idx[2]]) if num_primaries > 2 else gap_1_2

        if gap_1_2 >= gap_threshold:
            candidates = [int(s_idx[0])]
        elif gap_1_3 >= gap_threshold:
            candidates = [int(s_idx[0]), int(s_idx[1])]
        else:
            candidates = [int(s_idx[0]), int(s_idx[1]), int(s_idx[2])]

        top_primaries = [
            {"name": primary_names[int(j)], "score": round(float(p_scores[j]), 4)}
            for j in s_idx[:top_k]
        ]

        emb_i = embs[i]
        best_primary_idx, best_sub_score, winning_sub_scores = _best_secondary_across_candidates(
            emb_i, candidates,
        )

        top_secondaries: list[dict] = []
        if best_primary_idx is not None and winning_sub_scores is not None:
            sub_names = get_subcategory_names(best_primary_idx)
            sub_sorted = np.argsort(winning_sub_scores)[::-1][:top_k]
            top_secondaries = [
                {"name": sub_names[int(j)], "score": round(float(winning_sub_scores[j]), 4)}
                for j in sub_sorted
            ]

        if best_primary_idx is None:
            best_primary_idx = int(s_idx[0])

        primary_cat = primary_names[best_primary_idx]
        sub_names = get_subcategory_names(best_primary_idx)
        secondary_cat = None
        if winning_sub_scores is not None:
            secondary_cat = sub_names[int(np.argmax(winning_sub_scores))]

        m_sorted = all_mood_sorted[i]
        m_scores = all_mood_scores[i]
        top_moods = [
            {"name": moods_list[int(j)]["name"], "score": round(float(m_scores[j]), 4)}
            for j in m_sorted
        ]

        results.append({
            "primary_category": primary_cat,
            "secondary_category": secondary_cat,
            "primary_score": round(float(p_scores[best_primary_idx]), 4),
            "secondary_score": round(best_sub_score, 4) if best_sub_score > -1.0 else None,
            "top_primaries": top_primaries,
            "top_secondaries": top_secondaries,
            "moods": top_moods,
            "primary_mood": top_moods[0]["name"] if top_moods else None,
        })

    return results


def classify_articles_batch_hierarchical(
    embeddings: np.ndarray,
    top_k: int = 3,
    category_hints: list[tuple[str | None, str | None]] | None = None,
) -> list[dict]:
    """Hierarchical classification for N articles with optional category hints.

    Partitions the batch into two sets:
    - *Hinted* articles (feed has a primary/secondary category set): routed
      through the per-article constraint path.
    - *Unhinted* articles: processed via the vectorised Stage-1 matmul, which
      is 10-25x faster on a batch and must not be bypassed because a single
      other article in the batch has a hint.

    Args:
        embeddings:      (N, 768) article embeddings
        top_k:           number of top entries per article for UI display
        category_hints:  optional list of (primary_hint, secondary_hint) per article
    """
    n = embeddings.shape[0]
    if n == 0:
        return []

    primary_embs = get_primary_embeddings()
    mood_emb = get_mood_embeddings()

    empty = {
        "primary_category": None, "secondary_category": None,
        "primary_score": None, "secondary_score": None,
        "top_primaries": [], "top_secondaries": [],
        "moods": [], "primary_mood": None,
    }
    if primary_embs is None or mood_emb is None:
        return [empty] * n

    embs = embeddings  # already L2-normalised by ONNX graph

    # Partition indices by whether the article carries a feed-level hint.
    if category_hints is not None:
        hinted_idx   = [i for i, (p, s) in enumerate(category_hints) if p or s]
        unhinted_idx = [i for i, (p, s) in enumerate(category_hints) if not (p or s)]
    else:
        hinted_idx   = []
        unhinted_idx = list(range(n))

    results: list[dict | None] = [None] * n

    # Per-article path for articles that have feed-level category constraints.
    for i in hinted_idx:
        p_hint, s_hint = category_hints[i]  # type: ignore[index]
        results[i] = _classify_single_emb(
            embs[i], top_k=top_k, primary_hint=p_hint, secondary_hint=s_hint,
        )

    # Vectorised path for all remaining articles (single Stage-1 matmul).
    if unhinted_idx:
        unhinted_results = _classify_batch_no_hints(embs[unhinted_idx], top_k)
        for j, i in enumerate(unhinted_idx):
            results[i] = unhinted_results[j]

    return results  # type: ignore[return-value]
