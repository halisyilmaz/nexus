"""
Embedding service — unified mmBERT-base backbone.
No prefix convention (unlike E5's passage:/query:).
Also handles classification via cosine similarity against taxonomy embeddings.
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


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    return vectors / norms


def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed a list of texts using the unified mmBERT-base backbone.

    No prefix convention — mmBERT doesn't use passage:/query: prefixes.
    Returns numpy array of shape (N, 768), L2-normalized.
    """
    session = get_session("backbone")
    tokenizer = get_tokenizer("backbone")

    inputs = tokenizer(
        texts,
        return_tensors="np",
        truncation=True,
        max_length=settings.backbone_max_length,
        padding=True,
    )

    # Use input names cached at model load time — avoids repeated get_inputs() syscall.
    input_names = get_session_input_names("backbone")
    ort_inputs = {k: v for k, v in inputs.items() if k in input_names}
    outputs = session.run(None, ort_inputs)[0]

    # Mean pooling over token dimension
    attention_mask = inputs["attention_mask"]
    mask_expanded = np.expand_dims(attention_mask, axis=-1).astype(np.float32)
    sum_embeddings = np.sum(outputs * mask_expanded, axis=1)
    sum_mask = np.sum(mask_expanded, axis=1)
    embeddings = sum_embeddings / np.maximum(sum_mask, 1e-9)

    return _normalize(embeddings)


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

    Returns (secondary_name, secondary_score, top_secondaries).
    """
    sub_embs = get_subcategory_embeddings(primary_idx)
    if sub_embs.shape[0] == 0:
        return None, None, []
    sub_scores = sub_embs @ emb_1d
    sub_sorted = np.argsort(sub_scores)[::-1][:top_k]
    sub_names = get_subcategory_names(primary_idx)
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

    # Stage 1: Primary scores
    if is_loaded("head_primary"):
        head_primary = get_classifier("head_primary")
        label_map = get_label_map("head_primary")
        probs = head_primary.predict_proba(emb_1d.reshape(1, -1))[0]
        primary_scores = np.zeros(len(primary_names), dtype=np.float32)
        for i, p in enumerate(probs):
            cat_name = label_map[i]
            if cat_name in primary_names:
                idx = primary_names.index(cat_name)
                primary_scores[idx] = float(p)
    else:
        primary_scores = primary_embs @ emb_1d  # (N_primaries,)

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

    # Stage 2: Subcategory resolution
    best_primary_idx: int | None = None
    best_secondary_idx: int | None = None
    best_sub_score = -1.0
    winning_sub_scores: np.ndarray | None = None

    for primary_idx in candidates:
        sub_embs = get_subcategory_embeddings(primary_idx)
        if sub_embs.shape[0] == 0:
            continue
        sub_scores = sub_embs @ emb_1d
        top_sub_idx = int(np.argmax(sub_scores))
        if float(sub_scores[top_sub_idx]) > best_sub_score:
            best_primary_idx = primary_idx
            best_secondary_idx = top_sub_idx
            best_sub_score = float(sub_scores[top_sub_idx])
            winning_sub_scores = sub_scores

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
    secondary_cat = (
        get_subcategory_names(best_primary_idx)[best_secondary_idx]
        if best_secondary_idx is not None else None
    )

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
        embedding: 768-dim embedding (will be normalized internally)
        top_k: number of top entries to return for UI display
        primary_hint: if set, locks primary category (from feed metadata)
        secondary_hint: if set with primary_hint, skips classification entirely
    """
    emb = _normalize(embedding.reshape(1, -1))[0]  # (768,)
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
        probs = head_primary.predict_proba(embs)  # (N, num_classes)
        all_primary_scores = np.zeros((n, num_primaries), dtype=np.float32)
        for clf_idx, cat_name in label_map.items():
            if cat_name in primary_names:
                tax_idx = primary_names.index(cat_name)
                all_primary_scores[:, tax_idx] = probs[:, clf_idx]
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

        best_primary_idx: int | None = None
        best_secondary_idx: int | None = None
        best_sub_score = -1.0
        winning_sub_scores: np.ndarray | None = None
        emb_i = embs[i]

        for pidx in candidates:
            sub_embs = get_subcategory_embeddings(pidx)
            if sub_embs.shape[0] == 0:
                continue
            sub_scores = sub_embs @ emb_i
            top_sub = int(np.argmax(sub_scores))
            if float(sub_scores[top_sub]) > best_sub_score:
                best_primary_idx = pidx
                best_secondary_idx = top_sub
                best_sub_score = float(sub_scores[top_sub])
                winning_sub_scores = sub_scores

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
        secondary_cat = (
            get_subcategory_names(best_primary_idx)[best_secondary_idx]
            if best_secondary_idx is not None else None
        )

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

    embs = _normalize(embeddings)  # (N, 768)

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
