import json
import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# Primary categories: list of dicts with name, description, subcategories
_primaries: list[dict] = []
_primary_names: list[str] = []
_subcategory_names: list[list[str]] = []

# Moods: unchanged flat structure
_moods: list[dict] = []

# Embeddings
_primary_embeddings: np.ndarray | None = None
_subcategory_embeddings: list[np.ndarray] = []
_mood_embeddings: np.ndarray | None = None


def load_taxonomy(taxonomy_dir: Path) -> None:
    """Load hierarchical categories and moods from JSON files."""
    global _primaries, _primary_names, _subcategory_names, _moods

    categories_path = taxonomy_dir / "categories_v3.json"
    moods_path = taxonomy_dir / "moods.json"

    with open(categories_path) as f:
        _primaries = json.load(f)["categories"]
    with open(moods_path) as f:
        _moods = json.load(f)["moods"]

    _primary_names = [p["name"] for p in _primaries]
    _subcategory_names = [
        [s["name"] for s in p.get("niches", [])] for p in _primaries
    ]

    total_subs = sum(len(s) for s in _subcategory_names)
    logger.info(
        "Loaded %d primaries (%d subcategories) and %d moods",
        len(_primaries), total_subs, len(_moods),
    )


def compute_taxonomy_embeddings(embed_fn) -> None:
    """Pre-compute embeddings for all primary, subcategory, and mood descriptions.

    Uses 'passage:' prefix for symmetric similarity — categories are passages
    about a topic, not short queries.
    """
    global _primary_embeddings, _subcategory_embeddings, _mood_embeddings

    # Primary embeddings: (N_primaries, 768)
    primary_texts = [f"passage: {p['description']}" for p in _primaries]
    _primary_embeddings = embed_fn(primary_texts)

    # Subcategory embeddings: list of (N_subs, 768) per primary
    _subcategory_embeddings = []
    for primary in _primaries:
        subs = primary.get("niches", [])
        if subs:
            sub_texts = [f"passage: {s['description']}" for s in subs]
            _subcategory_embeddings.append(embed_fn(sub_texts))
        else:
            _subcategory_embeddings.append(np.empty((0, _primary_embeddings.shape[1])))

    # Mood embeddings: (N_moods, 768)
    mood_texts = [f"passage: {m['description']}" for m in _moods]
    _mood_embeddings = embed_fn(mood_texts)

    total_subs = sum(e.shape[0] for e in _subcategory_embeddings)
    logger.info(
        "Loaded %d primaries (%d subcategories) — primary embeddings: %s",
        len(_primaries), total_subs, _primary_embeddings.shape,
    )
    logger.info("Mood embeddings: %s", _mood_embeddings.shape)


def get_primaries() -> list[dict]:
    return _primaries


def get_primary_names() -> list[str]:
    return _primary_names


def get_subcategory_names(primary_idx: int) -> list[str]:
    return _subcategory_names[primary_idx]


def get_primary_embeddings() -> np.ndarray | None:
    return _primary_embeddings


def get_subcategory_embeddings(primary_idx: int) -> np.ndarray:
    return _subcategory_embeddings[primary_idx]


def get_moods() -> list[dict]:
    return _moods


def get_mood_embeddings() -> np.ndarray | None:
    return _mood_embeddings
