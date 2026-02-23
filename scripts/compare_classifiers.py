#!/usr/bin/env python3
"""
Compare Classifiers: Cosine (Zero-Shot) vs. Trained LogReg for Primary AND Secondary

Evaluates two approaches on held-out test datasets:
  1. Cosine similarity against taxonomy description embeddings (zero-shot).
  2. Trained Logistic Regression heads (head_primary, head_secondary).

Primary evaluation uses the primary test dataset directly.
Secondary evaluation constrains predictions to niches under the *true*
primary category (simulating the hierarchical inference pipeline).

Usage:
  python scripts/compare_classifiers.py
"""

import json
import logging
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics import accuracy_score, f1_score

# ──────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent
TAXONOMY_JSON = ROOT_DIR / "config" / "taxonomy" / "categories_v3.json"

PRIMARY_TEST_CSV = ROOT_DIR / "datasets" / "test_primary_category_final_clean.csv"
SECONDARY_TEST_CSV = ROOT_DIR / "datasets" / "secondary_test.csv"

CLF_DIR = ROOT_DIR / "ai-engine" / "models" / "classifiers"
PRIMARY_HEAD = CLF_DIR / "primary_category" / "head_primary.joblib"
PRIMARY_LMAP = CLF_DIR / "primary_category" / "label_map.json"
SECONDARY_HEAD = CLF_DIR / "secondary_category" / "head_secondary.joblib"
SECONDARY_LMAP = CLF_DIR / "secondary_category" / "label_map.json"

BASE_MODEL = "Alibaba-NLP/gte-multilingual-base"
BATCH_SIZE = 32

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("compare-classifiers")


# ──────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────
def _load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _load_head(joblib_path: Path, lmap_path: Path):
    """Load a LogReg head + label map.  Returns (clf, label_list) or (None, None)."""
    if not joblib_path.exists() or not lmap_path.exists():
        log.warning("Head not found: %s", joblib_path)
        return None, None
    clf = joblib.load(joblib_path)
    raw = _load_json(lmap_path)
    labels = [raw[str(i)] for i in clf.classes_]
    return clf, labels


def _build_taxonomy(model, taxonomy_data: dict) -> dict:
    """Build taxonomy embeddings keyed by primary name.

    Returns dict[primary_name] -> {"names": [...], "embeddings": (N, 768)}.
    Also returns a flat list of primary descriptions for primary-level cosine.
    """
    primaries = {"names": [], "descriptions": [], "embeddings": None}
    secondaries: dict[str, dict] = {}

    for cat in taxonomy_data["categories"]:
        name = cat["name"]
        primaries["names"].append(name)
        primaries["descriptions"].append(cat["description"])

        niche_names, niche_texts = [], []
        for n in cat["niches"]:
            niche_names.append(n["name"])
            niche_texts.append(n["description"])

        # GTE multilingual: no prefix convention needed
        embs = model.encode(niche_texts, show_progress_bar=False, normalize_embeddings=True) \
            if niche_texts else np.empty((0, 768), dtype=np.float32)
        secondaries[name] = {"names": niche_names, "embeddings": embs}

    primaries["embeddings"] = model.encode(
        primaries["descriptions"], show_progress_bar=False, normalize_embeddings=True,
    )
    return {"primaries": primaries, "secondaries": secondaries}


def _report(title: str, y_true, y_pred_cosine, y_pred_trained) -> None:
    """Print a comparison table for one classification level."""
    acc_zs = accuracy_score(y_true, y_pred_cosine)
    f1_zs = f1_score(y_true, y_pred_cosine, average="macro", zero_division=0)
    acc_tr = accuracy_score(y_true, y_pred_trained)
    f1_tr = f1_score(y_true, y_pred_trained, average="macro", zero_division=0)

    log.info("")
    log.info("+" + "-" * 50 + "+")
    log.info("| %-48s |", title)
    log.info("+" + "=" * 50 + "+")
    log.info("| %-28s  Acc=%0.4f  F1=%0.4f |", "Cosine (zero-shot)", acc_zs, f1_zs)
    log.info("| %-28s  Acc=%0.4f  F1=%0.4f |", "LogReg (trained)", acc_tr, f1_tr)
    log.info("+" + "-" * 50 + "+")
    diff = acc_tr - acc_zs
    winner = "LogReg" if diff > 0.005 else "Cosine" if diff < -0.005 else "Tie"
    log.info("  Winner: %s  (delta=%.2f%%)", winner, diff * 100)


# ──────────────────────────────────────────────────────────────────────
# Primary evaluation
# ──────────────────────────────────────────────────────────────────────
def _eval_primary(embs: np.ndarray, y_true: list[str], taxonomy: dict) -> None:
    """Compare cosine vs LogReg for primary category classification."""
    pri = taxonomy["primaries"]
    pri_names = pri["names"]
    pri_embs = pri["embeddings"]

    # -- Cosine --
    scores = embs @ pri_embs.T  # (N, P)
    y_cosine = [pri_names[int(np.argmax(scores[i]))] for i in range(len(y_true))]

    # -- LogReg --
    clf, labels = _load_head(PRIMARY_HEAD, PRIMARY_LMAP)
    if clf is not None:
        probs = clf.predict_proba(embs)
        y_trained = [labels[int(np.argmax(probs[i]))] for i in range(len(y_true))]
    else:
        log.warning("head_primary not found — skipping LogReg primary eval")
        y_trained = y_cosine  # fallback for display

    _report("PRIMARY CLASSIFICATION", y_true, y_cosine, y_trained)


# ──────────────────────────────────────────────────────────────────────
# Secondary evaluation
# ──────────────────────────────────────────────────────────────────────
def _eval_secondary(embs: np.ndarray, y_true_pri: list[str],
                    y_true_sec: list[str], taxonomy: dict) -> None:
    """Compare cosine vs LogReg for secondary classification.

    Predictions are constrained to niches under the *true* primary.
    """
    secs = taxonomy["secondaries"]

    clf, labels = _load_head(SECONDARY_HEAD, SECONDARY_LMAP)
    trained_probs = clf.predict_proba(embs) if clf is not None else None

    y_cosine, y_trained = [], []

    for i in range(len(y_true_sec)):
        pri = y_true_pri[i]
        q = embs[i]

        if pri not in secs or not secs[pri]["names"]:
            y_cosine.append("UNKNOWN")
            y_trained.append("UNKNOWN")
            continue

        valid_names = secs[pri]["names"]
        valid_embs = secs[pri]["embeddings"]

        # -- Cosine --
        cos_scores = valid_embs @ q
        y_cosine.append(valid_names[int(np.argmax(cos_scores))])

        # -- LogReg (masked to valid niches) --
        if trained_probs is not None:
            valid_idx = [j for j, n in enumerate(labels) if n in valid_names]
            if valid_idx:
                masked = trained_probs[i][valid_idx]
                y_trained.append(labels[valid_idx[int(np.argmax(masked))]])
            else:
                y_trained.append(labels[int(np.argmax(trained_probs[i]))])
        else:
            y_trained.append(y_cosine[-1])

    _report("SECONDARY CLASSIFICATION (constrained by true primary)", y_true_sec, y_cosine, y_trained)

    # Per-primary breakdown
    pri_cats = sorted(set(y_true_pri))
    log.info("")
    log.info("%-25s | %4s | %7s | %7s | %s", "Primary", "N", "ZS Acc", "TR Acc", "Winner")
    log.info("-" * 70)
    for cat in pri_cats:
        mask = [p == cat for p in y_true_pri]
        if not any(mask):
            continue
        n = sum(mask)
        ts = [s for s, m in zip(y_true_sec, mask) if m]
        zs = [s for s, m in zip(y_cosine, mask) if m]
        tr = [s for s, m in zip(y_trained, mask) if m]
        az, at = accuracy_score(ts, zs), accuracy_score(ts, tr)
        d = at - az
        w = "LogReg" if d > 0.01 else "Cosine" if d < -0.01 else "Tie"
        log.info("%-25s | %4d | %0.4f  | %0.4f  | %s (%+.1f%%)", cat[:25], n, az, at, w, d * 100)


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────
def main():
    log.info("=" * 70)
    log.info("  Cosine vs LogReg — Primary AND Secondary Classification")
    log.info("=" * 70)

    taxonomy_data = _load_json(TAXONOMY_JSON)

    # 1. Load model + build taxonomy
    log.info("Loading sentence-transformer: %s", BASE_MODEL)
    model = SentenceTransformer(BASE_MODEL, trust_remote_code=True)
    taxonomy = _build_taxonomy(model, taxonomy_data)

    # 2. Primary evaluation
    if PRIMARY_TEST_CSV.exists():
        log.info("\n--- PRIMARY EVALUATION ---")
        df_pri = pd.read_csv(PRIMARY_TEST_CSV).dropna(subset=["category"])
        log.info("Primary test set: %d samples", len(df_pri))
        t0 = time.time()
        pri_embs = model.encode(
            df_pri["text"].tolist(), batch_size=BATCH_SIZE,
            show_progress_bar=True, normalize_embeddings=True,
        )
        log.info("Embedding extraction: %.1fs", time.time() - t0)
        _eval_primary(pri_embs, df_pri["category"].tolist(), taxonomy)
    else:
        log.warning("Primary test CSV not found: %s — skipping", PRIMARY_TEST_CSV)

    # 3. Secondary evaluation
    if SECONDARY_TEST_CSV.exists():
        log.info("\n--- SECONDARY EVALUATION ---")
        df_sec = pd.read_csv(SECONDARY_TEST_CSV).dropna(subset=["label", "label_secondary"])
        log.info("Secondary test set: %d samples", len(df_sec))
        t0 = time.time()
        sec_embs = model.encode(
            df_sec["text"].tolist(), batch_size=BATCH_SIZE,
            show_progress_bar=True, normalize_embeddings=True,
        )
        log.info("Embedding extraction: %.1fs", time.time() - t0)
        _eval_secondary(
            sec_embs,
            df_sec["label"].tolist(),
            df_sec["label_secondary"].tolist(),
            taxonomy,
        )
    else:
        log.warning("Secondary test CSV not found: %s — skipping", SECONDARY_TEST_CSV)

    log.info("\n=== COMPARISON COMPLETE ===")


if __name__ == "__main__":
    main()
