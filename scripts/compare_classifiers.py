#!/usr/bin/env python3
"""
Compare Classifiers: Zero-Shot vs. Trained Logistic Head for Secondary Category

This script evaluates and compares two approaches to secondary category (niche) classification:
1. Zero-Shot: using cosine similarity between embeddings and taxonomy niche descriptions.
2. Trained: using the Logistic Regression head trained on the secondary dataset.

The evaluation mimics a hierarchical logic by providing the true primary
category as a constraint/hint, allowing us to focus specifically on the
model's ability to pick the right niche within a known parent category.

Usage:
  python scripts/compare_classifiers.py
"""

import json
import logging
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics import accuracy_score, f1_score, classification_report

# We import the zero-shot matching logic if available.
# Since app/services/embedding.py requires the API context to be fully loaded,
# we will re-implement the pure numpy cosine similarity logic here to be standalone,
# using the exported embeddings if they exist, or generating them fresh from the taxonomy.

ROOT_DIR = Path(__file__).resolve().parent.parent
TEST_CSV = ROOT_DIR / "datasets" / "secondary_test.csv"
TAXONOMY_JSON = ROOT_DIR / "config" / "taxonomy" / "categories_v3.json"
TRAINED_MODEL_PATH = ROOT_DIR / "ai-engine" / "models" / "classifiers" / "secondary_category" / "head_secondary.joblib"
LABEL_MAP_PATH = ROOT_DIR / "ai-engine" / "models" / "classifiers" / "secondary_category" / "label_map.json"

BASE_MODEL = "jhu-clsp/mmBERT-base"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("compare-classifiers")


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    return vectors / norms


# No prefix convention for mmBERT-base (unlike E5's query:/passage: prefixes)


def load_test_data() -> pd.DataFrame:
    df = pd.read_csv(TEST_CSV)
    return df


def load_taxonomy_data():
    with open(TAXONOMY_JSON, encoding="utf-8") as f:
        return json.load(f)


def build_taxonomy_embeddings(model, taxonomy_data):
    """Generates embeddings for all niches mapped by their parent category."""
    log.info("Building embeddings for all categories and niches...")
    category_to_niches = {}
    
    for cat in taxonomy_data["categories"]:
        cat_name = cat["name"]
        niche_names = []
        niche_descriptions = []
        
        for niche in cat["niches"]:
            niche_names.append(niche["name"])
            # Format according to best practices: name + description
            text = f"{niche['name']}: {niche['description']}"
            niche_descriptions.append(text)
            
        # mmBERT-base: no prefix convention needed
        embs = model.encode(niche_descriptions, show_progress_bar=False, normalize_embeddings=True)
        
        category_to_niches[cat_name] = {
            "names": niche_names,
            "embeddings": _normalize(embs)
        }
    return category_to_niches


def main():
    log.info("=" * 70)
    log.info("Evaluating Zero-Shot vs Trained Secondary Classification")
    log.info("=" * 70)
    
    if not TRAINED_MODEL_PATH.exists():
        log.error(f"Trained model not found at {TRAINED_MODEL_PATH}. Run train_frozen_secondary.py first.")
        return

    # 1. Load data
    df = pd.read_csv(TEST_CSV)
    log.info("Loaded %d test samples from %s", len(df), TEST_CSV.name)
    
    # Ensure there are no NaNs in target columns
    df = df.dropna(subset=['label', 'label_secondary'])
    
    true_primaries = df["label"].tolist()
    true_secondaries = df["label_secondary"].tolist()
    texts = df["text"].tolist()

    # 2. Extract Embeddings
    log.info("\nLoading sentence-transformer: %s", BASE_MODEL)
    model = SentenceTransformer(BASE_MODEL)
    
    # We embed the queries
    log.info("Extracting embeddings for %d queries...", len(texts))
    t0 = time.time()
    query_embs = model.encode(texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True)
    query_embs = _normalize(query_embs)
    log.info("Query extraction took %.1fs", time.time() - t0)

    # 3. Setup Zero-Shot Classifier
    taxonomy_data = load_taxonomy_data()
    taxonomy_cache = build_taxonomy_embeddings(model, taxonomy_data)

    # 4. Setup Trained Classifier
    log.info("\nLoading trained Logistic Regression model...")
    clf = joblib.load(TRAINED_MODEL_PATH)
    
    with open(LABEL_MAP_PATH, encoding="utf-8") as f:
        label_map_dict = json.load(f)

    # The model might only have been trained on a subset of the 149 niches.
    # clf.classes_ contains the actual integer labels (from the LabelEncoder) that correspond to the columns of trained_probs.
    trained_labels_for_probs = [label_map_dict[str(cls_idx)] for cls_idx in clf.classes_]
    
    # Get all class probabilities for all samples at once
    log.info("Predicting probabilities from trained model...")
    t0 = time.time()
    trained_probs = clf.predict_proba(query_embs)
    log.info("Trained prediction took %.1fs", time.time() - t0)

    # 5. Evaluate
    log.info("\nEvaluating approach comparisons constrained by True Primary Category...")
    
    y_pred_zeroshot = []
    y_pred_trained = []
    
    for i in range(len(df)):
        true_primary = true_primaries[i]
        q_emb = query_embs[i]
        
        # We need the list of valid niches for THIS primary category
        if true_primary not in taxonomy_cache:
            # If primary label in data doesn't match taxonomy, default to raw prediction
            y_pred_zeroshot.append("UNKNOWN")
            # For trained mask, just take argmax over all available classes
            y_pred_trained.append(trained_labels_for_probs[np.argmax(trained_probs[i])])
            continue
            
        valid_niche_names = taxonomy_cache[true_primary]["names"]
        
        # ===== ZERO SHOT EVALUATION =====
        valid_embs = taxonomy_cache[true_primary]["embeddings"]
        # cosine similarity
        scores = valid_embs @ q_emb
        best_idx = int(np.argmax(scores))
        y_pred_zeroshot.append(valid_niche_names[best_idx])
        
        # ===== TRAINED MODEL EVALUATION =====
        # Mask probabilities using the valid niches only
        # Find indices in trained_labels_for_probs corresponding to valid_niche_names
        valid_indices = [j for j, name in enumerate(trained_labels_for_probs) if name in valid_niche_names]
        
        if valid_indices:
            # Get subset of probabilities
            masked_probs = trained_probs[i][valid_indices]
            best_valid_idx = valid_indices[np.argmax(masked_probs)]
            y_pred_trained.append(trained_labels_for_probs[best_valid_idx])
        else:
            # Fallback if somehow no valid niches are in the trained model
            y_pred_trained.append(trained_labels_for_probs[np.argmax(trained_probs[i])])

    # 6. Report metrics
    acc_zs = accuracy_score(true_secondaries, y_pred_zeroshot)
    f1_zs = f1_score(true_secondaries, y_pred_zeroshot, average="macro")
    
    acc_tr = accuracy_score(true_secondaries, y_pred_trained)
    f1_tr = f1_score(true_secondaries, y_pred_trained, average="macro")
    
    log.info("\n┌───────────────────────────────────────────────┐")
    log.info("│        SECONDARY CLASSIFICATION RESULTS       │")
    log.info("┝━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┥")
    log.info("│ Zero-Shot Accuracy:      %.4f                │", acc_zs)
    log.info("│ Zero-Shot F1 (macro):    %.4f                │", f1_zs)
    log.info("├───────────────────────────────────────────────┤")
    log.info("│ Trained Accuracy:        %.4f                │", acc_tr)
    log.info("│ Trained F1 (macro):      %.4f                │", f1_tr)
    log.info("└───────────────────────────────────────────────┘\n")

    # Optionally print per-primary comparison
    primary_cats = sorted(list(set(true_primaries)))
    log.info(f"{'Primary Category':<25} | {'N' :<4} | {'ZS Acc' :<7} | {'Tr Acc' :<7} | {'Win/Loss':<10}")
    log.info("-" * 70)
    
    for cat in primary_cats:
        mask = [p == cat for p in true_primaries]
        if not any(mask): continue
        n = sum(mask)
        
        ts_subset = [s for s, m in zip(true_secondaries, mask) if m]
        zs_subset = [s for s, m in zip(y_pred_zeroshot, mask) if m]
        tr_subset = [s for s, m in zip(y_pred_trained, mask) if m]
        
        acc_z = accuracy_score(ts_subset, zs_subset)
        acc_t = accuracy_score(ts_subset, tr_subset)
        
        diff = acc_t - acc_z
        indicator = "🟢 TR wins" if diff > 0.01 else "🔴 ZS wins" if diff < -0.01 else "⚪ Tie"
        
        log.info(f"{cat[:25]:<25} | {n:<4} | {acc_z:.4f}  | {acc_t:.4f}  | {indicator} (+{diff*100:+.1f}%)")

if __name__ == "__main__":
    main()
