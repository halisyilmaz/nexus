#!/usr/bin/env python3
"""
[DEPRECATED] Sentiment LogReg Head Trainer
==========================================
This script is no longer used in production.

Sentiment analysis is now handled by two dedicated ONNX models at inference
time (no LogReg head required):
  - en_sentiment : cardiffnlp/twitter-roberta-base-sentiment-latest (3-class)
  - tr_sentiment : savasy/bert-base-turkish-sentiment-cased (2-class)

See app/services/sentiment.py for the current implementation.
See download_models.py for the ONNX export pipeline.

This file is kept for historical reference only.
"""

import json
import logging
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sentence_transformers import SentenceTransformer

# ──────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT_DIR / "ai-engine" / "models" / "classifiers" / "sentiment"

BASE_MODEL = "Alibaba-NLP/gte-multilingual-base"  # DEPRECATED — not used at inference

BATCH_SIZE = 64
RANDOM_STATE = 42
C_REGULARIZATION = 1.0
MAX_ITER = 1000
# Cap per-language dataset size to keep training fast
MAX_SAMPLES_PER_LANG = 30000

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("frozen-sentiment-train")


# ──────────────────────────────────────────────────────────────────────
# Data Loading
# ──────────────────────────────────────────────────────────────────────
def load_english_data(max_samples: int) -> tuple[list[str], list[str]]:
    """Load SST-2 + IMDB from HuggingFace datasets."""
    from datasets import load_dataset

    texts: list[str] = []
    labels: list[str] = []

    # SST-2: short sentences (movie review excerpts)
    log.info("Loading SST-2 ...")
    ds_sst2 = load_dataset("stanfordnlp/sst2")
    label_map_sst2 = {0: "negative", 1: "positive"}
    for split in ["train", "validation"]:
        for row in ds_sst2[split]:
            texts.append(row["sentence"])
            labels.append(label_map_sst2[row["label"]])
    log.info("  SST-2: %d samples", len(texts))

    # IMDB: full-length reviews — structurally closer to news articles and
    # transcripts, which are the primary production use-case.
    log.info("Loading IMDB ...")
    ds_imdb = load_dataset("imdb")
    imdb_label_map = {0: "negative", 1: "positive"}
    prev = len(texts)
    for split in ["train", "test"]:
        for row in ds_imdb[split]:
            texts.append(row["text"])
            labels.append(imdb_label_map[row["label"]])
    log.info("  IMDB: %d samples", len(texts) - prev)

    # Shuffle and cap to MAX_SAMPLES_PER_LANG.
    combined = list(zip(texts, labels))
    np.random.seed(RANDOM_STATE)
    np.random.shuffle(combined)
    combined = combined[:max_samples]
    texts_t, labels_t = zip(*combined)
    texts, labels = list(texts_t), list(labels_t)
    log.info("  English total (SST-2 + IMDB, capped at %d): %d", max_samples, len(texts))
    return texts, labels


def load_turkish_data(max_samples: int) -> tuple[list[str], list[str]]:
    """Load Turkish sentiment dataset from HuggingFace."""
    from datasets import load_dataset

    log.info("Loading Turkish sentiment data...")
    ds = load_dataset("winvoker/turkish-sentiment-analysis-dataset")

    texts, labels = [], []
    for row in ds["train"]:
        text = row.get("text", row.get("sentence", ""))
        label = row.get("label", row.get("sentiment", -1))
        if not text or label is None:
            continue
        # Map: 1 = positive, 0 = negative (standard convention)
        if isinstance(label, int):
            if label == 1:
                labels.append("positive")
            elif label == 0:
                labels.append("negative")
            else:
                continue
        elif isinstance(label, str):
            if label.lower() in ("positive", "pozitif", "olumlu"):
                labels.append("positive")
            elif label.lower() in ("negative", "negatif", "olumsuz"):
                labels.append("negative")
            else:
                continue
        else:
            continue
        texts.append(text)

    combined = list(zip(texts, labels))
    np.random.seed(RANDOM_STATE)
    np.random.shuffle(combined)
    combined = combined[:max_samples]
    texts, labels = zip(*combined)
    log.info("  Turkish: %d samples", len(texts))
    return list(texts), list(labels)


# ──────────────────────────────────────────────────────────────────────
# Plotting
# ──────────────────────────────────────────────────────────────────────
def plot_confusion_matrix(y_true, y_pred, labels, save_path):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm_norm, annot=True, fmt=".3f", cmap="Blues",
        xticklabels=labels, yticklabels=labels, ax=ax, vmin=0, vmax=1,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title("Sentiment Confusion Matrix (Normalized)", fontsize=14)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    log.info("Confusion matrix saved → %s", save_path)


# ──────────────────────────────────────────────────────────────────────
# Main Pipeline
# ──────────────────────────────────────────────────────────────────────
def main():
    log.info("=" * 70)
    log.info("Frozen mmBERT-base Sentiment Classifier — Training Pipeline")
    log.info("=" * 70)

    # ── 1. Load datasets ────────────────────────────────────────────
    en_texts, en_labels = load_english_data(MAX_SAMPLES_PER_LANG)
    tr_texts, tr_labels = load_turkish_data(MAX_SAMPLES_PER_LANG)

    all_texts = en_texts + tr_texts
    all_labels = en_labels + tr_labels

    log.info("Total: %d samples (%d EN, %d TR)", len(all_texts), len(en_texts), len(tr_texts))

    # ── 2. Train/test split ─────────────────────────────────────────
    X_text_train, X_text_test, y_train_str, y_test_str = train_test_split(
        all_texts, all_labels, test_size=0.15, random_state=RANDOM_STATE, stratify=all_labels,
    )
    log.info("Train: %d, Test: %d", len(X_text_train), len(X_text_test))

    # Encode labels: negative=0, positive=1
    label_names = ["negative", "positive"]
    label_to_idx = {name: i for i, name in enumerate(label_names)}
    y_train = np.array([label_to_idx[l] for l in y_train_str])
    y_test = np.array([label_to_idx[l] for l in y_test_str])

    # ── 3. Extract Embeddings ───────────────────────────────────────
    log.info("\nLoading sentence-transformer: %s", BASE_MODEL)
    model = SentenceTransformer(BASE_MODEL, trust_remote_code=True)
    
    # Use GPU if available for faster embedding extraction
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    log.info("Using device: %s", device)

    log.info("Extracting %d train embeddings (batch_size=%d)...", len(X_text_train), BATCH_SIZE)
    t0 = time.time()
    X_train = model.encode(X_text_train, batch_size=BATCH_SIZE, show_progress_bar=True, normalize_embeddings=True)
    log.info("Train extraction took %.1fs", time.time() - t0)

    log.info("Extracting %d test embeddings...", len(X_text_test))
    t0 = time.time()
    X_test = model.encode(X_text_test, batch_size=BATCH_SIZE, show_progress_bar=True, normalize_embeddings=True)
    log.info("Test extraction took %.1fs", time.time() - t0)

    # ── 4. Train Logistic Regression Head ───────────────────────────
    log.info("\nTraining Logistic Regression ...")
    log.info("Hyperparams: max_iter=%d, C=%.1f, class_weight='balanced'", MAX_ITER, C_REGULARIZATION)

    clf = LogisticRegression(
        max_iter=MAX_ITER,
        C=C_REGULARIZATION,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    t0 = time.time()
    clf.fit(X_train, y_train)
    train_time = time.time() - t0
    log.info("Training complete in %.2fs", train_time)

    # ── 5. Evaluate ─────────────────────────────────────────────────
    log.info("\nEvaluating on Test Set ...")
    t0 = time.time()
    y_pred = clf.predict(X_test)
    eval_elapsed = time.time() - t0

    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro")
    f1_weighted = f1_score(y_test, y_pred, average="weighted")

    log.info("┌─────────────────────────────────────────┐")
    log.info("│  SENTIMENT RESULTS                      │")
    log.info("├─────────────────────────────────────────┤")
    log.info("│  Accuracy:        %.4f                │", acc)
    log.info("│  F1 (macro):      %.4f                │", f1_macro)
    log.info("│  F1 (weighted):   %.4f                │", f1_weighted)
    log.info("│  Eval time:       %.3fs               │", eval_elapsed)
    log.info("└─────────────────────────────────────────┘")

    report_str = classification_report(y_test, y_pred, target_names=label_names, digits=4)
    log.info("\nDetailed Classification Report:\n%s", report_str)

    # ── 6. Save Artifacts ───────────────────────────────────────────
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    plot_confusion_matrix(y_test, y_pred, labels=label_names, save_path=OUTPUT_DIR / "confusion_matrix.png")

    # Metrics JSON
    metrics = {
        "accuracy": float(acc),
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted),
        "training_time_seconds": float(train_time),
        "eval_time_seconds": float(eval_elapsed),
        "num_train_samples": len(X_text_train),
        "num_test_samples": len(X_text_test),
        "num_en_samples": len(en_texts),
        "num_tr_samples": len(tr_texts),
        "base_model": BASE_MODEL,
        "hyperparameters": {
            "c_reg": C_REGULARIZATION,
            "max_iter": MAX_ITER,
            "class_weight": "balanced",
        },
    }
    with open(OUTPUT_DIR / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    # Save classifier
    joblib_path = OUTPUT_DIR / "head_sentiment.joblib"
    joblib.dump(clf, str(joblib_path))
    log.info("Classifier saved → %s (%.2f MB)", joblib_path, joblib_path.stat().st_size / (1024 * 1024))

    # Save label map
    label_map = {i: name for i, name in enumerate(label_names)}
    with open(OUTPUT_DIR / "label_map.json", "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2, ensure_ascii=False)

    log.info("\n═══ PIPELINE COMPLETE ═══")


if __name__ == "__main__":
    main()
