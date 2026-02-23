#!/usr/bin/env python3
"""
Frozen GTE-multilingual-base Backbone Secondary Category (Niche) Classifier — Training & Evaluation
====================================================================================================
Trains a lightweight Scikit-Learn Logistic Regression head on top of
the frozen Alibaba-NLP/gte-multilingual-base embeddings to predict
secondary categories (niches).

Usage:
  python scripts/train_frozen_secondary.py
"""

import json
import logging
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.preprocessing import LabelEncoder
from sentence_transformers import SentenceTransformer

# ──────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent
TRAIN_CSV = ROOT_DIR / "datasets" / "secondary_train.csv"
TEST_CSV = ROOT_DIR / "datasets" / "secondary_test.csv"
TAXONOMY_JSON = ROOT_DIR / "config" / "taxonomy" / "categories_v3.json"
OUTPUT_DIR = ROOT_DIR / "ai-engine" / "models" / "classifiers" / "secondary_category"

BASE_MODEL = "Alibaba-NLP/gte-multilingual-base"

# Training hyperparameters
MAX_SEQ_LENGTH = 512
BATCH_SIZE = 32
RANDOM_STATE = 42
# Logistic Regression hyperparams
C_REGULARIZATION = 1.0
MAX_ITER = 1000

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("frozen-secondary-train")


# ──────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────
def load_taxonomy_labels(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    niches = []
    for cat in data["categories"]:
        for n in cat["niches"]:
            niches.append(n["name"])
    return niches


def load_data(csv_path: Path):
    df = pd.read_csv(csv_path)
    log.info("Loaded %d samples from %s", len(df), csv_path.name)
    texts = df["text"].tolist()
    categories = df["label_secondary"].tolist()
    return texts, categories


def plot_confusion_matrix(y_true, y_pred, label_names, save_path):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(label_names))))
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    # Make the figure larger for 149 niches
    fig, ax = plt.subplots(figsize=(40, 35))
    sns.heatmap(
        cm_norm, annot=False, cmap="Blues",
        xticklabels=label_names, yticklabels=label_names, ax=ax, vmin=0, vmax=1,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title("Confusion Matrix (Normalized)", fontsize=14)
    plt.xticks(rotation=90, ha="right", fontsize=6)
    plt.yticks(rotation=0, fontsize=6)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Confusion matrix saved → %s", save_path)


def plot_per_category_f1(report_df, save_path):
    cats = report_df.index.tolist()
    f1s = report_df["f1-score"].tolist()

    # Make the figure taller to fit 149 niches
    fig, ax = plt.subplots(figsize=(14, 24))
    colors = ["#2ecc71" if f >= 0.8 else "#f39c12" if f >= 0.6 else "#e74c3c" for f in f1s]
    bars = ax.barh(cats, f1s, color=colors)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("F1 Score")
    ax.set_title("Per-Category F1 Scores (Secondary)")
    ax.axvline(x=0.8, color="green", linestyle="--", alpha=0.5, label="Good (0.8)")
    ax.axvline(x=0.6, color="orange", linestyle="--", alpha=0.5, label="Fair (0.6)")
    ax.legend(loc="upper right")

    # Only show numbers on bars for visibility, maybe skip text if too tight
    for bar, f1 in zip(bars, f1s):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{f1:.2f}", va="center", fontsize=5)

    plt.yticks(fontsize=6)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("F1 bar chart saved → %s", save_path)


# ──────────────────────────────────────────────────────────────────────
# Main Pipeline
# ──────────────────────────────────────────────────────────────────────
def main():
    log.info("=" * 70)
    log.info("Frozen GTE-multilingual-base Secondary Category Classifier — Training Pipeline")
    log.info("=" * 70)

    # ── 1. Load taxonomy for ordered labels ─────────────────────────
    taxonomy_labels = load_taxonomy_labels(TAXONOMY_JSON)
    num_classes = len(taxonomy_labels)
    log.info("Taxonomy: %d secondary categories (niches)", num_classes)

    le = LabelEncoder()
    le.fit(taxonomy_labels)
    class_names = list(le.classes_)

    # ── 2. Load datasets ────────────────────────────────────────────
    train_texts, train_cats = load_data(TRAIN_CSV)
    test_texts, test_cats = load_data(TEST_CSV)
    
    y_train = le.transform(train_cats)
    y_test = le.transform(test_cats)

    # ── 3. Extract Embeddings ────────────────────────────────────────
    log.info("\nLoading sentence-transformer: %s", BASE_MODEL)
    model = SentenceTransformer(BASE_MODEL, trust_remote_code=True)
    model.max_seq_length = MAX_SEQ_LENGTH

    # Use GPU if available for faster embedding extraction
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    log.info("Using device: %s", device)

    log.info("Extracting %d train embeddings (batch_size=%d)...", len(train_texts), BATCH_SIZE)
    t0 = time.time()
    # normalize_embeddings=True matches the CLS + L2-norm applied at inference time
    X_train = model.encode(train_texts, batch_size=BATCH_SIZE, show_progress_bar=True, normalize_embeddings=True)
    log.info("Train extraction took %.1fs", time.time() - t0)

    log.info("Extracting %d test embeddings...", len(test_texts))
    t0 = time.time()
    X_test = model.encode(test_texts, batch_size=BATCH_SIZE, show_progress_bar=True, normalize_embeddings=True)
    log.info("Test extraction took %.1fs", time.time() - t0)

    # ── 4. Train Logistic Regression Head ───────────────────────────
    log.info("\nTraining Scikit-Learn Logistic Regression ...")
    log.info("Hyperparams: max_iter=%d, C=%.1f, class_weight='balanced'", MAX_ITER, C_REGULARIZATION)
    
    clf = LogisticRegression(
        max_iter=MAX_ITER,
        C=C_REGULARIZATION,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    
    t0 = time.time()
    clf.fit(X_train, y_train)
    train_time = time.time() - t0
    log.info("Training complete in %.2fs", train_time)

    # ── 5. Evaluate on test set ─────────────────────────────────────
    log.info("\nEvaluating on Test Set ...")
    t0 = time.time()
    y_pred = clf.predict(X_test)
    eval_elapsed = time.time() - t0

    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro")
    f1_weighted = f1_score(y_test, y_pred, average="weighted")

    log.info("┌─────────────────────────────────────────┐")
    log.info("│  OVERALL RESULTS                        │")
    log.info("├─────────────────────────────────────────┤")
    log.info("│  Accuracy:        %.4f                │", acc)
    log.info("│  F1 (macro):      %.4f                │", f1_macro)
    log.info("│  F1 (weighted):   %.4f                │", f1_weighted)
    log.info("│  Eval time:       %.3fs               │", eval_elapsed)
    log.info("└─────────────────────────────────────────┘")

    target_names = le.inverse_transform(sorted(set(y_test) | set(y_pred)))
    report_str = classification_report(y_test, y_pred, target_names=target_names, digits=4)
    log.info("\nDetailed Classification Report:\n%s", report_str)

    # Extract valid classes that are present in the taxonomy
    # We evaluate on all possible classes from the taxonomy (so zero support ones show up if any)
    precision, recall, f1_per, support = precision_recall_fscore_support(
        y_test, y_pred, labels=list(range(num_classes)), zero_division=0
    )
    report_df = pd.DataFrame({
        "precision": precision, "recall": recall, "f1-score": f1_per, "support": support.astype(int),
    }, index=class_names)

    weak = report_df[report_df["f1-score"] < 0.7]
    if len(weak) > 0:
        log.warning("\n⚠ Categories with F1 < 0.7 (%d categories):", len(weak))
        # Don't print them all if there are too many, print worst
        weak_sorted = weak.sort_values(by="f1-score")
        for name, row in weak_sorted.head(20).iterrows():
            log.warning("  %-25s F1=%.3f  P=%.3f  R=%.3f  support=%d",
                        name[:25], row["f1-score"], row["precision"], row["recall"], row["support"])
        if len(weak) > 20:
             log.warning("  ... and %d more.", len(weak) - 20)

    # ── 6. Save Artifacts ───────────────────────────────────────────
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    plot_confusion_matrix(y_test, y_pred, label_names=class_names, save_path=OUTPUT_DIR / "confusion_matrix.png")
    plot_per_category_f1(report_df, save_path=OUTPUT_DIR / "f1_per_category.png")

    # Metrics
    metrics = {
        "accuracy": float(acc),
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted),
        "training_time_seconds": float(train_time),
        "eval_time_seconds": float(eval_elapsed),
        "num_train_samples": len(train_texts),
        "num_test_samples": len(test_texts),
        "base_model": BASE_MODEL,
        "hyperparameters": {
            "max_seq_length": MAX_SEQ_LENGTH,
            "c_reg": C_REGULARIZATION,
            "max_iter": MAX_ITER,
            "class_weight": "balanced"
        },
        "per_category": {
            name: {
                "f1": float(report_df.loc[name, "f1-score"]),
                "support": int(report_df.loc[name, "support"]),
            }
            for name in class_names
        },
    }
    with open(OUTPUT_DIR / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    
    report_df.to_csv(OUTPUT_DIR / "classification_report.csv")

    # Save models
    joblib_path = OUTPUT_DIR / "head_secondary.joblib"
    joblib.dump(clf, str(joblib_path))
    log.info("Logistic head saved → %s (%.2f MB)", joblib_path, joblib_path.stat().st_size / (1024*1024))

    label_map = {int(i): name for i, name in enumerate(le.classes_)}
    with open(OUTPUT_DIR / "label_map.json", "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2, ensure_ascii=False)

    log.info("\n═══ PIPELINE COMPLETE ═══")


if __name__ == "__main__":
    main()
