"""
ONNX model loader — loads 3 ONNX sessions at startup into a module-level dict.
"""

import json
import logging
from pathlib import Path

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer
import joblib

logger = logging.getLogger(__name__)

_sessions: dict[str, ort.InferenceSession] = {}
_tokenizers: dict[str, AutoTokenizer] = {}
_classifiers: dict[str, object] = {}
_label_maps: dict[str, dict[int, str]] = {}

MODEL_NAMES = ["sentiment_en", "sentiment_tr", "embedding"]

HF_IDS = {
    "sentiment_en": "siebert/sentiment-roberta-large-english",
    "sentiment_tr": "savasy/bert-base-turkish-sentiment-cased",
    "embedding": "intfloat/multilingual-e5-base",
}

# Tokenizer files that must exist alongside model_quantized.onnx.
# These are created by download_models.py / optimum export on the PC
# and shipped to the Pi via build-and-ship.ps1 before docker build.
REQUIRED_TOKENIZER_FILES = ["tokenizer_config.json"]

SESSION_OPTIONS = ort.SessionOptions()
SESSION_OPTIONS.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
SESSION_OPTIONS.intra_op_num_threads = 2
SESSION_OPTIONS.inter_op_num_threads = 2


def load_all(models_dir: Path) -> None:
    """Load all ONNX sessions and tokenizers from disk."""
    for name in MODEL_NAMES:
        model_path = models_dir / name / "model_quantized.onnx"
        if not model_path.exists():
            logger.warning("Quantized model not found: %s", model_path)
            continue

        # Validate tokenizer files exist before attempting to load.
        # If missing, the user must run build-and-ship.ps1 on the PC first.
        missing = [
            f for f in REQUIRED_TOKENIZER_FILES
            if not (models_dir / name / f).exists()
        ]
        if missing:
            logger.error(
                "Tokenizer files missing for '%s': %s. "
                "Run scripts/build-and-ship.ps1 on your PC to export and ship "
                "all model files, then redeploy.",
                name, missing,
            )
            continue

        logger.info("Loading ONNX session: %s", name)
        _sessions[name] = ort.InferenceSession(
            str(model_path),
            sess_options=SESSION_OPTIONS,
            providers=["CPUExecutionProvider"],
        )

        logger.info("Loading tokenizer: %s", HF_IDS[name])
        _tokenizers[name] = AutoTokenizer.from_pretrained(str(models_dir / name))

    logger.info("Loaded %d/%d models", len(_sessions), len(MODEL_NAMES))

    # Load Scikit-Learn Classifiers (.joblib files)
    classifiers_dir = models_dir / "classifiers"
    if classifiers_dir.exists():
        for category_dir in classifiers_dir.iterdir():
            if category_dir.is_dir():
                for joblib_file in category_dir.glob("*.joblib"):
                    clf_name = joblib_file.stem  # e.g., 'head_primary'
                    logger.info("Loading Scikit-Learn classifier: %s", clf_name)
                    try:
                        _classifiers[clf_name] = joblib.load(str(joblib_file))
                        # Attempt to load corresponding label_map.json
                        label_map_file = category_dir / "label_map.json"
                        if label_map_file.exists():
                            with open(label_map_file, "r", encoding="utf-8") as f:
                                # Convert keys to int
                                raw_map = json.load(f)
                                _label_maps[clf_name] = {int(k): v for k, v in raw_map.items()}
                    except Exception as e:
                        logger.error("Failed to load classifier %s: %s", joblib_file.name, e)
    
    logger.info("Loaded %d logistic regression classifiers", len(_classifiers))


def get_session(name: str) -> ort.InferenceSession:
    """Get an ONNX session by name."""
    if name not in _sessions:
        raise RuntimeError(f"Model '{name}' not loaded")
    return _sessions[name]


def get_tokenizer(name: str) -> AutoTokenizer:
    """Get a tokenizer by name."""
    if name not in _tokenizers:
        raise RuntimeError(f"Tokenizer '{name}' not loaded")
    return _tokenizers[name]


def get_classifier(name: str) -> object:
    """Get a Scikit-Learn classifier by name (e.g. 'head_primary')."""
    if name not in _classifiers:
        raise RuntimeError(f"Classifier '{name}' not loaded")
    return _classifiers[name]


def get_label_map(name: str) -> dict[int, str]:
    """Get the label mapping for a classifier."""
    if name not in _label_maps:
        raise RuntimeError(f"Label map for '{name}' not loaded")
    return _label_maps[name]


def is_loaded(name: str) -> bool:
    return name in _sessions or name in _classifiers


def loaded_models() -> list[str]:
    return list(_sessions.keys()) + list(_classifiers.keys())
