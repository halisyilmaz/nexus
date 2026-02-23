"""
ONNX model loader — loads the unified mmBERT-base backbone session
and all LogReg classifier heads at startup.
"""

import json
import logging
from pathlib import Path

import onnxruntime as ort
from transformers import AutoTokenizer
import joblib

logger = logging.getLogger(__name__)

_sessions: dict[str, ort.InferenceSession] = {}
_session_input_names: dict[str, set[str]] = {}  # cached at load time; avoids per-call get_inputs()
_tokenizers: dict[str, AutoTokenizer] = {}
_classifiers: dict[str, object] = {}
_label_maps: dict[str, dict[int, str]] = {}

MODEL_NAMES = ["backbone"]

# Tokenizer files that must exist alongside model_quantized.onnx.
# These are created by download_models.py / optimum export on the PC
# and shipped to the Pi via build-and-ship.ps1 before docker build.
REQUIRED_TOKENIZER_FILES = ["tokenizer_config.json"]

SESSION_OPTIONS = ort.SessionOptions()
SESSION_OPTIONS.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
SESSION_OPTIONS.intra_op_num_threads = 2
SESSION_OPTIONS.inter_op_num_threads = 2


def load_all(models_dir: Path) -> None:
    """Load the backbone ONNX session, tokenizer, and all classifier heads."""
    for name in MODEL_NAMES:
        model_path = models_dir / name / "model_quantized.onnx"
        if not model_path.exists():
            logger.warning("Quantized model not found: %s", model_path)
            continue

        # Validate tokenizer files exist before attempting to load.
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
        sess = ort.InferenceSession(
            str(model_path),
            sess_options=SESSION_OPTIONS,
            providers=["CPUExecutionProvider"],
        )
        _sessions[name] = sess
        # Cache allowed input names once at load time — avoids repeated
        # get_inputs() calls on every inference invocation.
        _session_input_names[name] = {i.name for i in sess.get_inputs()}

        logger.info("Loading tokenizer from: %s", models_dir / name)
        _tokenizers[name] = AutoTokenizer.from_pretrained(str(models_dir / name))

    logger.info("Loaded %d/%d ONNX models", len(_sessions), len(MODEL_NAMES))

    # Load Scikit-Learn Classifiers (.joblib files)
    # Expected: head_primary, head_secondary, head_sentiment
    classifiers_dir = models_dir / "classifiers"
    if classifiers_dir.exists():
        for category_dir in classifiers_dir.iterdir():
            if not category_dir.is_dir():
                continue
            joblib_files = list(category_dir.glob("*.joblib"))
            if len(joblib_files) > 1:
                logger.error(
                    "Multiple .joblib files found in '%s': %s — "
                    "each classifier directory must contain exactly one .joblib. "
                    "Remove stale files from previous training runs before deploying.",
                    category_dir, [f.name for f in joblib_files],
                )
                continue
            if not joblib_files:
                continue
            joblib_file = joblib_files[0]
            clf_name = joblib_file.stem
            logger.info("Loading classifier: %s", clf_name)
            try:
                _classifiers[clf_name] = joblib.load(str(joblib_file))
                # Load the co-located label_map.json (one per directory, stem-matched by convention)
                label_map_file = category_dir / "label_map.json"
                if label_map_file.exists():
                    with open(label_map_file, "r", encoding="utf-8") as f:
                        raw_map = json.load(f)
                        _label_maps[clf_name] = {int(k): v for k, v in raw_map.items()}
            except Exception as e:
                logger.error("Failed to load classifier %s: %s", joblib_file.name, e)

    logger.info("Loaded %d classifier heads", len(_classifiers))


def get_session(name: str) -> ort.InferenceSession:
    """Get an ONNX session by name."""
    if name not in _sessions:
        raise RuntimeError(f"Model '{name}' not loaded")
    return _sessions[name]


def get_session_input_names(name: str) -> set[str]:
    """Return the set of valid input tensor names for a session (cached at load time)."""
    return _session_input_names.get(name, set())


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
