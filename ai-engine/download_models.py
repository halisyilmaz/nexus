"""
Idempotent model exporter for OASIS AI Engine.

Downloads HuggingFace models, exports to ONNX format, and applies INT8
dynamic quantization targeting ARM64 (Raspberry Pi 5).

Idempotency: skips a model if all required output files already exist.
No checksum validation is performed — delete the model directory to
force a re-export.

Run on a PC with sufficient RAM (not on the Pi).
See scripts/build-and-ship.ps1 for the full workflow.
"""

import gc
import os
import shutil
import sys
import traceback
from pathlib import Path

# Suppress noisy ONNX Runtime GPU discovery warnings
os.environ.setdefault("ORT_LOGGING_LEVEL", "3")

MODELS_DIR = Path(os.environ.get("MODELS_DIR", "./models"))

MODELS = {
    "sentiment_en": {
        "hf_id": "siebert/sentiment-roberta-large-english",
        "task": "text-classification",
    },
    "sentiment_tr": {
        "hf_id": "savasy/bert-base-turkish-sentiment-cased",
        "task": "text-classification",
    },
    "embedding": {
        "hf_id": "intfloat/multilingual-e5-base",
        "task": "feature-extraction",
    },
}

REQUIRED_FILES = ["model_quantized.onnx", "tokenizer_config.json", "config.json"]


def model_exists(model_dir: Path) -> bool:
    """Check if ALL required output files exist in the directory."""
    return all((model_dir / f).exists() for f in REQUIRED_FILES)


def export_and_quantize(hf_id: str, task: str, output_dir: Path) -> None:
    """Export a HuggingFace model to ONNX and quantize to INT8 (arm64).

    Always targets ARM64 quantization — the quantization config determines
    which ONNX graph operators are emitted, not the build platform. An x86
    machine can produce arm64-optimized quantized models without issue.
    """
    from optimum.onnxruntime import (
        ORTModelForFeatureExtraction,
        ORTModelForSequenceClassification,
        ORTQuantizer,
    )
    from optimum.onnxruntime.configuration import AutoQuantizationConfig
    from transformers import AutoTokenizer

    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Export to ONNX ---
    print(f"  Exporting {hf_id} to ONNX...")
    if task == "feature-extraction":
        model = ORTModelForFeatureExtraction.from_pretrained(hf_id, export=True)
    else:
        model = ORTModelForSequenceClassification.from_pretrained(hf_id, export=True)

    model.save_pretrained(output_dir)
    del model
    gc.collect()

    # --- Save tokenizer alongside model ---
    print(f"  Saving tokenizer for {hf_id}...")
    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    tokenizer.save_pretrained(output_dir)
    del tokenizer
    gc.collect()

    # --- Quantize to INT8 (arm64 target) ---
    print(f"  Quantizing {hf_id} to INT8 (arm64 target)...")
    quantizer = ORTQuantizer.from_pretrained(output_dir, file_name="model.onnx")
    qconfig = AutoQuantizationConfig.arm64(is_static=False)
    quantizer.quantize(save_dir=output_dir, quantization_config=qconfig)
    del quantizer
    gc.collect()

    # --- Remove unquantized ONNX to save disk / transfer size ---
    unquantized = output_dir / "model.onnx"
    if unquantized.exists():
        unquantized.unlink()
        print(f"  Removed unquantized model.onnx ({hf_id})")

    size_mb = (output_dir / "model_quantized.onnx").stat().st_size / (1024 * 1024)
    print(f"  Done: {output_dir}  ({size_mb:.1f} MB quantized)")


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    total = len(MODELS)

    for idx, (name, cfg) in enumerate(MODELS.items(), 1):
        model_dir = MODELS_DIR / name

        if model_exists(model_dir):
            print(f"[SKIP] ({idx}/{total}) {name} — already complete at {model_dir}")
            continue

        print(f"[EXPORT] ({idx}/{total}) {name} ({cfg['hf_id']})")
        try:
            export_and_quantize(cfg["hf_id"], cfg["task"], model_dir)
        except Exception as e:
            print(f"\n[ERROR] Failed to export {name}: {e}", file=sys.stderr)
            traceback.print_exc()
            # Clean up partial output so next run starts fresh
            shutil.rmtree(model_dir, ignore_errors=True)
            sys.exit(1)

    print(f"\nAll {total} models ready in {MODELS_DIR.resolve()}")


if __name__ == "__main__":
    main()
