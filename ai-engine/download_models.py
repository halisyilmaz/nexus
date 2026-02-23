"""
Idempotent model exporter for Nexus AI Engine.

Exports three specialized ONNX INT8 models for ARM64 (Raspberry Pi 5):
  - gte_embeddings  : Alibaba-NLP/gte-multilingual-base
  - en_sentiment    : cardiffnlp/twitter-roberta-base-sentiment-latest (3-class)
  - tr_sentiment    : savasy/bert-base-turkish-sentiment-cased (2-class)

GTE EXPORT — torch.onnx.export (native trace, no optimum / no Teradata repo)
  GTE uses trust_remote_code=True and a custom modeling class incompatible
  with optimum.  We trace the graph directly:
    1. Load AutoModel (eval, CPU, trust_remote_code=True)
    2. Wrap in GTEEmbeddingWrapper: calls model → slices last_hidden_state[:,0,:]
       (CLS token, per official model card) → L2-normalises in-graph
    3. torch.onnx.export with opset_version=17, dynamic batch + seq axes
    4. onnx.checker.check_model() verification
  ONNX output: session.run(None, inputs)[0] = sentence_embedding (batch × 768)
  ONNX inputs: input_ids, attention_mask  (no token_type_ids — GTE omits them)

SENTIMENT EXPORT — optimum ORTModelForSequenceClassification
  cardiffnlp and savasy are standard BERT/RoBERTa with no custom code.

QUANTIZATION — official ORT 3-step pipeline (both model families)
  Step 1: quant_pre_process() — symbolic shape inference + op fusion
          ORT docs: "best suited for transformer models"
  Step 2: quantize_dynamic()  — weights INT8 offline, activations on-the-fly
          ORT docs: "recommended for RNN and transformer-based models"
  Step 3: weight_type=QuantType.QInt8 (U8S8)
          ORT ARM64 docs: "U8S8 can be faster than U8U8 for low-end ARM64"
          Pi 5 = Cortex-A76 (low-end ARM64); no reduce_range needed.

Idempotency: skips a model if all required output files already exist.
Delete the model directory to force a re-export.

Environment variables:
  MODELS_DIR : output directory (default: ./models)
  QUANTIZE   : "true" (INT8, default) or "false" (FP32)

Run on a PC with sufficient RAM (≥ 8 GB).  Do NOT run on the Pi.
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
QUANTIZE = os.environ.get("QUANTIZE", "true").lower() in ("true", "1", "yes")

MODELS = {
    "gte_embeddings": {
        "type": "gte_torch_export",
        "hf_id": "Alibaba-NLP/gte-multilingual-base",
    },
    "en_sentiment": {
        "type": "sequence_classification",
        "hf_id": "cardiffnlp/twitter-roberta-base-sentiment-latest",
    },
    "tr_sentiment": {
        "type": "sequence_classification",
        "hf_id": "savasy/bert-base-turkish-sentiment-cased",
    },
}

if QUANTIZE:
    _REQUIRED_BASE = ["model_quantized.onnx", "tokenizer_config.json"]
else:
    _REQUIRED_BASE = ["model.onnx", "tokenizer_config.json"]

_REQUIRED_SENTIMENT = _REQUIRED_BASE + ["config.json"]


def _required_files(model_type: str) -> list[str]:
    return _REQUIRED_BASE if model_type == "gte_torch_export" else _REQUIRED_SENTIMENT


def model_exists(model_dir: Path, model_type: str) -> bool:
    """Return True only when ALL required output files are present."""
    return all((model_dir / f).exists() for f in _required_files(model_type))


def _quantize_onnx(model_dir: Path, source_file: str = "model.onnx") -> None:
    """Official ORT 3-step quantization pipeline for transformer models.

    Step 1 — quant_pre_process(): symbolic shape inference + op fusion.
             ORT docs: "best suited for transformer models".
    Step 2 — quantize_dynamic(): weights quantised to INT8 offline;
             activations quantised on-the-fly per batch.
             ORT docs: "recommended for RNN and transformer-based models".
    Step 3 — weight_type=QInt8 (U8S8 format).
             ORT ARM64 docs: "U8S8 can be faster than U8U8 for low-end ARM64".
             Pi 5 = Cortex-A76; no reduce_range needed (no VPMADDUBSW on ARM).

    Source: https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html
    """
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization import quant_pre_process

    src = model_dir / source_file
    preprocessed = model_dir / "model_infer.onnx"
    dst = model_dir / "model_quantized.onnx"

    # Step 1: symbolic shape inference + model optimisation (op fusion).
    print(f"  [quant 1/2] Pre-processing (shape inference + op fusion) ...")
    quant_pre_process(
        input_model_path=str(src),
        output_model_path=str(preprocessed),
        skip_optimization=False,
        skip_onnx_shape=False,
        skip_symbolic_shape=False,
        verbose=0,
    )

    # Step 2: dynamic INT8 quantization — U8S8, ARM64-optimal.
    print(f"  [quant 2/2] Dynamic INT8 (U8S8, ARM64): {preprocessed.name} → {dst.name} ...")
    quantize_dynamic(
        model_input=str(preprocessed),
        model_output=str(dst),
        weight_type=QuantType.QInt8,
        optimize_model=False,  # already done in step 1
    )

    for tmp in (preprocessed, src):
        if tmp.exists() and tmp != dst:
            tmp.unlink()

    size_mb = dst.stat().st_size / (1024 * 1024)
    print(f"  Quantized: {dst.name}  ({size_mb:.1f} MB INT8)")


_VERIFY_TEXTS = [
    "what is the capital of China?",
    "how to implement quick sort in python?",
    "Türkiye'nin başkenti neresidir?",
]
_MIN_COSINE_FP32 = 0.999
_MIN_COSINE_INT8 = 0.990


def _cosine_similarity(a, b):
    """Row-wise cosine similarity between two (N, D) arrays."""
    import numpy as np
    dot = np.sum(a * b, axis=-1)
    norm_a = np.linalg.norm(a, axis=-1)
    norm_b = np.linalg.norm(b, axis=-1)
    return dot / np.maximum(norm_a * norm_b, 1e-12)


def _verify_onnx_vs_pytorch(wrapper, onnx_path: Path, hf_id: str) -> None:
    """Compare PyTorch wrapper output vs FP32 ONNX output on sample texts.

    Asserts cosine similarity ≥ 0.999 per official ORT validation best practice.
    """
    import torch
    import numpy as np
    import onnxruntime as ort
    from transformers import AutoTokenizer

    print("  Verifying numerical accuracy: PyTorch vs ONNX FP32 ...")
    tokenizer = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
    inputs = tokenizer(
        _VERIFY_TEXTS, return_tensors="pt", truncation=True,
        max_length=512, padding=True,
    )

    with torch.no_grad():
        pt_out = wrapper(inputs["input_ids"], inputs["attention_mask"]).numpy()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_inputs = {
        "input_ids": inputs["input_ids"].numpy(),
        "attention_mask": inputs["attention_mask"].numpy(),
    }
    onnx_out = sess.run(None, ort_inputs)[0]
    del sess

    sims = _cosine_similarity(pt_out, onnx_out)
    min_sim = float(sims.min())
    print(f"  FP32 cosine similarities: {[round(float(s), 6) for s in sims]}")
    print(f"  FP32 min cosine sim: {min_sim:.6f}  (threshold: {_MIN_COSINE_FP32})")
    if min_sim < _MIN_COSINE_FP32:
        raise RuntimeError(
            f"ONNX FP32 verification FAILED: min cosine sim {min_sim:.6f} < {_MIN_COSINE_FP32}. "
            "The traced ONNX graph does not match PyTorch output."
        )
    print("  ✓ FP32 verification passed")


def _verify_onnx_numerical(onnx_path: Path, hf_id: str, tag: str = "INT8") -> None:
    """Smoke-test a quantized (or any) ONNX model on sample texts.

    Compares against a fresh FP32 PyTorch forward pass.  Cosine sim ≥ 0.990
    is expected for INT8 dynamic quantization (slight drift is normal).
    """
    import torch
    import torch.nn.functional as F
    import numpy as np
    import onnxruntime as ort
    from transformers import AutoModel, AutoTokenizer

    print(f"  Verifying numerical accuracy: PyTorch vs ONNX {tag} ...")
    tokenizer = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
    backbone = AutoModel.from_pretrained(hf_id, trust_remote_code=True).eval().cpu()

    inputs = tokenizer(
        _VERIFY_TEXTS, return_tensors="pt", truncation=True,
        max_length=512, padding=True,
    )
    with torch.no_grad():
        out = backbone(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
        pt_out = F.normalize(out.last_hidden_state[:, 0, :], p=2, dim=1).numpy()
    del backbone
    gc.collect()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_inputs = {
        "input_ids": inputs["input_ids"].numpy(),
        "attention_mask": inputs["attention_mask"].numpy(),
    }
    onnx_out = sess.run(None, ort_inputs)[0]
    del sess

    sims = _cosine_similarity(pt_out, onnx_out)
    min_sim = float(sims.min())
    threshold = _MIN_COSINE_INT8 if tag == "INT8" else _MIN_COSINE_FP32
    print(f"  {tag} cosine similarities: {[round(float(s), 6) for s in sims]}")
    print(f"  {tag} min cosine sim: {min_sim:.6f}  (threshold: {threshold})")
    if min_sim < threshold:
        raise RuntimeError(
            f"ONNX {tag} verification FAILED: min cosine sim {min_sim:.6f} < {threshold}. "
            f"The {tag} model has unacceptable numerical drift."
        )
    print(f"  ✓ {tag} verification passed")


def export_gte(cfg: dict, output_dir: Path, quantize: bool = True) -> None:
    """Export Alibaba-NLP/gte-multilingual-base via torch.onnx.export.

    GTE uses trust_remote_code=True and a custom modeling class that is
    incompatible with optimum's export path.  We trace the graph natively.

    GTEEmbeddingWrapper bakes CLS pooling + L2-normalisation into the ONNX
    graph so the runtime receives a ready-to-use (batch, 768) embedding
    without any post-processing.

    Export spec (per official GTE model card + ORT best practices):
      opset_version = 17
      dynamic_axes  : batch_size and sequence_length are symbolic
      inputs        : input_ids (int64), attention_mask (int64)
      output        : sentence_embedding (float32, batch × 768)
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import onnx
    from transformers import AutoModel, AutoTokenizer

    hf_id = cfg["hf_id"]
    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = output_dir / "model.onnx"

    # ── 1. Load backbone ─────────────────────────────────────────────
    print(f"  Loading {hf_id} (trust_remote_code=True) ...")
    backbone = AutoModel.from_pretrained(hf_id, trust_remote_code=True)
    backbone.eval()
    backbone.cpu()

    # ── 2. Wrapper: CLS slice + L2-norm inside the traced graph ──────
    class GTEEmbeddingWrapper(nn.Module):
        def __init__(self, model: nn.Module) -> None:
            super().__init__()
            self.model = model

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
        ) -> torch.Tensor:
            # Official GTE model card: last_hidden_state[:, 0, :] = CLS token
            out = self.model(input_ids=input_ids, attention_mask=attention_mask)
            cls_emb = out.last_hidden_state[:, 0, :]
            return F.normalize(cls_emb, p=2, dim=1)

    wrapper = GTEEmbeddingWrapper(backbone)
    wrapper.eval()

    # ── 3. Dummy inputs for tracing (batch=2, seq=16) ─────────────────
    dummy_ids  = torch.ones(2, 16, dtype=torch.long)
    dummy_mask = torch.ones(2, 16, dtype=torch.long)

    # ── 4. Export ─────────────────────────────────────────────────────
    print(f"  Tracing and exporting to ONNX (opset 17) → {onnx_path.name} ...")
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_ids, dummy_mask),
            str(onnx_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["sentence_embedding"],
            dynamic_axes={
                "input_ids":          {0: "batch_size", 1: "sequence_length"},
                "attention_mask":     {0: "batch_size", 1: "sequence_length"},
                "sentence_embedding": {0: "batch_size"},
            },
            opset_version=17,
            do_constant_folding=True,
        )

    # ── 5. Verify graph integrity ─────────────────────────────────────
    print("  Verifying ONNX graph ...")
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    del onnx_model

    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"  Exported: {onnx_path.name}  ({size_mb:.1f} MB FP32)")

    # ── 6. Numerical verification: ONNX vs PyTorch (cosine sim ≥ 0.999) ──
    _verify_onnx_vs_pytorch(wrapper, output_dir / "model.onnx", hf_id)
    del wrapper, backbone
    gc.collect()

    # ── 7. Save tokenizer ─────────────────────────────────────────────
    print("  Saving tokenizer ...")
    tokenizer = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
    tokenizer.save_pretrained(output_dir)
    del tokenizer
    gc.collect()

    # ── 8. Quantize ───────────────────────────────────────────────────
    if quantize:
        _quantize_onnx(output_dir, source_file="model.onnx")
        _verify_onnx_numerical(output_dir / "model_quantized.onnx", hf_id, tag="INT8")
    else:
        print(f"  Done (FP32): {output_dir}")


def export_sentiment(hf_id: str, output_dir: Path, quantize: bool = True) -> None:
    """Export a sequence-classification model via optimum + ORT quantization.

    cardiffnlp and savasy are standard BERT/RoBERTa architectures with no
    custom modeling code — optimum handles them cleanly.  After export we
    apply the same official ORT 3-step quantization pipeline as GTE.
    """
    from optimum.onnxruntime import ORTModelForSequenceClassification
    from transformers import AutoTokenizer

    output_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Export to ONNX via optimum ────────────────────────────────
    print(f"  Exporting {hf_id} to ONNX via optimum ...")
    model = ORTModelForSequenceClassification.from_pretrained(hf_id, export=True)
    model.save_pretrained(output_dir)
    del model
    gc.collect()

    # ── 2. Save tokenizer ────────────────────────────────────────────
    print("  Saving tokenizer ...")
    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    tokenizer.save_pretrained(output_dir)
    del tokenizer
    gc.collect()

    # ── 3. Quantize via official ORT 3-step pipeline ─────────────────
    if quantize:
        _quantize_onnx(output_dir, source_file="model.onnx")
    else:
        model_file = output_dir / "model.onnx"
        size_mb = model_file.stat().st_size / (1024 * 1024)
        print(f"  Done (FP32): {output_dir}  ({size_mb:.1f} MB)")


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    total = len(MODELS)
    mode = "INT8 quantized (ARM64 U8S8)" if QUANTIZE else "FP32 full precision"
    print(f"\n{'='*60}")
    print(f"  Nexus Model Exporter — {mode}")
    print(f"  Output: {MODELS_DIR.resolve()}")
    print(f"{'='*60}\n")

    for idx, (name, cfg) in enumerate(MODELS.items(), 1):
        model_dir = MODELS_DIR / name
        model_type = cfg["type"]

        if model_exists(model_dir, model_type):
            print(f"[SKIP] ({idx}/{total}) {name} — already complete")
            continue

        print(f"\n[EXPORT] ({idx}/{total}) {name}  ({cfg['hf_id']})")
        print("-" * 60)
        try:
            if model_type == "gte_torch_export":
                export_gte(cfg, model_dir, quantize=QUANTIZE)
            elif model_type == "sequence_classification":
                export_sentiment(cfg["hf_id"], model_dir, quantize=QUANTIZE)
            else:
                print(f"[ERROR] Unknown model type '{model_type}' for {name}", file=sys.stderr)
                sys.exit(1)
            print(f"[OK] {name} complete")
        except Exception as e:
            print(f"\n[ERROR] Failed to export {name}: {e}", file=sys.stderr)
            traceback.print_exc()
            shutil.rmtree(model_dir, ignore_errors=True)
            sys.exit(1)

    print(f"\n{'='*60}")
    print(f"  All {total} models ready in {MODELS_DIR.resolve()}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
