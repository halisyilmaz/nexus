# Nexus AI Engine — Deployment Guide

## Architecture

Three specialized ONNX INT8 models on Raspberry Pi 5 (`192.168.1.151`, `aurora-worker`):

| Model | Task | Params | INT8 size | Max tokens |
|---|---|---|---|---|
| **Alibaba-NLP/gte-multilingual-base** | Embeddings, classification, moods | 305M | ~150 MB | 8192 |
| **cardiffnlp/twitter-roberta-base-sentiment-latest** | EN sentiment (3-class) | 125M | ~125 MB | 512 |
| **savasy/bert-base-turkish-sentiment-cased** | TR sentiment (2-class) | 110M | ~110 MB | 512 |

API port: **8100**.

| Task | Mechanism |
|---|---|
| Embeddings | GTE ONNX — CLS token + L2-norm baked into graph |
| Primary classification | LogReg head (`head_primary`) → cosine fallback |
| Secondary classification | LogReg head (`head_secondary`) → cosine fallback |
| Sentiment EN | cardiffnlp ONNX — 3-class native neutral |
| Sentiment TR | savasy ONNX — 2-class + confidence threshold (0.65) for neutral |
| Moods | Cosine similarity against GTE taxonomy embeddings |

### Key properties

- **3 ONNX sessions, 3 tokenizers** — ~700 MB baseline, ~1.1 GB peak (well within 4 GB)
- **8192-token context** — GTE supports full-length articles and transcripts
- **Dynamic token budget** — `effective_max_length = 8192 // batch_size` (16 items → 512 tok each)
- **Padding="longest"** — pads only to the longest sequence in the batch
- **No prefix convention** — GTE multilingual needs no `passage:`/`query:` prefixes
- **Batch limit** — API max **16 items** per request; token budget stays flat at any batch size
- **Lock scope** — `_inference_lock` wraps all three ONNX forward passes sequentially; LogReg/cosine run outside the lock
- **Timeout contract** — 120 s client-side (`client_timeout_seconds` in `config.py`, matching OASIS `httpx.Timeout(120.0)`); not enforced server-side

---

## Prerequisites (Pi — one-time)

```bash
ssh halis@192.168.1.151
mkdir -p ~/nexus ~/nexus.git
```

### Git bare repo + auto-deploy hook

```bash
git init --bare ~/nexus.git

cat > ~/nexus.git/hooks/post-receive << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
DEPLOY_DIR="/home/halis/nexus"
GIT_REPO="/home/halis/nexus.git"
echo "==> [NEXUS] Deploying..."
git --work-tree="$DEPLOY_DIR" --git-dir="$GIT_REPO" checkout -f main
cd "$DEPLOY_DIR"
if [ ! -f .env ]; then cp .env.example .env; fi
docker compose build --pull
docker compose up -d --remove-orphans
echo "==> [NEXUS] Done."
EOF

chmod +x ~/nexus.git/hooks/post-receive
```

### Git remotes (dev machine)

```bash
git remote add origin https://github.com/halisyilmaz/nexus.git
git remote add worker ssh://halis@192.168.1.151:/home/halis/nexus.git
```

---

## Deploy Sequence

### Step 1 — Train classifier heads (dev machine, first deploy or data change only)

> **Only needed when: first deploy, GTE model changes, or training data changes.**
> `build-and-ship.ps1` ships existing `.joblib` files automatically — skip this step on code-only deploys.

```powershell
& .\ai-engine\.venv-build\Scripts\Activate.ps1

# Train primary and secondary LogReg heads on GTE embeddings
python scripts/train_frozen_primary.py
python scripts/train_frozen_secondary.py

# Optional: compare cosine vs LogReg accuracy on test datasets (both levels)
python scripts/compare_classifiers.py
```

> `train_frozen_sentiment.py` is **deprecated** — sentiment is now direct ONNX inference, no LogReg head needed.

### Step 2 — Build models and ship to Pi (dev machine)

```powershell
.\scripts\build-and-ship.ps1
```

This script:
1. Creates `.venv-build` with build deps from `build-requirements.txt` (torch CPU, optimum, onnx, sentence-transformers)
2. Exports all 3 ONNX models via `download_models.py`:
   - **GTE**: `torch.onnx.export` → structural check → **FP32 numerical verification (cosine ≥ 0.999)** → INT8 quantize → **INT8 numerical verification (cosine ≥ 0.990)**
   - **EN/TR sentiment**: `optimum` export → INT8 quantize (ORT 3-step pipeline)
3. SCPs all 3 model directories + classifier heads to `~/nexus/ai-engine/models/` on the Pi
4. Verifies presence of all model files on the Pi

**FP32 export (optional, for debugging):**

```powershell
.\scripts\build-and-ship.ps1 -Quantize:$false
```

**Custom Pi target:**

```powershell
.\scripts\build-and-ship.ps1 -PiHost 192.168.1.151 -PiUser halis
```

**Model directory layout on Pi after Step 2:**

```
~/nexus/ai-engine/models/
├── gte_embeddings/
│   ├── model_quantized.onnx      # ~150 MB INT8 (CLS + L2-norm baked in)
│   ├── tokenizer_config.json
│   └── tokenizer.json
├── en_sentiment/
│   ├── model_quantized.onnx      # ~125 MB INT8
│   ├── tokenizer_config.json
│   └── config.json               # contains id2label: {0:negative, 1:neutral, 2:positive}
├── tr_sentiment/
│   ├── model_quantized.onnx      # ~110 MB INT8
│   ├── tokenizer_config.json
│   └── config.json               # contains id2label: {0:negative, 1:positive}
└── classifiers/
    ├── primary_category/
    │   ├── head_primary.joblib
    │   └── label_map.json
    └── secondary_category/
        ├── head_secondary.joblib
        └── label_map.json
```

> **Rule:** each classifier directory must contain exactly **one** `.joblib`.
> Remove stale files from previous training runs before re-deploying.

### Step 3 — Deploy code

```powershell
git push worker main
```

The post-receive hook rebuilds and restarts containers automatically.
Cold start time is **40–60 seconds** (3 models loading). The health check `start_period` is 300 s.

---

## Verify Deployment

### Health check

```bash
curl http://192.168.1.151:8100/ai/health
```

Expected response:

```json
{
  "status": "ok",
  "models_loaded": [
    "gte_embeddings", "en_sentiment", "tr_sentiment",
    "head_primary", "head_secondary"
  ],
  "taxonomy_loaded": true,
  "memory_mb": 720.0
}
```

- `taxonomy_loaded: false` — taxonomy embeddings failed at startup; check logs.
- `gte_embeddings` missing — model not shipped or path wrong; run Step 2.
- `en_sentiment` or `tr_sentiment` missing — sentiment ONNX not shipped.
- `head_primary` or `head_secondary` missing — `.joblib` not shipped; run Step 1 then Step 2.

### Verify models on Pi

```bash
ssh halis@192.168.1.151 "find ~/nexus/ai-engine/models -name '*.onnx' -o -name '*.joblib' | sort"
```

Expected: 3 ONNX files + 2 `.joblib` files.

```bash
# Check sizes
ssh halis@192.168.1.151 "du -sh ~/nexus/ai-engine/models/*/"
```

### Smoke test

```bash
curl -s -X POST http://192.168.1.151:8100/ai/analyze/batch \
  -H 'Content-Type: application/json' \
  -d '{
    "items": [
      {"text": "Tech stocks rally as AI spending accelerates.", "language": "en"},
      {"text": "Merkez Bankası faizi sabit tuttu.", "language": "tr"}
    ]
  }' | python3 -m json.tool
```

Expected: each item has `sentiment.label` (`negative`/`neutral`/`positive`), `classification.primary_category`, `classification.secondary_category`, and a 768-dim `embedding` array.

### Token budget verification

```bash
# 1 item → full 8192-token context
curl -s -X POST http://192.168.1.151:8100/ai/embed \
  -H 'Content-Type: application/json' \
  -d '{"text": "Hello world"}' | python3 -c "import sys,json; e=json.load(sys.stdin)['embedding']; print(f'dim={len(e)}')"
# Expected: dim=768
```

---

## One-Time Migration: Reset OASIS Data

After the first deploy of the new GTE backbone, stored mmBERT embeddings in OASIS are incompatible (different pooling, different model). Reset SQLite + Meilisearch so the AI worker re-analyses from scratch:

```bash
ssh halis@192.168.1.150
cd ~/oasis
docker compose exec rss-api python /app/scripts/reset_ai_data.py
docker compose restart rss-api
```

The OASIS AI worker re-processes articles automatically. No client code changes needed — embedding dimension remains 768.

---

## Troubleshooting

```bash
# Live logs
ssh halis@192.168.1.151 "cd ~/nexus && docker compose logs -f nexus-engine"

# RAM usage
ssh halis@192.168.1.151 "docker stats nexus-ai-engine --no-stream"

# Rebuild image without cache
ssh halis@192.168.1.151 "cd ~/nexus && docker compose build --no-cache && docker compose up -d"

# Verify GTE ONNX session loads and returns correct input names
ssh halis@192.168.1.151 "docker compose exec nexus-engine python -c \"
import onnxruntime as ort
s = ort.InferenceSession('/app/models/gte_embeddings/model_quantized.onnx')
print('GTE inputs:', [i.name for i in s.get_inputs()])
print('GTE outputs:', [o.name for o in s.get_outputs()])
# Expected inputs: input_ids, attention_mask  (no token_type_ids)
# Expected outputs: sentence_embedding
\""

# Verify sentiment sessions
ssh halis@192.168.1.151 "docker compose exec nexus-engine python -c \"
import onnxruntime as ort
for name in ['en_sentiment', 'tr_sentiment']:
    s = ort.InferenceSession(f'/app/models/{name}/model_quantized.onnx')
    print(f'{name} inputs:', [i.name for i in s.get_inputs()])
\""
```

### Timeouts

The timeout contract is **120 seconds client-side**, matching `httpx.Timeout(120.0)` in OASIS `ai_client.py` and `client_timeout_seconds` in `config.py`. The server does **not** enforce a server-side timeout — the caller is responsible for aborting. If inference consistently exceeds this for long transcripts, reduce `AI_WORKER_BATCH_SIZE` in OASIS or pre-truncate transcript input before sending.

### Cold start is slow (> 5 minutes)

Three models load at startup. Expected cold start: **40–60 seconds**. If the health check fails within `start_period: 300s`, check logs for OOM or missing model files.

```bash
ssh halis@192.168.1.151 "docker compose logs nexus-engine | grep -E 'Loading|Loaded|ERROR|error'"
```

### Permission denied while shipping models

If Step 2 fails at `[4/5] Shipping models...` with `Permission denied`, fix ownership on the Pi once:

```bash
ssh halis@192.168.1.151 \
  "sudo mkdir -p ~/nexus/ai-engine/models && sudo chown -R halis:halis ~/nexus/ai-engine/models"
```

Then rerun on dev machine:

```powershell
.\scripts\build-and-ship.ps1
```

### Sentiment always returns neutral (TR)

The Turkish model uses a confidence threshold (`NEUTRAL_CONFIDENCE_THRESHOLD=0.65` in `.env`). If too many articles are classified as neutral, lower this value:

```bash
# On Pi
echo "NEUTRAL_CONFIDENCE_THRESHOLD=0.55" >> ~/nexus/.env
docker compose restart nexus-engine
```

### Model export fails (numerical verification)

If `download_models.py` raises `ONNX FP32 verification FAILED` or `ONNX INT8 verification FAILED`:

- **FP32 failure** — tracing error in `torch.onnx.export`. Check `transformers` version compatibility with GTE's custom architecture. Try pinning `transformers==4.48.*`.
- **INT8 failure** — quantization introduced excessive drift. Try `QUANTIZE=false` to ship FP32 and diagnose.

```powershell
$env:QUANTIZE = "false"
& .\ai-engine\.venv-build\Scripts\python.exe .\ai-engine\download_models.py
```
