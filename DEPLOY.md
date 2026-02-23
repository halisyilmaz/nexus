# Nexus AI Engine — Deployment Guide

## Architecture

Single **jhu-clsp/mmBERT-base** ONNX backbone (INT8, ARM64) on Raspberry Pi 5
(`192.168.1.151`, `aurora-worker`). All tasks share one session:

| Task | Mechanism |
|---|---|
| Embeddings | Mean-pool + L2-norm over ONNX backbone output |
| Category classification | LogReg heads (`head_primary`, `head_secondary`) |
| Sentiment | LogReg head (`head_sentiment`) |
| Moods | Cosine similarity against pre-computed taxonomy embeddings |

API port: **8100**.

### Key properties
- **1 ONNX session** (was 3) — 307M params vs 744M, ~1.5GB peak RAM vs ~3GB
- **8192-token context** — full-length articles and transcripts supported
- **Padding="longest"** — pads only to the longest sequence in the batch, not to max_length
- **No prefix convention** — mmBERT needs no `passage:`/`query:` prefixes
- **Batch limits** — API max 10 items per request; OASIS worker sends 5 at a time
- **Lock scope** — `_inference_lock` wraps only the ONNX forward pass; LogReg/cosine run outside the lock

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

### Step 1 — Build models and ship to Pi (dev machine)

```powershell
.\scripts\build-and-ship.ps1
```

This script:
1. Creates `.venv-build` with all build deps from `build-requirements.txt` (torch CPU, optimum, sentence-transformers, datasets)
2. Exports `jhu-clsp/mmBERT-base` to INT8 ARM64 ONNX via `download_models.py`
3. SCPs `backbone/` and all `classifiers/` to `~/nexus/ai-engine/models/` on the Pi

### Step 2 — Train classifier heads (dev machine, first deploy only)

> **Only needed when: first deploy, model changes, or training data changes.**
> `build-and-ship.ps1` ships existing `.joblib` files automatically.

```powershell
& .\ai-engine\.venv-build\Scripts\Activate.ps1

# Train category classifiers (uses our labeled data)
python scripts/train_frozen_primary.py
python scripts/train_frozen_secondary.py

# Train sentiment classifier (SST-2 + IMDB for EN, Turkish public corpus for TR)
python scripts/train_frozen_sentiment.py

# Then re-run Step 1 to ship the new heads
.\scripts\build-and-ship.ps1
```

Output layout on Pi:

```
~/nexus/ai-engine/models/
├── backbone/
│   ├── model_quantized.onnx
│   ├── tokenizer_config.json
│   └── config.json
└── classifiers/
    ├── primary_category/
    │   ├── head_primary.joblib
    │   └── label_map.json
    ├── secondary_category/
    │   ├── head_secondary.joblib
    │   └── label_map.json
    └── sentiment/
        ├── head_sentiment.joblib
        └── label_map.json
```

> **Rule:** each classifier directory must contain exactly one `.joblib`.
> Remove stale files from previous training runs before re-deploying.

### Step 3 — Deploy code

```powershell
git push worker main
```

The post-receive hook rebuilds and restarts containers automatically.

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
  "models_loaded": ["backbone", "head_primary", "head_secondary", "head_sentiment"],
  "taxonomy_loaded": true,
  "memory_mb": 850.0
}
```

- `taxonomy_loaded: false` means taxonomy embeddings failed to compute at startup (check logs).
- `models_loaded` missing any head means the corresponding `.joblib` was not shipped.

### Verify models on Pi

```bash
ssh halis@192.168.1.151
ls -la ~/nexus/ai-engine/models/backbone/model_quantized.onnx
find ~/nexus/ai-engine/models/classifiers -name '*.joblib'
```

Expected: 1 backbone ONNX + 3 `.joblib` files.

### Smoke test

```bash
curl -s -X POST http://192.168.1.151:8100/ai/analyze/batch \
  -H 'Content-Type: application/json' \
  -d '{"items": [{"text": "Tech stocks rally as AI spending accelerates.", "language": "en"},
                  {"text": "Merkez Bankası faizi sabit tuttu.", "language": "tr"}]}' | python3 -m json.tool
```

---

## One-Time Migration: Reset OASIS Data

After the first deploy of the new backbone, stored E5 embeddings in OASIS are incompatible.
Reset SQLite + Meilisearch so the AI worker re-analyses from scratch:

```bash
ssh halis@192.168.1.150
cd ~/oasis
docker compose exec rss-api python /app/scripts/reset_ai_data.py
docker compose restart rss-api
```

The OASIS AI worker processes 5 articles every 30 seconds automatically.

---

## Troubleshooting

```bash
# Live logs
ssh halis@192.168.1.151 "cd ~/nexus && docker compose logs -f nexus-engine"

# RAM usage
ssh halis@192.168.1.151 "docker stats nexus-ai-engine --no-stream"

# Rebuild
ssh halis@192.168.1.151 "cd ~/nexus && docker compose up -d --build"

# Verify ONNX model loads correctly
ssh halis@192.168.1.151 "docker compose exec nexus-engine python -c \"
import onnxruntime as ort
s = ort.InferenceSession('/app/models/backbone/model_quantized.onnx')
print('Inputs:', [i.name for i in s.get_inputs()])
print('OK')
\""
```

### Timeouts

The ONNX inference timeout contract is 120 seconds, matching the `httpx.Timeout(120.0)` set in OASIS `ai_client.py` and `inference_timeout_seconds` in `config.py`. If inference consistently exceeds this for long transcripts, reduce `AI_WORKER_BATCH_SIZE` in OASIS or reduce the input length of transcripts before sending.
