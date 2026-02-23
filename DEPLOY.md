# Nexus AI Microservice — Deployment Guide

## Architecture Overview

Nexus runs standalone on Raspberry Pi 5 (`192.168.1.151`, `aurora-worker`). It provides an ONNX/FastAPI AI engine for embeddings (e5-base), zero-shot classification, and sentiment inference.

On `192.168.1.151`, port `8100` is open and will be the host binding. Other services (OASIS, Aurora X) should call `http://192.168.1.151:8100`.

## Prerequisites

### On the Pi (one-time)
```bash
ssh halis@192.168.1.151
```

**Create directories:**
```bash
mkdir -p ~/nexus ~/nexus.git
```

### Git Bare Repo + Auto-Deploy Hook

**Create the bare repo:**
```bash
git init --bare ~/nexus.git
```

**Create the post-receive hook:**
```bash
cat > ~/nexus.git/hooks/post-receive << 'EOF'
#!/usr/bin/env bash
set -euo pipefail

DEPLOY_DIR="/home/halis/nexus"
GIT_REPO="/home/halis/nexus.git"

echo "==> [NEXUS] Deploying..."
git --work-tree="$DEPLOY_DIR" --git-dir="$GIT_REPO" checkout -f main

cd "$DEPLOY_DIR"

if [ ! -f .env ]; then
  cp .env.example .env
  echo "==> [NEXUS] .env created from .env.example"
fi

docker compose pull --ignore-pull-failures 2>/dev/null || true
docker compose build --pull
docker compose up -d --remove-orphans

echo "==> [NEXUS] Deploy complete."
EOF

chmod +x ~/nexus.git/hooks/post-receive
```

## Models Deployment
Models MUST be downloaded and quantized on your development machine because the Pi lacks the RAM/compute to efficiently do it.

**On Dev Machine:**
```powershell
.\scripts\build-and-ship.ps1
```
This script will:
1. Setup a CPU-only Python venv.
2. Run `download_models.py` (quantizing them for ONNX).
3. SCP the files to the Pi (`~/nexus/ai-engine/models/`).

## Initializing Git Remotes
```bash
# Push to GitHub (source of truth)
git remote add origin https://github.com/halisyilmaz/nexus.git

# Push to Pi (triggers deployment)
git remote add worker ssh://halis@192.168.1.151:/home/halis/nexus.git
```

Push your code:
```powershell
git push origin main
git push worker main
```

## Troubleshooting
Check logs: `docker compose logs -f nexus-engine`
Verify Models exist on Pi: `ssh halis@192.168.1.151 "ls -la ~/nexus/ai-engine/models/*/model_quantized.onnx"`
