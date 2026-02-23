<#
.SYNOPSIS
    Build the unified mmBERT-base ONNX model on Windows PC and ship it to the
    Raspberry Pi running Nexus, along with classifier heads.

.DESCRIPTION
    1. Creates a Python venv with torch + optimum (CPU-only torch to save bandwidth)
    2. Runs download_models.py to export & quantize the backbone model
    3. SCPs the backbone model + classifier .joblib heads to the Pi

    Run this script ONCE when models change. Code-only deploys (git push)
    do not need this — the models layer is cached on the Pi.

.EXAMPLE
    .\scripts\build-and-ship.ps1
    .\scripts\build-and-ship.ps1 -PiHost 192.168.1.151 -PiUser halis
#>

param(
    [string]$PiUser = "halis",
    [string]$PiHost = "192.168.1.151",
    [string]$PiDest = "~/nexus/ai-engine/models/"
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$AiEngineDir = Join-Path $ProjectRoot "ai-engine"
$VenvDir     = Join-Path $AiEngineDir ".venv-build"
$ModelsDir   = Join-Path $AiEngineDir "models"

Write-Host "`n=== NEXUS Model Builder (Unified mmBERT-base) ===" -ForegroundColor Cyan

# ── 1. Check Python ──────────────────────────────────────────────────────────
Write-Host "`n[1/5] Checking Python..." -ForegroundColor Yellow
$py = Get-Command python -ErrorAction SilentlyContinue
if (-not $py) {
    Write-Error "Python not found. Install Python 3.10+ and ensure it is on PATH."
    exit 1
}
$pyVer = & python --version 2>&1
Write-Host "  Found: $pyVer"

# ── 2. Create / reuse venv and install build deps ────────────────────────────
Write-Host "`n[2/5] Setting up build environment..." -ForegroundColor Yellow

if (-not (Test-Path (Join-Path $VenvDir "Scripts\Activate.ps1"))) {
    Write-Host "  Creating venv at $VenvDir ..."
    & python -m venv $VenvDir
}

# Activate venv
& "$VenvDir\Scripts\Activate.ps1"

Write-Host "  Installing build dependencies from build-requirements.txt..."
& pip install --quiet --upgrade pip
& pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu
& pip install --quiet -r (Join-Path $AiEngineDir "build-requirements.txt")
if ($LASTEXITCODE -ne 0) {
    Write-Error "Failed to install build dependencies."
    exit 1
}
Write-Host "  Build environment ready."

# ── 3. Export & quantize backbone model ──────────────────────────────────────
Write-Host "`n[3/5] Exporting backbone model (jhu-clsp/mmBERT-base)..." -ForegroundColor Yellow
$env:MODELS_DIR = $ModelsDir
& python (Join-Path $AiEngineDir "download_models.py")
if ($LASTEXITCODE -ne 0) {
    Write-Error "Model export failed. Check the error above."
    exit 1
}

# Verify backbone output
$backbonePath = Join-Path $ModelsDir "backbone" "model_quantized.onnx"
if (-not (Test-Path $backbonePath)) {
    Write-Error "Missing backbone model after export: $backbonePath"
    exit 1
}

# Show what we're shipping
Write-Host "`n  Models ready to ship:"
$sizeMB = [math]::Round((Get-Item $backbonePath).Length / 1MB, 1)
Write-Host "    backbone/model_quantized.onnx  ($sizeMB MB)"

# Show classifiers if they exist
$classifiersDir = Join-Path $ModelsDir "classifiers"
if (Test-Path $classifiersDir) {
    Get-ChildItem -Path $classifiersDir -Recurse -Filter "*.joblib" | ForEach-Object {
        $sizeMB = [math]::Round($_.Length / 1MB, 2)
        $relPath = $_.FullName.Replace($classifiersDir, "classifiers")
        Write-Host "    $relPath  ($sizeMB MB)"
    }
}

# ── 4. SCP backbone to Pi ───────────────────────────────────────────────────
Write-Host "`n[4/5] Shipping backbone model to ${PiUser}@${PiHost}:${PiDest} ..." -ForegroundColor Yellow

# Ensure target directory exists
& ssh "${PiUser}@${PiHost}" "mkdir -p ${PiDest}backbone ${PiDest}classifiers"
if ($LASTEXITCODE -ne 0) {
    Write-Error "SSH failed. Ensure SSH key auth is set up for ${PiUser}@${PiHost}."
    exit 1
}

# SCP the backbone model
& scp -r "${ModelsDir}\backbone\*" "${PiUser}@${PiHost}:${PiDest}backbone/"
if ($LASTEXITCODE -ne 0) {
    Write-Error "SCP failed for backbone. Check SSH connectivity and disk space on Pi."
    exit 1
}

# ── 5. SCP classifiers to Pi ────────────────────────────────────────────────
Write-Host "`n[5/5] Shipping classifier heads to ${PiUser}@${PiHost}:${PiDest}classifiers/ ..." -ForegroundColor Yellow

if (Test-Path $classifiersDir) {
    & scp -r "${classifiersDir}\*" "${PiUser}@${PiHost}:${PiDest}classifiers/"
    if ($LASTEXITCODE -ne 0) {
        Write-Error "SCP failed for classifiers. Check SSH connectivity and disk space on Pi."
        exit 1
    }
} else {
    Write-Host "  No classifiers directory found — skipping. Train heads first with:"
    Write-Host "    python scripts/train_frozen_primary.py"
    Write-Host "    python scripts/train_frozen_secondary.py"
    Write-Host "    python scripts/train_frozen_sentiment.py"
}

# Verify on Pi
Write-Host "`n  Verifying models on Pi..."
$remoteCheck = & ssh "${PiUser}@${PiHost}" "ls -la ${PiDest}backbone/model_quantized.onnx 2>/dev/null | wc -l"
if ([int]$remoteCheck -lt 1) {
    Write-Warning "Backbone model not found on Pi. Check ${PiDest}backbone/ manually."
} else {
    Write-Host "  Backbone model verified on Pi." -ForegroundColor Green
}

$clfCheck = & ssh "${PiUser}@${PiHost}" "find ${PiDest}classifiers -name '*.joblib' 2>/dev/null | wc -l"
Write-Host "  Found $clfCheck classifier head(s) on Pi." -ForegroundColor Green

Write-Host "`n=== Done! ===" -ForegroundColor Cyan
Write-Host "Models are on the Pi. Next: git push worker main" -ForegroundColor Green
Write-Host ""
