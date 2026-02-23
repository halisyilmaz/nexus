<#
.SYNOPSIS
    Build three specialized ONNX models on Windows PC and ship them to the
    Raspberry Pi running Nexus, along with classifier heads.

.DESCRIPTION
    Three-model architecture replacing the unified mmBERT-base backbone:
      - gte_embeddings  : Alibaba-NLP/gte-multilingual-base (torch.onnx.export,
                          CLS pooling + L2-norm baked in graph, opset 17)
      - en_sentiment    : cardiffnlp/twitter-roberta-base-sentiment-latest
      - tr_sentiment    : savasy/bert-base-turkish-sentiment-cased

    Steps:
    1. Creates a Python venv with torch + optimum + onnx (CPU-only torch)
    2. Runs download_models.py to export all 3 models (INT8 or FP32)
    3. SCPs all 3 model directories + classifier heads to the Pi

    Run this script ONCE when models change. Code-only deploys (git push)
    do not need this — the models layer is cached on the Pi.

.EXAMPLE
    .\scripts\build-and-ship.ps1
    .\scripts\build-and-ship.ps1 -Quantize:$false  # Export FP32 instead of INT8
    .\scripts\build-and-ship.ps1 -PiHost 192.168.1.151 -PiUser halis
#>

param(
    [string]$PiUser = "halis",
    [string]$PiHost = "192.168.1.151",
    [string]$PiDest = "~/nexus/ai-engine/models/",
    [switch]$Quantize = $true  # Default to INT8 quantization
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$AiEngineDir = Join-Path $ProjectRoot "ai-engine"
$VenvDir     = Join-Path $AiEngineDir ".venv-build"
$ModelsDir   = Join-Path $AiEngineDir "models"
$VenvPython  = Join-Path $VenvDir "Scripts\python.exe"

$ModelNames = @("gte_embeddings", "en_sentiment", "tr_sentiment")

Write-Host "`n=== NEXUS Model Builder (3-Model Architecture) ===" -ForegroundColor Cyan
Write-Host "  gte_embeddings  : Alibaba-NLP/gte-multilingual-base (torch.onnx.export, opset 17)" -ForegroundColor Gray
Write-Host "  en_sentiment    : cardiffnlp/twitter-roberta-base-sentiment-latest" -ForegroundColor Gray
Write-Host "  tr_sentiment    : savasy/bert-base-turkish-sentiment-cased" -ForegroundColor Gray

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

Write-Host "  Installing build dependencies from build-requirements.txt..."
& $VenvPython -m pip install --upgrade pip
& $VenvPython -m pip install torch --index-url https://download.pytorch.org/whl/cpu
& $VenvPython -m pip install -r (Join-Path $AiEngineDir "build-requirements.txt")
if ($LASTEXITCODE -ne 0) {
    Write-Error "Failed to install build dependencies."
    exit 1
}
Write-Host "  Build environment ready."

# ── 3. Export / download all 3 models ────────────────────────────────────────
$modeDesc = if ($Quantize) { "INT8 quantized" } else { "FP32 full precision" }
Write-Host "`n[3/5] Exporting models ($modeDesc)..." -ForegroundColor Yellow
$env:MODELS_DIR = $ModelsDir
$env:QUANTIZE = if ($Quantize) { "true" } else { "false" }
& $VenvPython (Join-Path $AiEngineDir "download_models.py")
if ($LASTEXITCODE -ne 0) {
    Write-Error "Model export failed. Check the error above."
    exit 1
}

# Verify all 3 model directories
$modelFile = if ($Quantize) { "model_quantized.onnx" } else { "model.onnx" }
Write-Host "`n  Models ready to ship:"
foreach ($name in $ModelNames) {
    $modelPath = Join-Path $ModelsDir $name $modelFile
    if (-not (Test-Path $modelPath)) {
        Write-Error "Missing model after export: $modelPath"
        exit 1
    }
    $sizeMB = [math]::Round((Get-Item $modelPath).Length / 1MB, 1)
    Write-Host "    ${name}/${modelFile}  ($sizeMB MB)"
}

# Show classifiers if they exist
$classifiersDir = Join-Path $ModelsDir "classifiers"
if (Test-Path $classifiersDir) {
    Get-ChildItem -Path $classifiersDir -Recurse -Filter "*.joblib" | ForEach-Object {
        $sizeMB = [math]::Round($_.Length / 1MB, 2)
        $relPath = $_.FullName.Replace($ModelsDir + "\", "")
        Write-Host "    $relPath  ($sizeMB MB)"
    }
}

# ── 4. SCP all 3 models to Pi ────────────────────────────────────────────────
Write-Host "`n[4/5] Shipping models to ${PiUser}@${PiHost}:${PiDest} ..." -ForegroundColor Yellow

# Ensure target directories exist on Pi
$remoteDirs = ($ModelNames | ForEach-Object { "${PiDest}$_" }) -join " "
& ssh "${PiUser}@${PiHost}" "mkdir -p $remoteDirs ${PiDest}classifiers"
if ($LASTEXITCODE -ne 0) {
    Write-Error @"
Remote model directory is not writable (or SSH command failed).

One-time fix on Pi:
    ssh ${PiUser}@${PiHost}
    sudo mkdir -p ~/nexus/ai-engine/models
    sudo chown -R ${PiUser}:${PiUser} ~/nexus/ai-engine/models

Then re-run:
    .\scripts\build-and-ship.ps1
"@
    exit 1
}

foreach ($name in $ModelNames) {
    Write-Host "  Shipping $name ..."
    & scp -r "${ModelsDir}\${name}\*" "${PiUser}@${PiHost}:${PiDest}${name}/"
    if ($LASTEXITCODE -ne 0) {
        Write-Error "SCP failed for ${name}. Check SSH connectivity and disk space on Pi."
        exit 1
    }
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
}

# Verify on Pi
Write-Host "`n  Verifying models on Pi..."
foreach ($name in $ModelNames) {
    $remoteCheck = & ssh "${PiUser}@${PiHost}" "ls -la ${PiDest}${name}/${modelFile} 2>/dev/null | wc -l"
    if ([int]$remoteCheck -lt 1) {
        Write-Warning "${name} model not found on Pi at ${PiDest}${name}/${modelFile}"
    } else {
        Write-Host "  ${name} verified on Pi." -ForegroundColor Green
    }
}

$clfCheck = & ssh "${PiUser}@${PiHost}" "find ${PiDest}classifiers -name '*.joblib' 2>/dev/null | wc -l"
Write-Host "  Found $clfCheck classifier head(s) on Pi." -ForegroundColor Green

Write-Host "`n=== Done! ===" -ForegroundColor Cyan
Write-Host "Models are on the Pi. Next: git push worker main" -ForegroundColor Green
Write-Host ""
