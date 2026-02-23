<#
.SYNOPSIS
    Build ONNX models on Windows PC and ship them to the Raspberry Pi running Nexus.

.DESCRIPTION
    1. Creates a Python venv with torch + optimum (CPU-only torch to save bandwidth)
    2. Runs download_models.py to export & quantize all models
    3. SCPs the output to the Pi at ~/nexus/ai-engine/models/
    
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

Write-Host "`n=== NEXUS Model Builder ===" -ForegroundColor Cyan

# ── 1. Check Python ──────────────────────────────────────────────────────────
Write-Host "`n[1/4] Checking Python..." -ForegroundColor Yellow
$py = Get-Command python -ErrorAction SilentlyContinue
if (-not $py) {
    Write-Error "Python not found. Install Python 3.10+ and ensure it is on PATH."
    exit 1
}
$pyVer = & python --version 2>&1
Write-Host "  Found: $pyVer"

# ── 2. Create / reuse venv and install build deps ────────────────────────────
Write-Host "`n[2/4] Setting up build environment..." -ForegroundColor Yellow

if (-not (Test-Path (Join-Path $VenvDir "Scripts\Activate.ps1"))) {
    Write-Host "  Creating venv at $VenvDir ..."
    & python -m venv $VenvDir
}

# Activate venv
& "$VenvDir\Scripts\Activate.ps1"

Write-Host "  Installing build dependencies (CPU-only torch)..."
& pip install --quiet --upgrade pip
& pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu
& pip install --quiet "optimum[onnxruntime]" transformers
if ($LASTEXITCODE -ne 0) {
    Write-Error "Failed to install build dependencies."
    exit 1
}
Write-Host "  Build environment ready."

# ── 3. Export & quantize models ──────────────────────────────────────────────
Write-Host "`n[3/4] Exporting models..." -ForegroundColor Yellow
$env:MODELS_DIR = $ModelsDir
& python (Join-Path $AiEngineDir "download_models.py")
if ($LASTEXITCODE -ne 0) {
    Write-Error "Model export failed. Check the error above."
    exit 1
}

# Verify output
$missing = @()
foreach ($name in @("sentiment_en", "sentiment_tr", "embedding")) {
    $qpath = Join-Path $ModelsDir $name "model_quantized.onnx"
    if (-not (Test-Path $qpath)) { $missing += $name }
}
if ($missing.Count -gt 0) {
    Write-Error "Missing models after export: $($missing -join ', ')"
    exit 1
}

# Show what we're shipping
Write-Host "`n  Models ready to ship:"
Get-ChildItem -Path $ModelsDir -Recurse -Filter "model_quantized.onnx" | ForEach-Object {
    $sizeMB = [math]::Round($_.Length / 1MB, 1)
    Write-Host "    $($_.Directory.Name)/model_quantized.onnx  ($sizeMB MB)"
}

# ── 4. SCP to Pi ────────────────────────────────────────────────────────────
Write-Host "`n[4/4] Shipping models to ${PiUser}@${PiHost}:${PiDest} ..." -ForegroundColor Yellow

# Ensure target directory exists
& ssh "${PiUser}@${PiHost}" "mkdir -p ${PiDest}"
if ($LASTEXITCODE -ne 0) {
    Write-Error "SSH failed. Ensure SSH key auth is set up for ${PiUser}@${PiHost}."
    exit 1
}

# SCP the models
& scp -r "${ModelsDir}\*" "${PiUser}@${PiHost}:${PiDest}"
if ($LASTEXITCODE -ne 0) {
    Write-Error "SCP failed. Check SSH connectivity and disk space on Pi."
    exit 1
}

# Verify on Pi
Write-Host "`n  Verifying models on Pi..."
$remoteCheck = & ssh "${PiUser}@${PiHost}" "ls -la ${PiDest}*/model_quantized.onnx 2>/dev/null | wc -l"
if ([int]$remoteCheck -lt 3) {
    Write-Warning "Expected 3 models on Pi, found ${remoteCheck}. Check ${PiDest} manually."
} else {
    Write-Host "  All 3 models verified on Pi." -ForegroundColor Green
}

Write-Host "`n=== Done! ===" -ForegroundColor Cyan
Write-Host "Models are on the Pi. Next: git push worker main" -ForegroundColor Green
Write-Host ""
