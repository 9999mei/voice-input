$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $Root

$Version = (& python -c "from _version import APP_VERSION; print(APP_VERSION)").Trim()
if (-not $Version) {
    throw "Failed to read APP_VERSION from _version.py"
}

Write-Host "Building Ollama Voice Input v$Version for Windows x64 (--onedir)..."
& python -m PyInstaller --clean --noconfirm "packaging\pyinstaller\ollama-voice-input.spec"
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller failed with exit code $LASTEXITCODE"
}

$BundleDir = Join-Path $Root "dist\ollama-voice-input"
$InternalDir = Join-Path $BundleDir "_internal"
$ExePath = Join-Path $BundleDir "ollama-voice-input.exe"
$AsrServer = Join-Path $InternalDir "_asr_runtime\runtimes\asr\server.py"
if (-not (Test-Path $ExePath -PathType Leaf)) {
    throw "Missing expected frozen executable: $ExePath"
}
if (-not (Test-Path $AsrServer -PathType Leaf)) {
    throw "Missing isolated ASR runtime closure: $AsrServer"
}

# ---- Verify bundled RapidOCR PP-OCRv6 models, config & notices in _internal/ ----
$BundledRapidDir = Join-Path $InternalDir "rapidocr"
$RequiredBundleFiles = @(
    (Join-Path $BundledRapidDir "models\PP-OCRv6_det_small.onnx"),
    (Join-Path $BundledRapidDir "models\PP-OCRv6_rec_small.onnx"),
    (Join-Path $BundledRapidDir "config.yaml"),
    (Join-Path $BundledRapidDir "default_models.yaml"),
    (Join-Path $InternalDir "THIRD-PARTY-NOTICES.md")
)
foreach ($ReqFile in $RequiredBundleFiles) {
    if (-not (Test-Path $ReqFile -PathType Leaf)) {
        throw "Missing expected bundled asset: $ReqFile"
    }
}

# ---- Spaced-path zero-network RapidOCR + CTranslate2/SentencePiece smoke test ----
$SmokeRoot = Join-Path $Root ".pp\tmp\Ollama Voice Input"
$SmokeInternal = Join-Path $SmokeRoot "_internal"
$SmokeRapidDir = Join-Path $SmokeInternal "rapidocr"
$SamplePng = Join-Path $Root "docs\site\assets\workbench-light.png"
if (-not (Test-Path $SamplePng -PathType Leaf)) {
    throw "Missing OCR smoke sample image: $SamplePng"
}
if (Test-Path $SmokeRoot) {
    Remove-Item -Recurse -Force $SmokeRoot
}
New-Item -ItemType Directory -Force -Path $SmokeInternal | Out-Null
Copy-Item -Recurse -Force -Path $BundledRapidDir -Destination $SmokeRapidDir

$OrigHttpProxy = $env:HTTP_PROXY
$OrigHttpsProxy = $env:HTTPS_PROXY
$OrigAllProxy = $env:ALL_PROXY
$OrigNoProxy = $env:NO_PROXY
try {
    # Force unroutable proxy to guarantee zero implicit network download during OCR/NMT smoke
    $env:HTTP_PROXY = "http://127.0.0.1:9"
    $env:HTTPS_PROXY = "http://127.0.0.1:9"
    $env:ALL_PROXY = "http://127.0.0.1:9"
    $env:NO_PROXY = ""

    Write-Host "Running spaced-path offline RapidOCR + CTranslate2 smoke test in $SmokeRapidDir..."
    $PySmoke = @'
import re, sys
from pathlib import Path
import ctranslate2
import sentencepiece
import _ocr
import _ocr_layout

smoke_rapid = Path(sys.argv[1]).resolve()
sample_png = Path(sys.argv[2]).resolve()
models_dir = smoke_rapid / "models"
det_model = models_dir / "PP-OCRv6_det_small.onnx"
rec_model = models_dir / "PP-OCRv6_rec_small.onnx"
assert det_model.is_file(), f"missing det model in spaced path: {det_model}"
assert rec_model.is_file(), f"missing rec model in spaced path: {rec_model}"
assert " " in str(models_dir), f"expected spaced smoke path: {models_dir}"

assert hasattr(ctranslate2, "Translator"), "ctranslate2.Translator unavailable"
assert hasattr(sentencepiece, "SentencePieceProcessor"), "sentencepiece.SentencePieceProcessor unavailable"

engine = _ocr.RapidOcrEngine(model_dir=models_dir)
png_bytes = sample_png.read_bytes()
_w, _h, layout_text, blocks = _ocr_layout.extract_ocr_layout(png_bytes, recognize_fn=engine.recognize_rgb)
assert len(blocks) > 0, "extract_ocr_layout returned empty blocks"
assert re.search(r"[\u4e00-\u9fff]", layout_text), f"missing CJK in layout output: {layout_text[:120]!r}"
assert re.search(r"[A-Za-z]{2,}", layout_text), f"missing English in layout output: {layout_text[:120]!r}"
print(f"Windows bundled offline RapidOCR+NMT smoke OK: blocks={len(blocks)}, ctranslate2={ctranslate2.__version__}")
'@
    & python -c $PySmoke $SmokeRapidDir $SamplePng
    if ($LASTEXITCODE -ne 0) {
        throw "Windows spaced-path offline RapidOCR+NMT smoke failed with exit code $LASTEXITCODE"
    }
} finally {
    if ($null -ne $OrigHttpProxy) { $env:HTTP_PROXY = $OrigHttpProxy } else { Remove-Item Env:HTTP_PROXY -ErrorAction SilentlyContinue }
    if ($null -ne $OrigHttpsProxy) { $env:HTTPS_PROXY = $OrigHttpsProxy } else { Remove-Item Env:HTTPS_PROXY -ErrorAction SilentlyContinue }
    if ($null -ne $OrigAllProxy) { $env:ALL_PROXY = $OrigAllProxy } else { Remove-Item Env:ALL_PROXY -ErrorAction SilentlyContinue }
    if ($null -ne $OrigNoProxy) { $env:NO_PROXY = $OrigNoProxy } else { Remove-Item Env:NO_PROXY -ErrorAction SilentlyContinue }
    if (Test-Path $SmokeRoot) {
        Remove-Item -Recurse -Force $SmokeRoot
    }
}

$Iscc = Get-Command iscc -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source
if (-not $Iscc) {
    foreach ($Candidate in @(
        "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
        "${env:ProgramFiles}\Inno Setup 6\ISCC.exe"
    )) {
        if (Test-Path $Candidate) {
            $Iscc = $Candidate
            break
        }
    }
}
if (-not $Iscc) {
    throw "Inno Setup compiler (ISCC.exe) not found in PATH or Program Files."
}

Write-Host "Compiling Inno Setup installer..."
& $Iscc "/DMyAppVersion=$Version" "packaging\windows\installer.iss"
if ($LASTEXITCODE -ne 0) {
    throw "ISCC failed with exit code $LASTEXITCODE"
}

$Installer = Join-Path $Root "dist\Ollama-Voice-Input-$Version-windows-x64-setup.exe"
if (-not (Test-Path $Installer -PathType Leaf)) {
    throw "Expected installer was not produced: $Installer"
}
Write-Host "Built installer: $Installer"
