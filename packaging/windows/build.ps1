$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $Root

$RawVersion = (& python -c "from _version import APP_VERSION; print(APP_VERSION)")
$Version = if ($null -ne $RawVersion) { "$RawVersion".Trim() } else { "" }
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

# ---- Verify bundled RapidOCR PP-OCRv6 models, configs & license notices in _internal/ ----
$BundledRapidDir = Join-Path $InternalDir "rapidocr"
$RequiredBundleFiles = @(
    (Join-Path $BundledRapidDir "models\PP-OCRv6_det_small.onnx"),
    (Join-Path $BundledRapidDir "models\PP-OCRv6_rec_small.onnx"),
    (Join-Path $BundledRapidDir "config.yaml"),
    (Join-Path $BundledRapidDir "default_models.yaml"),
    (Join-Path $BundledRapidDir "LICENSE"),
    (Join-Path $BundledRapidDir "MODEL_LICENSES.md"),
    (Join-Path $InternalDir "THIRD-PARTY-NOTICES.md")
)
foreach ($ReqFile in $RequiredBundleFiles) {
    if (-not (Test-Path $ReqFile -PathType Leaf)) {
        throw "Missing expected bundled asset: $ReqFile"
    }
}

# ---- Spaced-path zero-network FROZEN executable smoke test (RapidOCR + ONNX + CTranslate2 + SentencePiece) ----
$SmokeRoot = Join-Path $Root ".pp\tmp\Ollama Voice Input"
$SmokeExe = Join-Path $SmokeRoot "ollama-voice-input.exe"
$SmokeOut = Join-Path $SmokeRoot "smoke-ocr.stdout.txt"
$SmokeErr = Join-Path $SmokeRoot "smoke-ocr.stderr.txt"
$SamplePng = Join-Path $Root "docs\site\assets\workbench-light.png"
if (-not (Test-Path $SamplePng -PathType Leaf)) {
    throw "Missing OCR smoke sample image: $SamplePng"
}
if (Test-Path $SmokeRoot) {
    Remove-Item -Recurse -Force $SmokeRoot
}
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $SmokeRoot) | Out-Null
Copy-Item -Recurse -Force -Path $BundleDir -Destination $SmokeRoot
if (-not (Test-Path $SmokeExe -PathType Leaf)) {
    throw "Missing staged frozen executable in spaced path: $SmokeExe"
}

$OrigHttpProxy = $env:HTTP_PROXY
$OrigHttpsProxy = $env:HTTPS_PROXY
$OrigAllProxy = $env:ALL_PROXY
$OrigNoProxy = $env:NO_PROXY
try {
    # Force unroutable proxy to guarantee zero implicit network download inside the frozen bundle
    $env:HTTP_PROXY = "http://127.0.0.1:9"
    $env:HTTPS_PROXY = "http://127.0.0.1:9"
    $env:ALL_PROXY = "http://127.0.0.1:9"
    $env:NO_PROXY = ""

    Write-Host "Running spaced-path offline frozen executable smoke test: $SmokeExe --internal-smoke-ocr $SamplePng"
    $Proc = Start-Process -FilePath $SmokeExe `
        -ArgumentList @("--internal-smoke-ocr", $SamplePng) `
        -WorkingDirectory $SmokeRoot `
        -Wait -PassThru -NoNewWindow `
        -RedirectStandardOutput $SmokeOut `
        -RedirectStandardError $SmokeErr
    $RawOut = if (Test-Path $SmokeOut -PathType Leaf) { Get-Content -Raw -Encoding utf8 $SmokeOut } else { $null }
    $RawErr = if (Test-Path $SmokeErr -PathType Leaf) { Get-Content -Raw -Encoding utf8 $SmokeErr } else { $null }
    $OutText = if ($null -ne $RawOut) { $RawOut.Trim() } else { "" }
    $ErrText = if ($null -ne $RawErr) { $RawErr.Trim() } else { "" }
    if ($Proc.ExitCode -ne 0) {
        throw "Frozen executable --internal-smoke-ocr failed (exit $($Proc.ExitCode)): stdout=$OutText stderr=$ErrText"
    }
    $Summary = $OutText | ConvertFrom-Json
    if (-not $Summary.ok -or [int]$Summary.blocks -lt 1 -or -not $Summary.sentencepiece_ready) {
        throw "Unexpected --internal-smoke-ocr summary: $OutText"
    }
    Write-Host "Windows frozen offline RapidOCR+NMT smoke OK: $OutText"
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
