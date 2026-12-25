$ErrorActionPreference = "Stop"

$RootDir = "D:\SamanthaVoice"
$CacheDir = Join-Path $RootDir ".cache"
foreach ($sub in @("pip", "huggingface", "torch", "tmp", "nltk_data", "source_se")) {
    New-Item -ItemType Directory -Force -Path (Join-Path $CacheDir $sub) | Out-Null
}

$env:PIP_CACHE_DIR = Join-Path $CacheDir "pip"
$env:HF_HOME = Join-Path $CacheDir "huggingface"
$env:TORCH_HOME = Join-Path $CacheDir "torch"
$env:TEMP = Join-Path $CacheDir "tmp"
$env:TMP = Join-Path $CacheDir "tmp"
$env:NLTK_DATA = Join-Path $CacheDir "nltk_data"
$env:NLTK_ALLOW_PROXIED_URLOPEN = "1"
$env:HF_HUB_DISABLE_XET = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:HF_HUB_DOWNLOAD_TIMEOUT = "120"

$ActivateScript = Join-Path $RootDir "venv\Scripts\Activate.ps1"
if (-not (Test-Path $ActivateScript)) {
    Write-Error "Virtual environment activation script not found: $ActivateScript"
    exit 1
}

. $ActivateScript

$ServerScript = Join-Path $RootDir "tts_server.py"
& python $ServerScript @args
exit $LASTEXITCODE
