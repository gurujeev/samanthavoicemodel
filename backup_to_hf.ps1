param(
    [Parameter(Mandatory = $true)]
    [string]$RepoId
)

$ErrorActionPreference = "Stop"

$RootDir = "D:\SamanthaVoice"
$CacheDir = Join-Path $RootDir ".cache"
foreach ($sub in @("pip", "huggingface", "torch", "tmp")) {
    New-Item -ItemType Directory -Force -Path (Join-Path $CacheDir $sub) | Out-Null
}

$env:PIP_CACHE_DIR = Join-Path $CacheDir "pip"
$env:HF_HOME = Join-Path $CacheDir "huggingface"
$env:TORCH_HOME = Join-Path $CacheDir "torch"
$env:TEMP = Join-Path $CacheDir "tmp"
$env:TMP = Join-Path $CacheDir "tmp"
$env:HF_HUB_DISABLE_XET = "1"

$ActivateScript = Join-Path $RootDir "venv\Scripts\Activate.ps1"
if (-not (Test-Path $ActivateScript)) {
    Write-Error "Virtual environment activation script not found: $ActivateScript"
    exit 1
}

. $ActivateScript

$CheckpointsDir = Join-Path $RootDir "OpenVoice\checkpoints_v2"
$InputDir = Join-Path $RootDir "input"

if (-not (Test-Path $CheckpointsDir)) {
    Write-Error "Checkpoints directory not found: $CheckpointsDir"
    exit 1
}
if (-not (Test-Path $InputDir)) {
    Write-Error "Input directory not found: $InputDir"
    exit 1
}

Write-Host "Checking Hugging Face authentication..."
& hf auth whoami *> $null
if ($LASTEXITCODE -ne 0 -and [string]::IsNullOrWhiteSpace($env:HF_TOKEN)) {
    Write-Error "Not authenticated with Hugging Face. Run 'D:\SamanthaVoice\venv\Scripts\hf.exe auth login' or set `$env:HF_TOKEN before running backup_to_hf.ps1."
    exit 1
}

Write-Host "Uploading checkpoints_v2 to private model repo '$RepoId'..."
& hf upload $RepoId $CheckpointsDir "checkpoints_v2" --repo-type model --private --commit-message "Backup OpenVoice v2 checkpoints"
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host "Uploading input reference folder to private model repo '$RepoId'..."
& hf upload $RepoId $InputDir "input" --repo-type model --private --commit-message "Backup input reference audio"
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host "Backup complete: https://huggingface.co/$RepoId"
