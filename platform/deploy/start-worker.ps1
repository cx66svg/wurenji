# Start the exp17 worker only. Web must already be running.
# No system service, no watchdog: this is a deliberate process-level start.
$ErrorActionPreference = 'Stop'
$DeployDir = $PSScriptRoot
$PlatformDir = Split-Path -Parent $DeployDir
$RepoRoot = Split-Path -Parent $PlatformDir
$DataRoot = if ($env:QIYUAN_DATA_ROOT) { $env:QIYUAN_DATA_ROOT } else { 'D:\AI_Management\data\qiyuan-uav' }
$Exp17Home = if ($env:QIYUAN_EXP17_HOME) { $env:QIYUAN_EXP17_HOME } else { 'D:\AI_Management\work\qiyuan-uav-exp17' }
$ModelDir = if ($env:QIYUAN_MODEL_DIR) { $env:QIYUAN_MODEL_DIR } else { Join-Path $DataRoot 'models\r10' }
$Python = Join-Path $Exp17Home '.venv-r10\Scripts\python.exe'
if (-not (Test-Path $Python)) { $Python = 'D:\AI_Management\work\qiyuan-uav-r10\.venv-r10\Scripts\python.exe' }
$RunPy = Join-Path $Exp17Home 'run.py'
$RunDir = Join-Path $DataRoot 'run'
$LogDir = Join-Path $DataRoot 'logs'
$PidFile = Join-Path $RunDir 'worker.pid'
$StatusFile = Join-Path $LogDir 'worker_status.json'
$OutLog = Join-Path $LogDir 'worker-exp17.out.log'
$ErrLog = Join-Path $LogDir 'worker-exp17.err.log'

foreach ($path in @($Python, $RunPy)) {
    if (-not (Test-Path $path)) { throw "Missing exp17 component: $path" }
}
New-Item -ItemType Directory -Force -Path $RunDir, $LogDir | Out-Null

# start-worker replaces any existing public worker (including a default engine worker).
& (Join-Path $DeployDir 'stop-worker.ps1')

$env:QIYUAN_DATA_ROOT = $DataRoot
$env:QIYUAN_ENGINE_RUN_PY = $RunPy
$env:QIYUAN_ENGINE_TIMEOUT = '3600'
$env:QIYUAN_MODEL_PROFILE = 'r10-base'
$env:QIYUAN_MODEL_DIR = $ModelDir
$env:QIYUAN_MODEL_DEVICE = 'cuda'
$env:QIYUAN_SPARSE_RETRIEVAL = '3'
$env:QIYUAN_SPARSE_AFFINE_REFINE = '1'
$env:QIYUAN_SPARSE_RESCUE_SCALE = '0.8'
$env:QIYUAN_SPARSE_WORKERS = '4'
$env:QIYUAN_SPARSE_DEVICE = 'cuda'
$env:QIYUAN_TILE_FEATURES = '900'
$env:QIYUAN_FIRST_CHOICE_MIN_INLIERS = '5'
$env:TRANSFORMERS_OFFLINE = '1'
$env:HF_HUB_OFFLINE = '1'
$env:PYTHONIOENCODING = 'utf-8'

$process = Start-Process -FilePath $Python `
    -ArgumentList 'platform\worker.py' `
    -WorkingDirectory $RepoRoot `
    -RedirectStandardOutput $OutLog `
    -RedirectStandardError $ErrLog `
    -PassThru -WindowStyle Hidden
$process.Id | Set-Content -Encoding ascii $PidFile

$deadline = (Get-Date).AddSeconds(25)
$ready = $false
while ((Get-Date) -lt $deadline) {
    Start-Sleep -Milliseconds 500
    if (Test-Path $StatusFile) {
        try {
            $status = Get-Content $StatusFile -Raw | ConvertFrom-Json
            if ($status.pid -and (Get-Process -Id ([int]$status.pid) -ErrorAction SilentlyContinue)) {
                ([int]$status.pid) | Set-Content -Encoding ascii $PidFile
                $ready = $true
                break
            }
        } catch { }
    }
}
if (-not $ready) {
    Write-Host "Worker did not report ready. Check $ErrLog"
    exit 1
}
$status = Get-Content $StatusFile -Raw | ConvertFrom-Json
Write-Host "Worker started: pid=$($status.pid), state=$($status.state), model=exp17-tf900-sparse/cuda"
Write-Host "Logs: $OutLog | $ErrLog"
