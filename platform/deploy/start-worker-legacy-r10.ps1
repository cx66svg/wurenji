# Start the R10 worker only. Web must already be running.
# No system service, no watchdog: this is a deliberate process-level start.
$ErrorActionPreference = 'Stop'
$DeployDir = $PSScriptRoot
$PlatformDir = Split-Path -Parent $DeployDir
$RepoRoot = Split-Path -Parent $PlatformDir
$DataRoot = if ($env:QIYUAN_DATA_ROOT) { $env:QIYUAN_DATA_ROOT } else { 'D:\AI_Management\data\qiyuan-uav' }
$R10Home = if ($env:QIYUAN_R10_HOME) { $env:QIYUAN_R10_HOME } else { 'D:\AI_Management\work\qiyuan-uav-r10' }
$ModelDir = if ($env:QIYUAN_MODEL_DIR) { $env:QIYUAN_MODEL_DIR } else { Join-Path $DataRoot 'models\r10' }
$Python = Join-Path $R10Home '.venv-r10\Scripts\python.exe'
$RunPy = Join-Path $R10Home 'run.py'
$RunDir = Join-Path $DataRoot 'run'
$LogDir = Join-Path $DataRoot 'logs'
$PidFile = Join-Path $RunDir 'worker.pid'
$StatusFile = Join-Path $LogDir 'worker_status.json'
$OutLog = Join-Path $LogDir 'worker-r10.out.log'
$ErrLog = Join-Path $LogDir 'worker-r10.err.log'

foreach ($path in @($Python, $RunPy, (Join-Path $ModelDir 'manifest.json'))) {
    if (-not (Test-Path $path)) { throw "Missing R10 component: $path" }
}
New-Item -ItemType Directory -Force -Path $RunDir, $LogDir | Out-Null

# start-worker replaces any existing public worker (including a default engine worker).
& (Join-Path $DeployDir 'stop-worker.ps1')

$env:QIYUAN_DATA_ROOT = $DataRoot
$env:QIYUAN_ENGINE_RUN_PY = $RunPy
$env:QIYUAN_ENGINE_TIMEOUT = '900'
$env:QIYUAN_MODEL_PROFILE = 'r10-both'
$env:QIYUAN_MODEL_DIR = $ModelDir
$env:QIYUAN_MODEL_DEVICE = 'cuda'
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
Write-Host "Worker started: pid=$($status.pid), state=$($status.state), model=r10-both/cuda"
Write-Host "Logs: $OutLog | $ErrLog"
