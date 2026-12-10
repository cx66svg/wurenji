# Stop the public platform worker. Does not touch Web or the preview worker.
$ErrorActionPreference = 'Stop'
$DataRoot = if ($env:QIYUAN_DATA_ROOT) { $env:QIYUAN_DATA_ROOT } else { 'D:\AI_Management\data\qiyuan-uav' }
$RunDir = Join-Path $DataRoot 'run'
$StatusFile = Join-Path $DataRoot 'logs\worker_status.json'
$PidFile = Join-Path $RunDir 'worker.pid'

function Get-WorkerProcesses {
    Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {
        $line = [string]$_.CommandLine
        $line -match '(^|[\\/ ])worker\.py(\s|$)' -and $line -notmatch 'preview_worker'
    }
}

$targets = @{}
if (Test-Path $StatusFile) {
    try {
        $status = Get-Content $StatusFile -Raw | ConvertFrom-Json
        if ($status.pid) { $targets[[int]$status.pid] = $true }
    } catch { }
}
if (Test-Path $PidFile) {
    try {
        $saved = [int](Get-Content $PidFile -Raw).Trim()
        if ($saved) { $targets[$saved] = $true }
    } catch { }
}
foreach ($proc in Get-WorkerProcesses) { $targets[[int]$proc.ProcessId] = $true }

$stopped = 0
foreach ($targetPid in $targets.Keys) {
    $proc = Get-Process -Id $targetPid -ErrorAction SilentlyContinue
    if ($proc) {
        Stop-Process -Id $targetPid -Force -ErrorAction SilentlyContinue
        $stopped++
    }
}
# Stop the venv shim as well if it is still alive after its child exits.
foreach ($proc in Get-WorkerProcesses) {
    Stop-Process -Id $proc.ProcessId -Force -ErrorAction SilentlyContinue
    $stopped++
}
Start-Sleep -Milliseconds 800
Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
if ($stopped -eq 0) {
    Write-Host 'Worker already stopped.'
} else {
    Write-Host "Worker stopped ($stopped process(es))."
}
