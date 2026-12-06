# Stop 启元 platform. Only stops recorded processes and their descendants.
$ErrorActionPreference = 'Stop'
$PlatformDir = Split-Path -Parent $PSScriptRoot
$DataRoot = if ($env:QIYUAN_DATA_ROOT) { $env:QIYUAN_DATA_ROOT } else { 'D:\AI_Management\data\qiyuan-uav' }
$RunDir = Join-Path $DataRoot 'run'
$LogDir = Join-Path $DataRoot 'logs'

function Stop-Tree([int]$processId) {
    $children = @(Get-CimInstance Win32_Process -Filter "ParentProcessId=$processId" -ErrorAction SilentlyContinue)
    foreach ($child in $children) {
        Stop-Tree ([int]$child.ProcessId)
    }
    $process = Get-Process -Id $processId -ErrorAction SilentlyContinue
    if ($process) {
        if ($process.ProcessName -like 'python*' -or $process.ProcessName -eq 'cmd') {
            Stop-Process -Id $processId -Force
            Write-Host "stopped $($process.ProcessName) PID $processId"
        }
    }
}

$targets = @()
$webPidFile = Join-Path $RunDir 'web.pid'
$workerPidFile = Join-Path $RunDir 'worker.pid'
if (Test-Path $webPidFile) { $targets += [int](Get-Content $webPidFile -Raw).Trim() }
if (Test-Path $workerPidFile) { $targets += [int](Get-Content $workerPidFile -Raw).Trim() }
$listening = @(Get-NetTCPConnection -LocalPort 8200 -State Listen -ErrorAction SilentlyContinue)
if ($listening.Count -gt 0) { $targets += [int]$listening[0].OwningProcess }
$workerStatusFile = Join-Path $LogDir 'worker_status.json'
if (Test-Path $workerStatusFile) {
    try {
        $status = Get-Content $workerStatusFile -Raw | ConvertFrom-Json
        if ($status.pid) { $targets += [int]$status.pid }
    } catch { }
}

foreach ($target in ($targets | Select-Object -Unique)) {
    Stop-Tree $target
}

Remove-Item $webPidFile, $workerPidFile -Force -ErrorAction SilentlyContinue
Write-Host "stop complete"
