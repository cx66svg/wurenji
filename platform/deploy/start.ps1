# Start 启元 platform (web + worker) as detached processes.
$ErrorActionPreference = 'Stop'
$PlatformDir = Split-Path -Parent $PSScriptRoot
$DataRoot = if ($env:QIYUAN_DATA_ROOT) { $env:QIYUAN_DATA_ROOT } else { 'D:\AI_Management\data\qiyuan-uav' }
$Python = if ($env:QIYUAN_PYTHON) { $env:QIYUAN_PYTHON } else { 'D:\qiyuan-uav-python\Scripts\python.exe' }
$RunDir = Join-Path $DataRoot 'run'
$LogDir = Join-Path $DataRoot 'logs'
New-Item -ItemType Directory -Force -Path $RunDir, $LogDir | Out-Null

$listening = @(Get-NetTCPConnection -LocalPort 8200 -State Listen -ErrorAction SilentlyContinue)
if ($listening.Count -gt 0) {
    Write-Host "Port 8200 is already listening (PID $($listening[0].OwningProcess)). Start aborted."
    exit 1
}

$env:QIYUAN_DATA_ROOT = $DataRoot
$env:QIYUAN_HOST = '127.0.0.1'
$env:QIYUAN_PORT = '8200'
$env:PYTHONIOENCODING = 'utf-8'

$webLog = Join-Path $LogDir 'web.log'
$webErr = Join-Path $LogDir 'web.err.log'
$workerLog = Join-Path $LogDir 'worker.log'
$workerErr = Join-Path $LogDir 'worker.err.log'

function Start-Detached([string]$Arguments, [string]$OutFile, [string]$ErrFile) {
    $line = 'cmd.exe /c ""' + $Python + '" ' + $Arguments + ' 1>>"' + $OutFile + '" 2>>"' + $ErrFile + '""'
    $result = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
        CommandLine = $line
        CurrentDirectory = $PlatformDir
    }
    if ($result.ReturnValue -ne 0) {
        throw "Win32_Process.Create failed: $($result.ReturnValue)"
    }
    return [int]$result.ProcessId
}

Start-Detached '-m uvicorn app.main:app --host 127.0.0.1 --port 8200' $webLog $webErr | Out-Null
Start-Detached 'worker.py' $workerLog $workerErr | Out-Null

$healthy = $false
for ($i = 0; $i -lt 30; $i++) {
    Start-Sleep -Milliseconds 500
    try {
        $health = Invoke-RestMethod -Uri 'http://127.0.0.1:8200/api/health' -TimeoutSec 2
        $healthy = $true
        break
    } catch { }
}
if (-not $healthy) {
    Write-Host "Service failed to become healthy. See $webErr"
    exit 1
}

$webPid = (Get-NetTCPConnection -LocalPort 8200 -State Listen).OwningProcess
$webPid | Set-Content -Encoding ascii (Join-Path $RunDir 'web.pid')
$workerStatusFile = Join-Path $LogDir 'worker_status.json'
for ($i = 0; $i -lt 20; $i++) {
    if (Test-Path $workerStatusFile) { break }
    Start-Sleep -Milliseconds 250
}
if (Test-Path $workerStatusFile) {
    try {
        $workerStatus = Get-Content $workerStatusFile -Raw | ConvertFrom-Json
        if ($workerStatus.pid) {
            ([int]$workerStatus.pid) | Set-Content -Encoding ascii (Join-Path $RunDir 'worker.pid')
        }
    } catch { }
}

Write-Host "Service healthy: $($health.status) version $($health.version), images $($health.images)"
Write-Host "Web PID: $webPid"
Write-Host "Local URL: http://127.0.0.1:8200"
Write-Host "Data root: $DataRoot"
