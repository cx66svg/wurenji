# Start 启元 platform (web + exp17 worker) as detached processes.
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

# Start exp17 worker, not the legacy R10 worker.
$workerScript = Join-Path $PSScriptRoot 'start-worker.ps1'
& powershell -NoProfile -ExecutionPolicy Bypass -File $workerScript
if ($LASTEXITCODE -ne 0) {
    Write-Host "Web is up but exp17 worker failed to start. See worker-exp17.err.log"
    exit 1
}

Write-Host "Service healthy: $($health.status) version $($health.version), images $($health.images)"
Write-Host "Web PID: $webPid"
Write-Host "Local URL: http://127.0.0.1:8200"
Write-Host "Data root: $DataRoot"
