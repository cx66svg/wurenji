# Show 启元 platform status.
$PlatformDir = Split-Path -Parent $PSScriptRoot
$DataRoot = if ($env:QIYUAN_DATA_ROOT) { $env:QIYUAN_DATA_ROOT } else { 'D:\AI_Management\data\qiyuan-uav' }
$RunDir = Join-Path $DataRoot 'run'
$LogDir = Join-Path $DataRoot 'logs'

Write-Host '=== Port ==='
netstat -ano | Select-String 'LISTENING' | Select-String ':8200\s'
Write-Host '=== PIDs ==='
foreach ($name in @('web', 'worker')) {
    $file = Join-Path $RunDir "$name.pid"
    if (Test-Path $file) {
        $processId = (Get-Content $file -Raw).Trim()
        $alive = Get-Process -Id ([int]$processId) -ErrorAction SilentlyContinue
        Write-Host "$name PID $processId : $(if ($alive) { 'running' } else { 'not running' })"
    } else {
        Write-Host "$name : no pid file"
    }
}
Write-Host '=== Health ==='
try {
    $health = Invoke-RestMethod -Uri 'http://127.0.0.1:8200/api/health' -TimeoutSec 5
    $health | ConvertTo-Json -Compress
} catch {
    Write-Host "health check failed: $($_.Exception.Message)"
}
Write-Host '=== Worker ==='
$statusFile = Join-Path $LogDir 'worker_status.json'
if (Test-Path $statusFile) {
    Get-Content $statusFile -Raw
} else {
    Write-Host 'no worker_status.json'
}
