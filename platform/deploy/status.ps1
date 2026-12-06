# 查看启元平台运行状态
$PlatformDir = Split-Path -Parent $PSScriptRoot
$DataRoot = if ($env:QIYUAN_DATA_ROOT) { $env:QIYUAN_DATA_ROOT } else { 'D:\AI_Management\data\qiyuan-uav' }
$RunDir = Join-Path $DataRoot 'run'
$LogDir = Join-Path $DataRoot 'logs'

Write-Host '=== 端口 ==='
netstat -ano | Select-String ':8200\s'
Write-Host '=== PID ==='
foreach ($name in @('web', 'worker')) {
    $file = Join-Path $RunDir "$name.pid"
    if (Test-Path $file) {
        $processId = (Get-Content $file -Raw).Trim()
        $alive = Get-Process -Id ([int]$processId) -ErrorAction SilentlyContinue
        Write-Host "$name PID $processId : $(if ($alive) { 'running' } else { 'not running' })"
    } else {
        Write-Host "$name : 无 PID 文件"
    }
}
Write-Host '=== 健康检查 ==='
try {
    $health = Invoke-RestMethod -Uri 'http://127.0.0.1:8200/api/health' -TimeoutSec 5
    $health | ConvertTo-Json -Compress
} catch {
    Write-Host "健康检查失败: $($_.Exception.Message)"
}
Write-Host '=== Worker 状态 ==='
$statusFile = Join-Path $LogDir 'worker_status.json'
if (Test-Path $statusFile) {
    Get-Content $statusFile -Raw
} else {
    Write-Host '无 worker_status.json'
}
