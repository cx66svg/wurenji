# Stop the Cloudflare tunnel and the local platform.
$ErrorActionPreference = 'Stop'
$DeployDir = $PSScriptRoot
$DataRoot = if ($env:QIYUAN_DATA_ROOT) { $env:QIYUAN_DATA_ROOT } else { 'D:\AI_Management\data\qiyuan-uav' }
$RunDir = Join-Path $DataRoot 'run'

$tunnelPidFile = Join-Path $RunDir 'tunnel.pid'
if (Test-Path $tunnelPidFile) {
    $tunnelPid = [int](Get-Content $tunnelPidFile -Raw).Trim()
    $children = @(Get-CimInstance Win32_Process -Filter "ParentProcessId=$tunnelPid" -ErrorAction SilentlyContinue)
    foreach ($child in $children) {
        if ($child.Name -like 'cloudflared*') {
            Stop-Process -Id ([int]$child.ProcessId) -Force -ErrorAction SilentlyContinue
        }
    }
    Stop-Process -Id $tunnelPid -Force -ErrorAction SilentlyContinue
    Remove-Item $tunnelPidFile -Force -ErrorAction SilentlyContinue
}
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $DeployDir 'stop.ps1')
