# Start web + worker and the independent Cloudflare tunnel (qiyuan-uav).
$ErrorActionPreference = 'Stop'
$DeployDir = $PSScriptRoot
$PlatformDir = Split-Path -Parent $DeployDir
$DataRoot = if ($env:QIYUAN_DATA_ROOT) { $env:QIYUAN_DATA_ROOT } else { 'D:\AI_Management\data\qiyuan-uav' }
$RunDir = Join-Path $DataRoot 'run'
$LogDir = Join-Path $DataRoot 'logs'
$Cloudflared = Join-Path $DataRoot 'bin\cloudflared.exe'
New-Item -ItemType Directory -Force -Path $RunDir, $LogDir | Out-Null

$listening = @(Get-NetTCPConnection -LocalPort 8200 -State Listen -ErrorAction SilentlyContinue)
if ($listening.Count -eq 0) {
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $DeployDir 'start.ps1')
}

$tunnelPidFile = Join-Path $RunDir 'tunnel.pid'
$tunnelLog = Join-Path $LogDir 'tunnel.log'
$tunnelErr = Join-Path $LogDir 'tunnel.err.log'
$already = $false
if (Test-Path $tunnelPidFile) {
    $existing = [int](Get-Content $tunnelPidFile -Raw).Trim()
    if (Get-Process -Id $existing -ErrorAction SilentlyContinue) { $already = $true }
}
if (-not $already) {
    $line = 'cmd.exe /c ""' + $Cloudflared + '" --config "' + (Join-Path $DeployDir 'tunnel.yml') + '" tunnel run 1>>"' + $tunnelLog + '" 2>>"' + $tunnelErr + '""'
    $result = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
        CommandLine = $line
        CurrentDirectory = $DeployDir
    }
    if ($result.ReturnValue -ne 0) { throw "tunnel start failed: $($result.ReturnValue)" }
    ([int]$result.ProcessId) | Set-Content -Encoding ascii $tunnelPidFile
}

$connected = $false
for ($i = 0; $i -lt 40; $i++) {
    Start-Sleep -Milliseconds 500
    foreach ($file in @($tunnelErr, $tunnelLog)) {
        if (Test-Path $file) {
            $log = Get-Content $file -Raw -ErrorAction SilentlyContinue
            if ($log -match 'Registered tunnel connection') { $connected = $true; break }
        }
    }
    if ($connected) { break }
}
if (-not $connected) {
    Write-Host "Tunnel did not report a registered connection. Check $tunnelErr"
    exit 1
}
Write-Host "Public URL: https://uav.426tree.top"
Write-Host "Tunnel log: $tunnelLog"
