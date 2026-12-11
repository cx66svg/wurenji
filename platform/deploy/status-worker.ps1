# Show the public platform worker state. Does not start or stop anything.
$DataRoot = if ($env:QIYUAN_DATA_ROOT) { $env:QIYUAN_DATA_ROOT } else { 'D:\AI_Management\data\qiyuan-uav' }
$StatusFile = Join-Path $DataRoot 'logs\worker_status.json'
$PidFile = Join-Path $DataRoot 'run\worker.pid'
$Status = $null
if (Test-Path $StatusFile) {
    try { $Status = Get-Content $StatusFile -Raw | ConvertFrom-Json } catch { }
}
$pidValue = $null
if ($Status -and $Status.pid) { $pidValue = [int]$Status.pid }
elseif (Test-Path $PidFile) { try { $pidValue = [int](Get-Content $PidFile -Raw).Trim() } catch { } }
$alive = $false
if ($pidValue) { $alive = [bool](Get-Process -Id $pidValue -ErrorAction SilentlyContinue) }
$displayPid = if ($alive) { $pidValue } else { '-' }

Write-Host "Data root : $DataRoot"
Write-Host "Worker pid: $displayPid"
Write-Host "Alive     : $alive"
if ($Status) {
    Write-Host "State     : $($Status.state)"
    Write-Host "Detail    : $($Status.detail)"
    Write-Host "Updated   : $($Status.updated_at)"
}
Write-Host "Engine    : exp17-tf900-sparse / cuda (process environment; not a system service)"
Write-Host "Health    : http://127.0.0.1:8200/healthz"
if (-not $alive) { exit 1 }

