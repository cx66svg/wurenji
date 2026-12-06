# Consistent backup of SQLite + private gallery/query/result data.
$ErrorActionPreference = 'Stop'
$PlatformDir = Split-Path -Parent $PSScriptRoot
$DataRoot = if ($env:QIYUAN_DATA_ROOT) { $env:QIYUAN_DATA_ROOT } else { 'D:\AI_Management\data\qiyuan-uav' }
$Python = if ($env:QIYUAN_PYTHON) { $env:QIYUAN_PYTHON } else { 'D:\qiyuan-uav-python\Scripts\python.exe' }
& $Python (Join-Path $PlatformDir 'tools\backup_data.py') --data-root $DataRoot
