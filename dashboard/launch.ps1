param([switch]$NoBrowser)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
$url = 'http://127.0.0.1:8765'
$ready = $false
try { $ready = (Invoke-RestMethod "$url/api/status" -TimeoutSec 3).app -eq 'nids-progress' } catch {}
if (-not $ready) {
    $python = Join-Path $projectRoot '.venv\Scripts\python.exe'
    $serverPath = Join-Path $PSScriptRoot 'server.py'
    $process = Start-Process -FilePath $python -ArgumentList @('"' + $serverPath + '"') -WorkingDirectory $projectRoot `
        -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $PSScriptRoot 'server.log') `
        -RedirectStandardError (Join-Path $PSScriptRoot 'server.error.log')
    $process.Id | Set-Content -LiteralPath (Join-Path $PSScriptRoot 'server.pid')
    for ($i = 0; $i -lt 20; $i++) {
        Start-Sleep -Milliseconds 500
        try { $ready = (Invoke-RestMethod "$url/api/status" -TimeoutSec 3).app -eq 'nids-progress' } catch {}
        if ($ready) { break }
        if ($process.HasExited) { break }
    }
}
if (-not $ready) { throw 'Dashboard did not start. Check dashboard\server.error.log (port 8765 may already be in use).' }
Write-Output "Dashboard ready: $url"
& (Join-Path $PSScriptRoot 'start_sync.ps1')
if (-not $NoBrowser) { Start-Process $url }
