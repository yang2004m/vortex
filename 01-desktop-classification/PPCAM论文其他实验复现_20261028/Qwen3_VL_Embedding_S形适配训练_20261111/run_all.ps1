param(
  [string]$Python = 'D:/CodexEnvs/classification/python.exe',
  [string]$Resume = ''
)
$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
if (-not (Test-Path -LiteralPath $Python)) { throw "Python not found: $Python" }
$entry = Join-Path $PSScriptRoot 'app.py'
& $Python -B -u $entry prepare
if ($LASTEXITCODE -ne 0) { throw 'Preparation failed. Training not started.' }
if ($Resume) {
  & $Python -B -u $entry train --resume $Resume
} else {
  & $Python -B -u $entry train
}
if ($LASTEXITCODE -ne 0) { throw 'Run failed. Evidence preserved; no automatic retry.' }
Write-Host 'Command returned. Check COMPLETE or PAUSED in terminal and live.json.'
