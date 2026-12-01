param(
  [Parameter(Mandatory=$true)][string]$Run,
  [int]$Limit = 0,
  [string]$Python = 'D:/CodexEnvs/classification/python.exe'
)
$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'
& $Python -B -u (Join-Path $PSScriptRoot 'app.py') infer-real --run $Run --limit $Limit
if ($LASTEXITCODE -ne 0) { throw 'Search failed. Evidence preserved; no automatic retry.' }
