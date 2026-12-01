param(
  [string]$Run = '',
  [int]$Limit = 0,
  [string]$Python = 'D:/CodexEnvs/classification/python.exe'
)
$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'
if (-not $Run) { $Run = Join-Path $PSScriptRoot 'runs/20261111_194139_445977' }
& $Python -B -u (Join-Path $PSScriptRoot 'real_text_comparison.py') --run $Run --limit $Limit
if ($LASTEXITCODE -ne 0) { throw 'Comparison interrupted or failed. Outputs and cache preserved; no automatic retry.' }
Write-Host 'Comparison complete. Open the gallery path printed above.'
