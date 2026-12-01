$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$env:PYTHONIOENCODING = 'utf-8'
$taskRoot = $PSScriptRoot
Set-Location -LiteralPath $taskRoot
$Host.UI.RawUI.WindowTitle = '105 models | Event + YellowRiver | Manual START'
& 'C:/Users/DeepLearningGroup/anaconda3/python.exe' -B -u (Join-Path $taskRoot 'manual_client.py')
if ($LASTEXITCODE -ne 0) { Write-Host 'Client stopped. The remote process is not killed.' -ForegroundColor Yellow }
