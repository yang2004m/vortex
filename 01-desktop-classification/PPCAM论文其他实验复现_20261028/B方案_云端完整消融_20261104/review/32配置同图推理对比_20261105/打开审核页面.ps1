$ErrorActionPreference = 'Stop'
& 'D:/CodexEnvs/classification/python.exe' -B (Join-Path $PSScriptRoot 'launch_review.py')
if ($LASTEXITCODE -ne 0) { throw '审核服务启动失败，请查看同目录logs。不会启动训练。' }
