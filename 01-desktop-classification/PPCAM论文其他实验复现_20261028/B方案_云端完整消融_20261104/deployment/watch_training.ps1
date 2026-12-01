$ErrorActionPreference = 'Stop'
$Host.UI.RawUI.WindowTitle = 'Aurora B - 96 Experiments Live Progress'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Write-Host 'Connecting to the training server...' -ForegroundColor Cyan
Write-Host 'Enter the SSH password when prompted. It is not saved.'
Write-Host 'Closing this viewer will NOT stop training.' -ForegroundColor Green
$knownHosts = Join-Path $PSScriptRoot 'known_hosts'
& ssh -tt -o StrictHostKeyChecking=yes -o "UserKnownHostsFile=$knownHosts" -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -p 38685 root@connect.westc.seetacloud.com '/root/autodl-tmp/aurora_ablation_20261104/aurora_b_cloud/.venv/bin/python -B -u /root/autodl-tmp/aurora_ablation_20261104/completion_authorized_96/progress_view.py'
Write-Host ''
Write-Host "Viewer connection exited with code $LASTEXITCODE. Remote training is independent."
Read-Host 'Press Enter to close this window'

