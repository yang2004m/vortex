param([switch]$WatchOnly,[switch]$NoWatch,[string]$PythonPath='D:/CodexEnvs/classification/python.exe')
$ErrorActionPreference='Stop'
[Console]::OutputEncoding=New-Object System.Text.UTF8Encoding($false)
$env:PYTHONIOENCODING='utf-8'
$root=$PSScriptRoot
$project=Split-Path $root -Parent
$oldFolder=@(Get-ChildItem -LiteralPath $project -Directory -Filter 'B*_20261104')
if ($oldFolder.Count -ne 1) { throw 'Cannot uniquely find the original deployment host key.' }
$known=Join-Path $oldFolder[0].FullName 'deployment/known_hosts'
$sshArgs=@('-o',"UserKnownHostsFile=$known",'-o','StrictHostKeyChecking=yes','-o','ServerAliveInterval=30','-p','38685')
$scpArgs=@('-O','-C','-o','IPQoS=none','-o',"UserKnownHostsFile=$known",'-o','StrictHostKeyChecking=yes','-P','38685')
$server='root@connect.westc.seetacloud.com'
$base='/root/autodl-tmp/aurora_ablation_20261104/aurora_b_cloud'
$original='/root/autodl-tmp/qwen_unfreeze_20261105'
$remote='/root/autodl-tmp/qwen_unfreeze_fast_v2_20261105'
$py="$base/.venv/bin/python"
if (-not $WatchOnly) {
    & $PythonPath -B -X utf8 (Join-Path $root 'fast_tests.py')
    if ($LASTEXITCODE -ne 0) { throw 'CPU tests failed; no remote submission.' }
    $bundle=& $PythonPath -B -X utf8 (Join-Path $root 'make_bundle.py')
    if ($LASTEXITCODE -ne 0) { throw 'Bundle failed.' }
    $b=$bundle | ConvertFrom-Json
    & scp @scpArgs $b.archive $b.bootstrap "${server}:/root/autodl-tmp/"
    if ($LASTEXITCODE -ne 0) { throw 'Upload failed; no retry.' }
    & ssh @sshArgs $server "PYTHONNOUSERSITE=1 '$py' -B '/root/autodl-tmp/$($b.bootstrap_name)' --archive '/root/autodl-tmp/$($b.archive_name)' --sha256 '$($b.sha256)' --destination '$remote' --base '$base' --original '$original' --train"
    if ($LASTEXITCODE -ne 0) { throw 'Start rejected or failed; inspect existing receipts. No automatic restart.' }
}
if (-not $NoWatch) {
    Write-Host 'Read-only progress. Closing this viewer does not stop training.'
    & ssh @sshArgs $server "AURORA_BASE='$base' AURORA_ORIGINAL='$original' PYTHONNOUSERSITE=1 '$py' -B '$remote/watch.py' --follow"
    $result=$LASTEXITCODE
    if ($result -eq 3) { Write-Host 'Optimization ready. Formal training is paused.'; exit 0 }
    if ($result -ne 0) { throw 'Viewer disconnected or task failed; reconnect with -WatchOnly. No automatic restart.' }
    $out=Join-Path $root 'downloaded_results';New-Item -ItemType Directory -Path $out -Force | Out-Null
    & scp @scpArgs "${server}:$remote/run/results_compact.tar.gz" $out
    if ($LASTEXITCODE -ne 0) { throw 'Download failed. Results remain on server.' }
    & scp @scpArgs "${server}:$remote/run/results_archive_receipt.json" $out
    if ($LASTEXITCODE -ne 0) { throw 'Receipt download failed.' }
    & $PythonPath -B -X utf8 (Join-Path $root 'collect_results.py')
    if ($LASTEXITCODE -ne 0) { throw 'Result verification failed.' }
}
