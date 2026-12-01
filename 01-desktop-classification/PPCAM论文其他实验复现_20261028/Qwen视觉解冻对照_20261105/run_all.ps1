param(
    [switch]$WatchOnly,
    [switch]$NoWatch,
    [string]$PythonPath = 'D:/CodexEnvs/classification/python.exe',
    [string]$Server = 'root@connect.westc.seetacloud.com',
    [int]$Port = 38685
)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
$env:PYTHONIOENCODING = 'utf-8'
$taskRoot = $PSScriptRoot
$oldDeployment = Join-Path (Split-Path $taskRoot -Parent) 'B方案_云端完整消融_20261104/deployment'
$knownHosts = Join-Path $oldDeployment 'known_hosts'
if (-not (Test-Path -LiteralPath $knownHosts)) { throw 'Existing server host key file is missing; no new credentials will be created.' }
$sshArgs = @('-o', "UserKnownHostsFile=$knownHosts", '-o', 'StrictHostKeyChecking=yes', '-o', 'ServerAliveInterval=30', '-o', 'ServerAliveCountMax=6', '-p', "$Port")
$scpArgs = @('-O', '-C', '-o', 'IPQoS=none', '-o', "UserKnownHostsFile=$knownHosts", '-o', 'StrictHostKeyChecking=yes', '-P', "$Port")
$remoteBase = '/root/autodl-tmp/aurora_ablation_20261104/aurora_b_cloud'
$remoteRoot = '/root/autodl-tmp/qwen_unfreeze_20261105'
$remotePython = "$remoteBase/.venv/bin/python"
if (-not $WatchOnly) {
    Write-Host 'Checking local CPU tests. No GPU training on this computer.'
    & $PythonPath -B -X utf8 (Join-Path $taskRoot 'cpu_check.py')
    if ($LASTEXITCODE -ne 0) { throw 'CPU checks failed; nothing submitted.' }
    $bundleText = & $PythonPath -B -X utf8 (Join-Path $taskRoot 'make_bundle.py')
    if ($LASTEXITCODE -ne 0) { throw 'Package preparation failed.' }
    $bundle = $bundleText | ConvertFrom-Json
    Write-Host 'Uploading the small code package. Images and official weights are reused read-only on the server.'
    & scp @scpArgs $bundle.archive $bundle.bootstrap "${Server}:/root/autodl-tmp/"
    if ($LASTEXITCODE -ne 0) { throw 'Upload failed; not launching or retrying.' }
    $submitCommand = "PYTHONNOUSERSITE=1 '$remotePython' -B '/root/autodl-tmp/$($bundle.bootstrap_name)' --archive '/root/autodl-tmp/$($bundle.archive_name)' --sha256 '$($bundle.sha256)' --destination '$remoteRoot' --base '$remoteBase'"
    & ssh @sshArgs $Server $submitCommand
    if ($LASTEXITCODE -ne 0) { throw 'Submission failed; history preserved. No automatic retry.' }
}
if (-not $NoWatch) {
    Write-Host 'Live progress: Ctrl+C closes this viewer only. Remote training continues.'
    & ssh @sshArgs $Server "AURORA_BASE='$remoteBase' PYTHONNOUSERSITE=1 '$remotePython' -B '$remoteRoot/watch.py' --follow"
    if ($LASTEXITCODE -ne 0) { throw 'Viewer disconnected or experiment failed. Use -WatchOnly to inspect; no new queue is created.' }
    $localResults = Join-Path $taskRoot 'downloaded_results'
    New-Item -ItemType Directory -Path $localResults -Force | Out-Null
    & scp @scpArgs "${Server}:$remoteRoot/run/results_compact.tar.gz" $localResults
    if ($LASTEXITCODE -ne 0) { throw 'Training finished; compact report download failed. Remote results remain intact.' }
    & scp @scpArgs "${Server}:$remoteRoot/run/results_archive_receipt.json" $localResults
    if ($LASTEXITCODE -ne 0) { throw 'Archive receipt download failed; verify before extracting.' }
    & $PythonPath -B -X utf8 (Join-Path $taskRoot 'collect_results.py')
    if ($LASTEXITCODE -ne 0) { throw 'Downloaded result verification failed.' }
}
