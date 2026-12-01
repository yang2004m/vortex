param()
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$Audit = $PSScriptRoot
$Project = 'D:\test\test3'
$Code = Join-Path $Project 'code'
$Py = Join-Path $Code 'Qwen_Model_Kit\python.bat'
$Entry = Join-Path $Code 'aurora_qwen\run.py'
$Cfg = Join-Path $Audit 'audit.toml'
$DetectCfg = Join-Path $Audit 'detection.toml'
$Logs = Join-Path $Audit 'logs'
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:HF_HOME = Join-Path $Audit 'cache\huggingface'
$env:TORCH_HOME = Join-Path $Audit 'cache\torch'
$env:MPLCONFIGDIR = Join-Path $Audit 'cache\matplotlib'
$env:XDG_CACHE_HOME = Join-Path $Audit 'cache'
$env:TRITON_CACHE_DIR = Join-Path $Audit 'cache\triton'
$env:CUDA_CACHE_PATH = Join-Path $Audit 'cache\cuda'
$env:TEMP = Join-Path $Audit 'tmp'
$env:TMP = $env:TEMP

function Set-Utf8Text([string]$TargetFile, [string]$Text) {
    [IO.File]::WriteAllText($TargetFile, $Text, [Text.UTF8Encoding]::new($false))
}

function Get-Quoted([string]$Value) {
    "'" + $Value.Replace("'", "''") + "'"
}

function Invoke-Stage {
    param(
        [Parameter(Mandatory=$true)][string]$Id,
        [Parameter(Mandatory=$true)][string[]]$Arguments,
        [Parameter(Mandatory=$true)][string[]]$Inputs,
        [Parameter(Mandatory=$true)][string[]]$Outputs
    )
    $logPath = Join-Path $Logs "$Id.log"
    $commandPath = Join-Path $Logs "$Id.command.txt"
    $statusPath = Join-Path $Logs "$Id.json"
    if (Test-Path -LiteralPath $statusPath) { throw "Stage already recorded: $Id" }
    $command = "& $(Get-Quoted $Py) " + (($Arguments | ForEach-Object { Get-Quoted $_ }) -join ' ')
    $captured = "Set-Location -LiteralPath " + (Get-Quoted $Audit) + "`r`n" + $command + "`r`n"
    Set-Utf8Text $commandPath $captured
    $state = [ordered]@{ stage=$Id; cwd=$Audit; started=(Get-Date -Format o); command=$command; inputs=$Inputs;
                         outputs=$Outputs; log=$logPath; status='running'; exit_code=$null }
    Set-Utf8Text $statusPath ($state | ConvertTo-Json -Depth 5)
    Write-Output "[$Id] start"
    $watch = [Diagnostics.Stopwatch]::StartNew()
    $state.status = 'failed'
    try {
        Push-Location -LiteralPath $Audit
        try {
            & $Py @Arguments *> $logPath
            $state.exit_code = $LASTEXITCODE
        } finally { Pop-Location }
        if ($state.exit_code -eq 0) {
            $missing = @($Outputs | Where-Object { -not (Test-Path -LiteralPath $_) })
            if ($missing.Count -eq 0) { $state.status = 'passed' }
            else { $state.missing_outputs = $missing }
        }
    } finally {
        $state.finished = Get-Date -Format o
        $state.seconds = [math]::Round($watch.Elapsed.TotalSeconds, 3)
        Set-Utf8Text $statusPath ($state | ConvertTo-Json -Depth 5)
    }
    Write-Output "[$Id] $($state.status) ($($state.seconds)s)"
    if ($state.status -ne 'passed') { throw "Stage $Id failed. See $logPath" }
}
