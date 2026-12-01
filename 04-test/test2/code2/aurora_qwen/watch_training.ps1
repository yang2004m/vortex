# Read a running experiment's three stage logs and render a live console status.
param(
    [Parameter(Mandatory = $true)][string]$RunPath,
    [ValidateRange(1, 60)][int]$PollSeconds = 3,
    [switch]$Once
)

$target = (Resolve-Path -LiteralPath $RunPath -ErrorAction Stop).Path
$stages = @(
    @{ Prefix = 'instruct'; Label = 'Instruct 4B LoRA' },
    @{ Prefix = 'projection'; Label = 'Frozen Embedding projection' },
    @{ Prefix = 'embedding'; Label = 'Embedding 2B LoRA' }
)
$logStates = @{}
$eventPattern = '(?m)^(?:step=[0-9]+ loss=[0-9.eE+-]+[^\r\n]*|Traceback \(most recent call last\):|[A-Za-z_.]+(?:Error|Exception):[^\r\n]*)'

function Read-RunJson([string]$Path) {
    if (Test-Path -LiteralPath $Path -PathType Leaf) {
        try { Get-Content -LiteralPath $Path -Raw -Encoding utf8 | ConvertFrom-Json }
        catch { return }
    }
}

function Read-StageLog([string]$Path) {
    # Quantization can produce thousands of warning lines between step records.
    # Keep the last progress events and scan only bytes added since the last update.
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return }
    try {
        $stream = [IO.File]::Open($Path, 'Open', 'Read', 'ReadWrite')
        try {
            $log = $logStates[$Path]
            if (-not $log -or $log.Offset -gt $stream.Length) {
                $log = @{ Offset = 0L; Partial = ''; Recent = @(); Failed = $false; Errors = @() }
                $logStates[$Path] = $log
            }
            [void]$stream.Seek($log.Offset, 'Begin')
            $reader = [IO.StreamReader]::new($stream, [Text.Encoding]::UTF8, $true, 4096, $true)
            try {
                $delta = $log.Partial + $reader.ReadToEnd()
                $log.Offset = $stream.Position
            } finally { $reader.Dispose() }
        } finally { $stream.Dispose() }
        $end = $delta.LastIndexOf("`n")
        $log.Partial = $delta.Substring($end + 1)
        if ($end -ge 0) {
            foreach ($entry in [regex]::Matches($delta.Substring(0, $end + 1), $eventPattern)) {
                if ($entry.Value.StartsWith('step=')) {
                    $log.Recent = @($log.Recent + $entry.Value | Select-Object -Last 3)
                } elseif ($entry.Value.StartsWith('Traceback')) {
                    $log.Failed = $true
                } elseif ($log.Failed) {
                    $log.Errors = @($log.Errors + $entry.Value | Select-Object -Last 2)
                }
            }
        }
    } catch {
        # Retain the last readable state if a log is momentarily unavailable.
    }
    return $logStates[$Path]
}

function Get-Stage($Definition) {
    $stageDir = Get-ChildItem -LiteralPath $target -Directory -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -match ('^' + $Definition.Prefix + '_[0-9]+e$') } |
        Sort-Object { [int]($_.Name -replace '^.*_([0-9]+)e$', '$1') } |
        Select-Object -Last 1
    if (-not $stageDir) {
        return [pscustomobject]@{ Label = $Definition.Label; State = 'queued'; Recent = @() }
    }

    $spec = Read-RunJson (Join-Path $stageDir.FullName 'run.json')
    $finish = Read-RunJson (Join-Path $stageDir.FullName 'checkpoint.json')
    $checkpointRoot = Join-Path $stageDir.FullName 'checkpoints'
    $lastCheckpoint = Get-ChildItem -LiteralPath $checkpointRoot -Directory -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -match '^step-[0-9]+$' } | Sort-Object Name | Select-Object -Last 1
    $saved = 0
    if ($lastCheckpoint) { $saved = [int]($lastCheckpoint.Name -replace '^step-', '') }
    $logFile = Join-Path $target ($stageDir.Name + '.log')
    $log = Read-StageLog $logFile
    $recent = $log.Recent
    $reported = 0
    if ($recent.Count -gt 0 -and $recent[-1] -match '^step=([0-9]+) ') {
        $reported = [int]$Matches[1]
    }
    $step = [Math]::Max($saved, $reported)
    $state = 'running'
    if ($finish) {
        $state = 'done'
        $step = [int]$finish.steps
    } elseif ($log.Failed) {
        $state = 'error'
        $recent = $log.Errors
    }

    $epochs = 0
    $stepsPerEpoch = 0
    $budget = 0
    $eta = ''
    if ($spec -and $spec.records -gt 0 -and $spec.grad_accum -gt 0) {
        $epochs = [int]$spec.epochs
        $stepsPerEpoch = [int][Math]::Ceiling([double]$spec.records / $spec.grad_accum)
        $budget = $epochs * $stepsPerEpoch
        if ($spec.max_steps -gt 0) { $budget = [Math]::Min($budget, [int]$spec.max_steps) }
        $first = 0
        if ($spec.resume_from -match 'step-([0-9]+)$') { $first = [int]$Matches[1] }
        if ($state -eq 'running' -and $step -gt $first -and $budget -gt $step -and (Test-Path -LiteralPath $logFile)) {
            $elapsed = ((Get-Date) - (Get-Item -LiteralPath $logFile).CreationTime).TotalSeconds
            if ($elapsed -gt 0) {
                $span = [TimeSpan]::FromSeconds($elapsed * ($budget - $step) / ($step - $first))
                $eta = '   ETA {0:00}:{1:00}:{2:00}' -f [Math]::Floor($span.TotalHours), $span.Minutes, $span.Seconds
            }
        }
    }
    [pscustomobject]@{ Label = $Definition.Label; State = $state; Step = $step; Steps = $budget;
        Epoch = $(if ($stepsPerEpoch) { [Math]::Floor($step / $stepsPerEpoch) } else { 0 });
        Epochs = $epochs; Saved = $saved; Recent = $recent; Eta = $eta }
}

if (-not $Once) { $Host.UI.RawUI.WindowTitle = "Aurora Qwen - $(Split-Path -Leaf $target)" }
do {
    $status = @($stages | ForEach-Object { Get-Stage $_ })
    if (-not $Once) { Clear-Host }
    Write-Host ("AURORA QWEN  |  LIVE TRAINING  |  {0}" -f (Get-Date -Format 'HH:mm:ss')) -ForegroundColor Cyan
    Write-Host $target -ForegroundColor DarkGray
    Write-Host ''
    foreach ($item in $status) {
        if (-not $item.Steps) {
            Write-Host ("{0,-31} {1}" -f $item.Label, $item.State)
        } else {
            $ratio = [Math]::Min(1.0, [double]$item.Step / $item.Steps)
            $width = [int][Math]::Floor(26 * $ratio)
            $bar = ('=' * $width) + ('.' * (26 - $width))
            Write-Host ("{0,-31} [{1}] {2,5:P0}  {3}" -f $item.Label, $bar, $ratio, $item.State)
            Write-Host ("  steps {0}/{1}  |  epochs finished {2}/{3}  |  checkpoint step {4}{5}" -f
                $item.Step, $item.Steps, $item.Epoch, $item.Epochs, $item.Saved, $item.Eta)
        }
        foreach ($line in $item.Recent) { Write-Host "  $line" -ForegroundColor DarkGray }
        Write-Host ''
    }
    Write-Host 'Updates use the latest logged step. Close this window to stop viewing.' -ForegroundColor DarkGray
    $complete = @($status | Where-Object State -eq 'done').Count -eq $status.Count
    $errorState = @($status | Where-Object State -eq 'error').Count -gt 0
    if ($Once -or $complete -or $errorState) { break }
    Start-Sleep -Seconds $PollSeconds
} while ($true)
