param([switch]$UserRequestedResume)
if (-not $UserRequestedResume) { throw 'User paused this task. Resume requires a new explicit user request.' }
$env:PPCAM_EXPLICIT_USER_RESUME='1'
$experimentRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $experimentRoot
if (Test-Path -LiteralPath 'review/supervisor_start.json') { throw 'Already launched; no duplicate or implicit resume.' }
if (-not (Test-Path -LiteralPath 'review/freeze_receipt.json')) { throw 'Missing frozen binding.' }
$wrapperCode=1
@{time=(Get-Date).ToString('o');pid=$PID;role='PPCAM200_train_wrapper'} | ConvertTo-Json | Set-Content -LiteralPath 'review/train_wrapper_start.json' -Encoding UTF8
try {
 & 'D:/CodexEnvs/classification/python.exe' -B code/supervise.py
 $wrapperCode=$LASTEXITCODE
} finally {
 @{time=(Get-Date).ToString('o');pid=$PID;exit_code=$wrapperCode} | ConvertTo-Json | Set-Content -LiteralPath 'review/train_wrapper_exit.json' -Encoding UTF8
}
exit $wrapperCode
