param([Parameter(Mandatory=$true)][ValidateSet('BCAM','TSCAM','CATR')][string]$Method)
$experimentRoot = Split-Path -Parent $PSScriptRoot
$methodRunPath = (Resolve-Path -LiteralPath (Join-Path $experimentRoot $Method)).Path
if (Test-Path -LiteralPath (Join-Path $methodRunPath 'review/supervisor_start.json')) {
    throw 'This method supervisor has already started; no duplicate launch or implicit resume.'
}
if (-not (Test-Path -LiteralPath (Join-Path $methodRunPath 'review/freeze_receipt.json'))) {
    throw 'A finalized binding is required before launch.'
}
Set-Location -LiteralPath $methodRunPath
$methodWrapperCode = 1
@{time=(Get-Date).ToString('o');pid=$PID;role=($Method+'_train_wrapper')} | ConvertTo-Json | Set-Content -LiteralPath 'review/train_wrapper_start.json' -Encoding UTF8
try {
    & 'D:/CodexEnvs/classification/python.exe' -B code/supervise.py
    $methodWrapperCode = $LASTEXITCODE
} finally {
    @{time=(Get-Date).ToString('o');pid=$PID;exit_code=$methodWrapperCode} | ConvertTo-Json | Set-Content -LiteralPath 'review/train_wrapper_exit.json' -Encoding UTF8
}
exit $methodWrapperCode
