param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$PythonArguments
)

$ErrorActionPreference = 'Stop'
$environmentPrefix = 'D:\CodexEnvs\classification'
$pythonExe = Join-Path $environmentPrefix 'python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) {
    throw "Environment interpreter is missing: $pythonExe"
}
$env:PATH = "$environmentPrefix;$environmentPrefix\Scripts;$environmentPrefix\Library\bin;" + $env:PATH
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PIP_CACHE_DIR = 'D:\CodexEnvs\cache\pip'
$env:TMPDIR = 'D:\CodexEnvs\cache\tmp'
$env:MPLCONFIGDIR = Join-Path $PSScriptRoot '.matplotlib'
& $pythonExe @PythonArguments
exit $LASTEXITCODE
