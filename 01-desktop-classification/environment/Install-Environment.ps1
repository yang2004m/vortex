param(
    [string]$EnvironmentPrefix = 'D:\CodexEnvs\classification',
    [string]$CacheRoot = 'D:\CodexEnvs\cache',
    [string]$BasePython = 'C:\Users\DeepLearningGroup\anaconda3\python.exe'
)

$ErrorActionPreference = 'Stop'
$env:CONDA_PKGS_DIRS = Join-Path $CacheRoot 'conda'
$env:PIP_CACHE_DIR = Join-Path $CacheRoot 'pip'
$env:TMPDIR = Join-Path $CacheRoot 'tmp'
$env:CLASSIFICATION_DOWNLOAD_CACHE = Join-Path $CacheRoot 'verified-packages'
$env:PYTHONNOUSERSITE = '1'
New-Item -ItemType Directory -Path $env:CONDA_PKGS_DIRS,$env:PIP_CACHE_DIR,$env:TMPDIR -Force | Out-Null
$pythonExe = Join-Path $EnvironmentPrefix 'python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) {
    & $BasePython -m conda create --prefix $EnvironmentPrefix python=3.10.22 pip -y --no-default-packages --solver classic --override-channels -c https://repo.anaconda.com/pkgs/main --quiet
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
$env:PATH = "$EnvironmentPrefix;$EnvironmentPrefix\Scripts;$EnvironmentPrefix\Library\bin;" + $env:PATH
& $pythonExe -c 'import sys; assert sys.version_info[:2] == (3, 10), sys.version'
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$pipLog = Join-Path $PSScriptRoot 'installation.log'
& $pythonExe -m pip install --disable-pip-version-check --progress-bar off --no-cache-dir --index-url https://pypi.org/simple --log $pipLog pip==25.0.1 setuptools==75.8.0 wheel==0.45.1
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$torchWheel = Join-Path $CacheRoot 'wheels\torch-2.5.1+cu124-cp310-cp310-win_amd64.whl'
& $pythonExe (Join-Path $PSScriptRoot 'download_verified_wheel.py') --url 'https://download.pytorch.org/whl/cu124/torch-2.5.1%2Bcu124-cp310-cp310-win_amd64.whl' --sha256 '6f99d8459369cfd6661c2aee14787592fe50156a33faf9ef643ba04e42d6543f' --size 2510729365 --output $torchWheel
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$pipRunner = Join-Path $PSScriptRoot 'pip_verified_downloads.py'
& $pythonExe $pipRunner install --disable-pip-version-check --progress-bar off --no-cache-dir --index-url https://pypi.org/simple --log $pipLog $torchWheel
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $pythonExe $pipRunner install --disable-pip-version-check --progress-bar off --no-cache-dir --no-deps --index-url https://download.pytorch.org/whl/cu124 --log $pipLog torchvision==0.20.1
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $pythonExe $pipRunner install --disable-pip-version-check --progress-bar off --no-cache-dir --no-build-isolation --prefer-binary --index-url https://pypi.org/simple --log $pipLog -r (Join-Path $PSScriptRoot 'requirements.txt')
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $pythonExe -m pip check
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $pythonExe (Join-Path $PSScriptRoot 'verify_environment.py')
exit $LASTEXITCODE
