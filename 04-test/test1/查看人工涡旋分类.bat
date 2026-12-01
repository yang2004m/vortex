@echo off
setlocal
if exist "%~dp0Qwen_Model_Kit\python\python.exe" (
    "%~dp0Qwen_Model_Kit\python\python.exe" -B "%~dp0open_vortex_atlas.py"
) else (
    python -B "%~dp0open_vortex_atlas.py"
)
if errorlevel 1 (
    echo Unable to open the atlas. Please keep this window for troubleshooting.
    pause
)
