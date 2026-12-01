@echo off
setlocal
if exist "%USERPROFILE%\anaconda3\python.exe" (
    "%USERPROFILE%\anaconda3\python.exe" -B "%~dp0serve_atlas.py"
) else (
    python -B "%~dp0serve_atlas.py"
)
if errorlevel 1 (
    echo Unable to start the atlas. You can also open index.html directly.
    pause
)
