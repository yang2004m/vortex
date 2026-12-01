@echo off
rem Launch the image-caption similarity GUI with the project venv. No console window.
setlocal
cd /d "%~dp0"
if not exist "..\.venv\Scripts\pythonw.exe" (
    echo [ERROR] Python venv not found: ..\.venv\Scripts\pythonw.exe
    pause
    exit /b 1
)
start "" "..\.venv\Scripts\pythonw.exe" "app_embedding.py"
