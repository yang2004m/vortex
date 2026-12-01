@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_all.ps1"
set "taskExit=%errorlevel%"
echo.
echo Exit code: %taskExit%
pause
exit /b %taskExit%
