@echo off
setlocal
set "PATH=%~dp0python;%~dp0python\Library\bin;%~dp0python\Scripts;%PATH%"
set "PYTHONNOUSERSITE=1"
set "HF_HUB_OFFLINE=1"
"%~dp0python\python.exe" %*
exit /b %errorlevel%
