@echo off
python "%~dp0auroral_vortex_cropper.py" %*
if errorlevel 1 pause
