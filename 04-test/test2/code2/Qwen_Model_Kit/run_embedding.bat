@echo off
cd /d "%~dp0"
call python.bat examples\embedding_demo.py --image examples\samples\sample_N0001.png
pause
