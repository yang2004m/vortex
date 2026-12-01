@echo off
cd /d "%~dp0"
call python.bat examples\instruct_demo.py --image examples\samples\sample_N0001.png --max-new-tokens 128
pause
