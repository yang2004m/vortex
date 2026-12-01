@echo off
call "%~dp0Qwen_Model_Kit\python.bat" -B "%~dp0aurora_qwen\run.py" run %*
exit /b %errorlevel%
