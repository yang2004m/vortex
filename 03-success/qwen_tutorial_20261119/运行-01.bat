@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
"..\.venv\Scripts\python.exe" "01_看图问答.py"
echo.
echo ================== 运行结束，按任意键关闭 ==================
pause >nul
