@echo off
setlocal
set "PYTHONUTF8=1"
set "HF_HOME=%~dp0cache\huggingface"
set "TORCH_HOME=%~dp0cache\torch"
set "MPLCONFIGDIR=%~dp0cache\matplotlib"
set "XDG_CACHE_HOME=%~dp0cache"
set "TEMP=%~dp0tmp"
set "TMP=%~dp0tmp"
pushd "%~dp0"
call "D:\test\test3\code\Qwen_Model_Kit\python.bat" -B "D:\test\test3\code\aurora_qwen\run.py" --config "%~dp0paired.toml" run %*
set "paired_exit=%errorlevel%"
popd
exit /b %paired_exit%
