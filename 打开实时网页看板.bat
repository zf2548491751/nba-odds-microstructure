@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PY=E:\conda_envs\aedrl\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -c "import main; main.MODE='dashboard'; main.main()"
pause
