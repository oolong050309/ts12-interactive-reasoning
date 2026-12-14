@echo off
setlocal
cd /d "%~dp0" || exit /b 1
chcp 65001 >nul
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -B -X utf8 verify.py
) else (
  python -B -X utf8 verify.py
)
if errorlevel 1 echo Verification failed. See README.md for Python setup.
pause
