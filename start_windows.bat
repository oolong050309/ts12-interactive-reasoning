@echo off
setlocal
cd /d "%~dp0" || exit /b 1
chcp 65001 >nul
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
echo Open http://127.0.0.1:8765/ in a browser. Press Ctrl+C to exit.
echo Loading the two sample turns. See README.md for live chat.
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -B -X utf8 -m ts12.server
) else (
  python -B -X utf8 -m ts12.server
)
if errorlevel 1 pause
