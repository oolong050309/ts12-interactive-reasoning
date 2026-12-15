@echo off
setlocal
if /I not "%~d0"=="C:" (
  echo Extract the folder to drive C first.
  pause
  exit /b 1
)
cd /d "%~dp0" || exit /b 1
set "PY=%CD%\.venv\Scripts\python.exe"
if not exist "%PY%" if defined VIRTUAL_ENV set "PY=%VIRTUAL_ENV%\Scripts\python.exe"
if not exist "%PY%" (
  echo Missing Python. See docs\REFINER.md for the local .venv setup.
  pause
  exit /b 1
)
set "ACTION=%~1"
if "%ACTION%"=="" set "ACTION=run"
set "TEMP=%CD%\repro\tmp"
set "TMP=%TEMP%"
if not exist "%TEMP%" mkdir "%TEMP%" || exit /b 1
"%PY%" -I -B -X utf8 -u windows_refiner.py "%ACTION%"
set "RC=%ERRORLEVEL%"
echo Exit code %RC%
if "%~1"=="" pause
exit /b %RC%
