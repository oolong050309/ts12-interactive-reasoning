@echo off
setlocal
cd /d "%~dp0" || exit /b 1
chcp 65001 >nul
set "PY=%CD%\.venv\Scripts\python.exe"
if not exist "%PY%" if defined VIRTUAL_ENV set "PY=%VIRTUAL_ENV%\Scripts\python.exe"
set "ACTION=%~1"
if not defined ACTION set "ACTION=serve-critic"
if /I "%ACTION%"=="demo" goto demo

if /I not "%~d0"=="C:" (
  echo Extract the folder to drive C first.
  pause
  exit /b 1
)
if not exist "%PY%" (
  echo Missing Python. See docs\REFINER.md for the local .venv setup.
  pause
  exit /b 1
)
set "TEMP=%CD%\repro\tmp"
set "TMP=%TEMP%"
if not exist "%TEMP%" mkdir "%TEMP%" || exit /b 1
"%PY%" -I -B -X utf8 -u windows_refiner.py "%ACTION%"
set "RC=%ERRORLEVEL%"
if "%~1"=="" pause
exit /b %RC%

:demo
if not exist "%PY%" set "PY=python"
"%PY%" -E -s -B -X utf8 -u -m ts12.server --backend replay --port 8765
exit /b %ERRORLEVEL%
