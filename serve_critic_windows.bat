@echo off
call "%~dp0run_refiner_windows.bat" serve-critic
set "RC=%ERRORLEVEL%"
pause
exit /b %RC%
