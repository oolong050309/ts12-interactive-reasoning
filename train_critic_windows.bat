@echo off
call "%~dp0run_refiner_windows.bat" critic
set "RC=%ERRORLEVEL%"
pause
exit /b %RC%
