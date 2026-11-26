@echo off
setlocal

set "localStartup=%~dp0.data\Start-Local.ps1"
if exist "%localStartup%" (
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%localStartup%" %*
) else (
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\Start.ps1" %*
)
set "status=%errorlevel%"
if "%status%"=="0" exit /b 0

echo STEMLINE could not start. See the message above.
pause
exit /b %status%
