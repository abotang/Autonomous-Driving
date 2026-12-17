@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\roadlab-ready" (
  powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File "%~dp0setup.ps1"
  if errorlevel 1 goto failed
)
set PYTHONUTF8=1
".venv\Scripts\python.exe" -m drive panel
if errorlevel 1 goto failed
exit /b 0
:failed
echo See README.md for manual setup and troubleshooting.
pause
exit /b 1
