@echo off
setlocal
cd /d "%~dp0..\.."
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" (
  echo Python environment missing. See docs\school.md
  pause
  exit /b 1
)
choice /c 12 /m "1 - Save JSON to Downloads, 2 - Send to bot with one-time link"
if errorlevel 2 (
  ".venv\Scripts\python.exe" -m clients.school.export --upload
) else (
  ".venv\Scripts\python.exe" -m clients.school.export
)
pause
