@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv-report\Scripts\python.exe" (
  echo Run Setup.cmd first.
  pause
  exit /b 1
)
echo Open http://127.0.0.1:8766/paired in your browser.
".venv-report\Scripts\python.exe" -m integration.app --port 8766
if errorlevel 1 pause
