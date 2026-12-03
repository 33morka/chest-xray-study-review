@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv-report\Scripts\python.exe" (
  python -m venv .venv-report
  if errorlevel 1 goto failed
)
".venv-report\Scripts\python.exe" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0+cpu torchvision==0.23.0+cpu
if errorlevel 1 goto failed
".venv-report\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
echo Setup complete. Open Start.cmd next.
pause
exit /b 0
:failed
echo Setup failed. Check that 64-bit Python 3.13 is installed and review the message above.
pause
exit /b 1
