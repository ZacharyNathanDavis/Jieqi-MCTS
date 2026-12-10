@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-play-cpu.txt
if errorlevel 1 goto failed
.venv\Scripts\python.exe tools\doctor.py --device cpu
if errorlevel 1 goto failed
echo Ready. Run play.cmd
pause
exit /b 0
:failed
echo Setup failed. Read the message above.
pause
exit /b 1
