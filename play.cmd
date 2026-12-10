@echo off
cd /d "%~dp0"
if exist .venv\Scripts\python.exe (
  .venv\Scripts\python.exe tools\play.py %*
) else (
  python tools\play.py %*
)
pause
