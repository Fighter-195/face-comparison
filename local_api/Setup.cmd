@echo off
setlocal
cd /d "%~dp0"
py -3.11-64 -m venv .venv || exit /b 1
".venv\Scripts\python.exe" -m pip install -r requirements.txt || exit /b 1
".venv\Scripts\python.exe" fetch_models.py || exit /b 1
echo Setup complete.
