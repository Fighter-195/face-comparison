@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.11-64 -m venv .venv
    if errorlevel 1 (
        echo Setup requires the 64-bit Windows build of Python 3.11 and the Python launcher.
        exit /b 1
    )
)
".venv\Scripts\python.exe" -m pip install -r "current\local_api_requirements.txt"
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m pip check
if errorlevel 1 exit /b 1
echo Setup complete. Run Start.cmd to start the local API.
