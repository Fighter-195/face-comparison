@echo off
setlocal
cd /d "%~dp0"
if not defined FACE_COMPARE_PYTHON set "FACE_COMPARE_PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%FACE_COMPARE_PYTHON%" (
    echo Python environment missing. Run Setup.cmd first.
    exit /b 1
)
"%FACE_COMPARE_PYTHON%" "current\local_api.py" %*
exit /b %errorlevel%
