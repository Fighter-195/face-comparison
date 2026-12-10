@echo off
setlocal
set "BENCHMARK_PYTHON=%~dp0.venv-cuda\Scripts\python.exe"
if not exist "%BENCHMARK_PYTHON%" (
    echo The benchmark Python environment is missing. See README.md.
    exit /b 1
)
"%BENCHMARK_PYTHON%" "%~dp0current\run_benchmark.py" %*
exit /b %ERRORLEVEL%
