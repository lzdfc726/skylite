@echo off
setlocal
cd /d "%~dp0"
if not exist ".env" if exist "..\openskidive\.env" set "OPENSKIDIVE_ENV_FILE=%~dp0..\openskidive\.env"
set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" set "PYTHON_EXE=%~dp0..\openskidive-phase3\.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
  echo No Python environment found. See README.md for setup.
  pause
  exit /b 1
)
"%PYTHON_EXE%" -B -X utf8 -m openskidive.launcher
if errorlevel 1 pause
endlocal
