@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"
title Kora - Real-Time PPE Safety Engine

:: 1. Locate existing virtual environment (project-local or workspace root)
set "VENV_DIR="
if exist "%CD%\.venv\Scripts\python.exe" set "VENV_DIR=%CD%\.venv"
if "%VENV_DIR%"=="" if exist "%CD%\..\.venv\Scripts\python.exe" set "VENV_DIR=%CD%\..\.venv"

:: 2. Auto-create .venv if missing (portable setup for new PCs / lab systems)
if "%VENV_DIR%"=="" (
    echo [SETUP] Virtual environment not found. Creating .venv...
    where python >nul 2>nul
    if errorlevel 1 (
        echo [ERROR] Python 3 is not installed or not in PATH.
        pause
        exit /b 1
    )
    python -m venv "%CD%\.venv"
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
    set "VENV_DIR=%CD%\.venv"
    echo [SETUP] Installing dependencies from requirements.txt...
    "%VENV_DIR%\Scripts\python.exe" -m pip install --upgrade pip
    "%VENV_DIR%\Scripts\python.exe" -m pip install -r "%CD%\requirements.txt"
)

set "PYTHON_EXE=%VENV_DIR%\Scripts\python.exe"
set "PATH=%VENV_DIR%\Scripts;%PATH%"

:: 3. Verify core packages (auto-install only if missing)
"%PYTHON_EXE%" -c "import flask, cv2, yaml, ultralytics, onnxruntime, PIL, scipy, lap" >nul 2>nul
if errorlevel 1 (
    echo [SETUP] Installing missing dependencies from requirements.txt...
    "%PYTHON_EXE%" -m pip install -r "%CD%\requirements.txt"
    if errorlevel 1 (
        echo [ERROR] Dependency installation failed.
        pause
        exit /b 1
    )
)

:: 4. Verify trained model weights exist
if not exist "%CD%\weights\best.onnx" if not exist "%CD%\weights\best.pt" (
    echo [ERROR] Model weights not found in weights\best.onnx or weights\best.pt
    pause
    exit /b 1
)

:: 5. Determine target port (--port N, default 5000) and guard against port conflicts
set "APP_PORT=5000"
set "NEXT_IS_PORT=0"
for %%A in (%*) do (
    if "!NEXT_IS_PORT!"=="1" (
        set "APP_PORT=%%A"
        set "NEXT_IS_PORT=0"
    ) else if /i "%%A"=="--port" (
        set "NEXT_IS_PORT=1"
    )
)

"%PYTHON_EXE%" -c "import socket, sys; s=socket.socket(); s.settimeout(0.5); rc=s.connect_ex(('127.0.0.1', int(sys.argv[1]))); s.close(); sys.exit(0 if rc == 0 else 1)" "%APP_PORT%" >nul 2>nul
if not errorlevel 1 (
    "%PYTHON_EXE%" -c "import json, sys, urllib.request; d=json.loads(urllib.request.urlopen('http://127.0.0.1:' + sys.argv[1] + '/api/stats', timeout=1).read()); sys.exit(0 if 'workers' in d and 'source' in d else 1)" "%APP_PORT%" >nul 2>nul
    if not errorlevel 1 (
        echo ==============================================================
        echo   Kora is already running on http://127.0.0.1:%APP_PORT%
        echo   Opening existing dashboard in browser...
        echo ==============================================================
        start "" http://127.0.0.1:%APP_PORT%
        pause
        exit /b 0
    ) else (
        echo [ERROR] Port %APP_PORT% is already in use by another application.
        echo         Run with a different port: run.bat --port 5055
        pause
        exit /b 1
    )
)

:: 6. Performance & Real-Time Camera Optimization Flags (bounded to <= 6 threads)
set "CPU_THREADS=%NUMBER_OF_PROCESSORS%"
if "!CPU_THREADS!"=="" set "CPU_THREADS=4"
if !CPU_THREADS! GTR 6 set "CPU_THREADS=6"
set "OMP_NUM_THREADS=!CPU_THREADS!"
set "MKL_NUM_THREADS=!CPU_THREADS!"
set "ORT_INTRA_OP_NUM_THREADS=4"

echo ==============================================================
echo   Kora - Starting Real-Time Web Dashboard...
echo   Python:      %PYTHON_EXE%
echo   Dashboard:   http://127.0.0.1:%APP_PORT%
echo   Press Ctrl+C to stop
echo ==============================================================

"%PYTHON_EXE%" "%CD%\web_app.py" %*
pause
