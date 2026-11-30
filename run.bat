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
"%PYTHON_EXE%" -c "import flask, cv2, yaml, ultralytics, onnxruntime, PIL" >nul 2>nul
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

:: 5. Guard against duplicate launch on port 5000
netstat -ano | findstr ":5000 " | findstr "LISTENING" >nul 2>nul
if not errorlevel 1 (
    echo ==============================================================
    echo   Kora is already running on http://127.0.0.1:5000
    echo   Opening existing dashboard in browser...
    echo ==============================================================
    start "" http://127.0.0.1:5000
    pause
    exit /b 0
)

:: 6. Performance & Real-Time Camera Optimization Flags (Tuned for Ultra 5 125H)
set "OMP_NUM_THREADS=6"
set "MKL_NUM_THREADS=6"
set "ORT_INTRA_OP_NUM_THREADS=4"

echo ==============================================================
echo   Kora - Starting Real-Time Web Dashboard...
echo   Python:      %PYTHON_EXE%
echo   Dashboard:   http://127.0.0.1:5000
echo   Press Ctrl+C to stop
echo ==============================================================

"%PYTHON_EXE%" "%CD%\web_app.py" %*
pause
