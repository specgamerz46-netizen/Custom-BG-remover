@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"
title CustomBG Studio - One-Time Setup

echo ============================================================
echo   CustomBG Studio - One-Time Setup (RTX 3050 6GB / Windows)
echo ============================================================
echo.

:: 1. Locate compatible Python 3.10-3.12 (PyTorch CUDA needs 3.10-3.12)
set "PY_EXE="

if not defined PY_EXE if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" set "PY_EXE=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
if not defined PY_EXE if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PY_EXE=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not defined PY_EXE if exist "%LOCALAPPDATA%\Programs\Python\Python310\python.exe" set "PY_EXE=%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
if not defined PY_EXE if exist "C:\Python311\python.exe" set "PY_EXE=C:\Python311\python.exe"
if not defined PY_EXE if exist "C:\Python312\python.exe" set "PY_EXE=C:\Python312\python.exe"
if not defined PY_EXE if exist "C:\Python310\python.exe" set "PY_EXE=C:\Python310\python.exe"
if not defined PY_EXE if exist "C:\Program Files\Python311\python.exe" set "PY_EXE=C:\Program Files\Python311\python.exe"
if not defined PY_EXE if exist "C:\Program Files\Python312\python.exe" set "PY_EXE=C:\Program Files\Python312\python.exe"

if defined PY_EXE goto :FOUND_PYTHON

:: Try checking python executables on PATH (skipping WindowsApps stub)
for /f "delims=" %%P in ('where python 2^>nul') do call :CHECK_PY "%%P"
if defined PY_EXE goto :FOUND_PYTHON

:: Also check Windows Python launcher (py -3.11 / py -3.12)
py -3.11 -c "import sys; print(sys.executable)" > "%TEMP%\cbg_py.txt" 2>nul
if %errorlevel% equ 0 set /p PY_EXE=<"%TEMP%\cbg_py.txt"
if defined PY_EXE goto :FOUND_PYTHON

py -3.12 -c "import sys; print(sys.executable)" > "%TEMP%\cbg_py.txt" 2>nul
if %errorlevel% equ 0 set /p PY_EXE=<"%TEMP%\cbg_py.txt"
if defined PY_EXE goto :FOUND_PYTHON

echo [INFO] Compatible Python 3.10-3.12 not found.
echo        Note: PyTorch CUDA and SAM 2.1 require Python 3.10, 3.11, or 3.12.
echo [INFO] Installing Python 3.11 via winget...
echo.
winget install --id Python.Python.3.11 -e --accept-package-agreements --accept-source-agreements
if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" (
    set "PY_EXE=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
    goto :FOUND_PYTHON
)
echo.
echo [ACTION NEEDED] If Python 3.11 just finished installing, close this window
echo and double-click Setup.bat one more time.
echo If winget failed, download Python 3.11 manually from https://www.python.org/downloads/
echo and make sure to check "Add Python to PATH".
echo.
pause
exit /b 1

:CHECK_PY
if defined PY_EXE goto :eof
echo %~1 | findstr /i "WindowsApps" >nul
if %errorlevel% equ 0 goto :eof
"%~1" -c "import sys; v = sys.version_info; raise SystemExit(0 if v.major == 3 and 10 <= v.minor <= 12 else 1)" >nul 2>&1
if %errorlevel% equ 0 set "PY_EXE=%~1"
goto :eof

:FOUND_PYTHON
echo [OK] Using Python: "%PY_EXE%"
"%PY_EXE%" --version
echo.

:: 2. Check FFmpeg (auto-install via winget if missing)
where ffmpeg >nul 2>&1
if %errorlevel% equ 0 goto :FFMPEG_OK
echo [INFO] FFmpeg not found on PATH. Installing via winget...
winget install --id Gyan.FFmpeg -e --accept-package-agreements --accept-source-agreements
echo.
:FFMPEG_OK
echo [OK] FFmpeg step done.
echo.

:: 3. Create isolated virtual environment
if exist ".venv\Scripts\python.exe" goto :VENV_EXISTS
echo [1/6] Creating virtual environment in .venv ...
"%PY_EXE%" -m venv .venv
if %errorlevel% neq 0 goto :FAIL
:VENV_EXISTS
echo [1/6] Virtual environment ready.

set "VENV_PY=%~dp0.venv\Scripts\python.exe"
set "VENV_PIP=%~dp0.venv\Scripts\pip.exe"

echo.
echo [2/6] Upgrading pip, wheel, and setuptools...
"%VENV_PY%" -m pip install --upgrade pip wheel setuptools
if %errorlevel% neq 0 goto :FAIL

echo.
echo [3/6] Installing PyTorch with CUDA 12.4 for RTX 3050...
"%VENV_PIP%" install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
if %errorlevel% neq 0 goto :FAIL

echo.
echo [4/6] Installing app dependencies (FastAPI, OpenCV, PyWebView, etc.)...
"%VENV_PIP%" install -r requirements.txt
if %errorlevel% neq 0 goto :FAIL

echo.
echo [5/6] Installing Meta SAM 2.1...
"%VENV_PIP%" install --no-build-isolation "git+https://github.com/facebookresearch/sam2.git"
if %errorlevel% equ 0 goto :SAM2_OK
echo [WARN] Retrying SAM 2.1 install with standard mode...
"%VENV_PIP%" install "git+https://github.com/facebookresearch/sam2.git"
if %errorlevel% neq 0 goto :FAIL
:SAM2_OK
echo [OK] SAM 2.1 installed.

echo.
echo [OPTIONAL] Installing MatAnyone 2 for AI hair matting...
"%VENV_PIP%" install --no-deps "git+https://github.com/pq-yang/MatAnyone2.git"
"%VENV_PIP%" install einops omegaconf hydra-core timm kornia av
if %errorlevel% neq 0 echo [WARN] Some MatAnyone 2 extras skipped; Fast Refine remains built-in.

echo.
echo [6/6] Downloading SAM 2.1 Small checkpoint (~184 MB)...
"%VENV_PY%" -c "from backend.sam2_engine import download_checkpoint; download_checkpoint('small', progress_cb=lambda p,m: print(f'  {int(p*100):3d}% {m}', end='\r')); print()"
if %errorlevel% neq 0 echo [WARN] Checkpoint download can be retried inside the app top bar.

:: 4. Build React UI only if dist is missing
if exist "frontend\dist\index.html" goto :UI_OK
where npm >nul 2>&1
if %errorlevel% neq 0 goto :UI_OK
echo.
echo [UI] Building React frontend...
pushd frontend
call npm install
call npm run build
popd
:UI_OK

:: 5. Create Desktop shortcut
echo.
powershell -ExecutionPolicy Bypass -File "scripts\create_shortcut.ps1"

echo.
echo ============================================================
echo   Setup complete!
echo   Double-click "CustomBG Studio" on Desktop or
echo   "Launch CustomBG.bat" in this folder to start the app.
echo ============================================================
echo.
pause
exit /b 0

:FAIL
echo.
echo ============================================================
echo   [ERROR] Setup hit a problem above. Please copy the error
echo   text shown in this window and paste it back into chat.
echo ============================================================
echo.
pause
exit /b 1
