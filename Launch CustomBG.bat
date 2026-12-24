@echo off
cd /d "%~dp0"

if not exist ".venv\Scripts\pythonw.exe" (
    if exist ".venv\Scripts\python.exe" (
        start "" ".venv\Scripts\python.exe" launcher.py
        exit /b 0
    )
    echo CustomBG Studio is not set up yet.
    echo Run Setup.bat first!
    pause
    exit /b 1
)

:: Launch cleanly with pythonw.exe (no black console window!)
start "" ".venv\Scripts\pythonw.exe" launcher.py
exit /b 0
