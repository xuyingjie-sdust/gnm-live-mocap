@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo [GNM Live Mocap] Launching Desktop GUI...
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -m gnm_live
) else if exist "..\.venv\Scripts\python.exe" (
  "..\.venv\Scripts\python.exe" -m gnm_live
) else (
  python -m gnm_live
)
if errorlevel 1 pause
