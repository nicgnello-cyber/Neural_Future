@echo off
cd /d "%~dp0"
where pythonw >nul 2>nul
if errorlevel 1 (
    python -m experiments.dialogo_v10 --gui
    if errorlevel 1 pause
) else (
    start "" pythonw -m experiments.dialogo_v10 --gui
)
