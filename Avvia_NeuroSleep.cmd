@echo off
cd /d "%~dp0"
where pythonw >nul 2>nul
if errorlevel 1 (
    python -m experiments.dialogo
    if errorlevel 1 pause
) else (
    start "" pythonw -m experiments.dialogo
)
