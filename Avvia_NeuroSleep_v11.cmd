@echo off
cd /d "%~dp0"
echo Avvio NeuroSleep v11-Pro MAX (attendere ~15s per il caricamento su GPU)...
python -m experiments.dialogo_v11 --data data_v11 --brain runs\v11\brain_v11.pt --math runs\v11\mathnet_v11.pt
if errorlevel 1 pause
