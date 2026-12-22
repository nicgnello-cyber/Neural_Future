@echo off
cd /d "%~dp0"
echo Avvio NeuroSleep v12-Frontier (~605M, attendere ~15-20s per il caricamento su GPU)...
python -m experiments.dialogo_v12 --data data_v12 --brain runs\v12\brain_v12_dpo.pt --math runs\v12\mathnet_v12.pt
if errorlevel 1 pause
