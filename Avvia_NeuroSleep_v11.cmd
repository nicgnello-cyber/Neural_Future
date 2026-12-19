@echo off
cd /d "%~dp0"
python experiments\dialogo_v11.py --data data_v11 --brain runs\v11\brain_v11.pt --math runs\v11\mathnet_v11.pt
pause
