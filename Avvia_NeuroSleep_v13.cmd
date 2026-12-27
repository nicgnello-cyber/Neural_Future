@echo off
cd /d "%~dp0"
set PYTHONPATH=%CD%
python -m experiments.dialogo_v13 --data data_v13 --ckpt runs/v13/llm_v13_dpo.pt
pause
