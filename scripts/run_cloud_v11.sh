#!/usr/bin/env bash
# NeuroSleep v11 — 1-Click Cloud GPU Training Pipeline (RTX 4090 24GB / A100 80GB / H100)
# Usage:
#   bash scripts/run_cloud_v11.sh base70m      # ~70.8M Brain + 18M Dense MathNet (~4h on RTX 4090 ≈ $1.60!)
#   bash scripts/run_cloud_v11.sh frontier130m # ~135M Brain + 18M Dense MathNet (~7h on RTX 4090 / ~3h on A100!)
set -euo pipefail

PRESET="${1:-base70m}"
DATA_DIR="${DATA_DIR:-data_v11}"
OUT_DIR="${OUT_DIR:-runs/v11_${PRESET}}"

echo "=================================================================="
echo " NeuroSleep v11 Cloud Frontier Pipeline | preset=${PRESET}"
echo "=================================================================="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

pip install -q pyarrow tokenizers requests

# 0. Build 1.26B corpus directly on cloud fast network if data_v11/ is not already uploaded (~10-15 min on datacenter fiber!)
if [ ! -f "${DATA_DIR}/pretrain_train.bin" ]; then
    echo "[0/5] Building 410M base corpus..."
    python -m neurosleep.v11.data_pipeline_v11 --out "${DATA_DIR}" --cache "${DATA_DIR}_cache" --target-tokens 410000000 --wiki-tokens 95000000 --fineweb-tokens 275000000 --relational-sft 120000 --vocab-size 16384 --seed 11
    echo "[0/5] Expanding to 1.05B+ Italian tokens..."
    python -m neurosleep.v11.data_pipeline_v11 --expand --out "${DATA_DIR}" --cache "${DATA_DIR}_cache" --target-tokens 1050000000 --wiki-tokens 240000000 --relational-sft 250000 --seed 111
fi
if [ ! -f "${DATA_DIR}/pretrain_hq_anneal.bin" ]; then
    echo "[0/5] Enriching with Human Dialogues, Human STEM, Multi-Hop Cross-Fact & 200M High-IQ Anneal..."
    python -m neurosleep.v11.enrich_data_v11 --out "${DATA_DIR}" --cache "${DATA_DIR}_hq_cache" --anneal-tokens 200000000 --min-edu-score 5 --seed 333
fi

# 1. Stage 11.1-M: MathNet v11 (18M, 100% DENSE, 60 Unified AST/Symbolic Tasks) SFT + GRPO RL!
echo "[1/5] Stage 11.1-M: MathNet v11 SFT (60 tasks)..."
python -m neurosleep.v11.train_v11 --stage math --out "${OUT_DIR}" --steps 7000 --micro-batch 64 --lr 4.0e-4 --device cuda
echo "[2/5] Stage 11.1-M: MathNet v11 Online GRPO RL (60 tasks -> 95%+)..."
python -m neurosleep.v11.train_v11 --stage math-grpo --resume "${OUT_DIR}/mathnet_v11.pt" --out "${OUT_DIR}" --steps 1500 --lr 4.0e-5 --device cuda

# 2. Stage 11.1-B: RelationalBrain v11 Pretraining on FULL 1.25B tokens (WSD + 20% High-IQ Anneal!)
# Batch = 32 * 4 * 512 = 65,536 tok/step -> 19,000 steps = 1.245 BILLION tokens!
if [ "${PRESET}" = "frontier130m" ]; then
    MB=16; GA=8; STEPS=22000; LR=4.0e-4
else
    MB=32; GA=4; STEPS=19000; LR=5.0e-4
fi
echo "[3/5] Stage 11.1-B: RelationalBrain v11 (${PRESET}) Pretraining (${STEPS} steps = ~1.25B tokens)..."
python -m neurosleep.v11.train_v11 --stage pretrain --preset "${PRESET}" --data "${DATA_DIR}" --out "${OUT_DIR}" \
    --steps "${STEPS}" --seq-len 512 --micro-batch "${MB}" --grad-accum "${GA}" --lr "${LR}" \
    --save-every 1000 --eval-every 1000 --anneal-frac 0.20 --no-checkpoint --compile --device cuda

# 3. Stage 11.2-B: Coconut Latent Thinking + Relational Tool-Use + Human Dialogue/STEM SFT!
echo "[4/5] Stage 11.2-B: RelationalBrain v11 SFT (362k curated rows + Polarity Contrast)..."
python -m neurosleep.v11.train_v11 --stage sft --data "${DATA_DIR}" --resume "${OUT_DIR}/brain_v11_pretrain.pt" \
    --out "${OUT_DIR}" --steps 5000 --micro-batch 16 --grad-accum 4 --lr 1.5e-4 --device cuda

# 4. Stage 11.3-B: DPO Alignment (Negation Constraints, Entity Binding, Epistemic Honesty, Zero-Parrot!)
echo "[5/5] Stage 11.3-B: RelationalBrain v11 DPO..."
python -m neurosleep.v11.train_v11 --stage dpo --data "${DATA_DIR}" --resume "${OUT_DIR}/brain_v11.pt" \
    --out "${OUT_DIR}" --steps 1000 --micro-batch 8 --grad-accum 4 --lr 2.5e-5 --no-checkpoint --device cuda

# 5. Permanent Red-Teaming & Epistemic Calibration Benchmark!
python -m neurosleep.v11.eval_v11 --data "${DATA_DIR}" --brain "${OUT_DIR}/brain_v11_dpo.pt" \
    --math "${OUT_DIR}/mathnet_v11_grpo.pt" --out "${OUT_DIR}/eval_v11_report.json" --device cuda

echo "=================================================================="
echo " DONE! Download these 3 files to your laptop to chat locally:"
echo "   1) ${DATA_DIR}/tokenizer_v11.json"
echo "   2) ${OUT_DIR}/brain_v11_dpo.pt"
echo "   3) ${OUT_DIR}/mathnet_v11_grpo.pt"
echo "=================================================================="
