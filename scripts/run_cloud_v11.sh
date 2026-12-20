#!/usr/bin/env bash
# NeuroSleep v11-Pro — 1-Click Cloud GPU Frontier Pipeline (H100 80GB / A100 80GB / RTX 4090 24GB)
# Usage:
#   bash scripts/run_cloud_v11.sh pro200m       # ULTIMATE: 227.2M Brain (32k BPE, seq=2048, 3.9B top-IQ) + 50.4M Dense MathNet (12d) -> A100/H100!
#   bash scripts/run_cloud_v11.sh frontier130m  # 134.7M Brain (32k BPE, seq=1024, 2.2B top-IQ) + 17.5M Dense MathNet -> RTX 4090!
#   bash scripts/run_cloud_v11.sh base70m       # 70.7M Brain (16k BPE, seq=512, 1.25B) + 17.5M Dense MathNet -> RTX 4090 (~4h)!
set -euo pipefail

PRESET="${1:-pro200m}"
OUT_DIR="${OUT_DIR:-runs/v11_${PRESET}}"

echo "========================================================================="
echo " NeuroSleep v11-Pro Cloud Frontier Pipeline | preset=${PRESET}"
echo "========================================================================="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

pip install -q pyarrow tokenizers requests

if [ "${PRESET}" = "pro200m" ]; then
    DATA_DIR="${DATA_DIR:-data_v11_pro}"
    MATH_PRESET="pro40m"; MAX_D=12; MATH_STEPS=9000; MATH_BS=64
    SEQ=2048; MB=16; GA=8; STEPS=15000; LR=3.5e-4; CKPT_FLAG="--no-checkpoint"  # 16*8*2048 = 262k tok/step -> 15k steps = 3.93B tokens!
    if [ ! -f "${DATA_DIR}/pretrain_train.bin" ]; then
        echo "[0/5] Building 3.9B Top-Quality Italian + Bilingual STEM Corpus (32,768 BPE)..."
        python -m neurosleep.v11.cloud_corpus_v11 --out "${DATA_DIR}" --cache "${DATA_DIR}_cache" \
            --target-tokens 3500000000 --anneal-tokens 400000000 --bilingual-tokens 350000000 \
            --relational-sft 400000 --vocab-size 32768 --seed 1100
    fi
elif [ "${PRESET}" = "frontier130m" ]; then
    DATA_DIR="${DATA_DIR:-data_v11_pro}"
    MATH_PRESET="base18m"; MAX_D=10; MATH_STEPS=7500; MATH_BS=64
    SEQ=1024; MB=16; GA=8; STEPS=17000; LR=4.0e-4; CKPT_FLAG=""  # 16*8*1024 = 131k tok/step -> 17k steps = 2.23B tokens!
    if [ ! -f "${DATA_DIR}/pretrain_train.bin" ]; then
        echo "[0/5] Building 2.2B Top-Quality Corpus (32,768 BPE)..."
        python -m neurosleep.v11.cloud_corpus_v11 --out "${DATA_DIR}" --cache "${DATA_DIR}_cache" \
            --target-tokens 2000000000 --anneal-tokens 300000000 --bilingual-tokens 200000000 \
            --relational-sft 300000 --vocab-size 32768 --seed 1100
    fi
else
    DATA_DIR="${DATA_DIR:-data_v11}"
    MATH_PRESET="base18m"; MAX_D=8; MATH_STEPS=6500; MATH_BS=64
    SEQ=512; MB=32; GA=4; STEPS=19000; LR=5.0e-4; CKPT_FLAG="--no-checkpoint"  # 32*4*512 = 65k tok/step -> 19k steps = 1.25B tokens!
    if [ ! -f "${DATA_DIR}/pretrain_train.bin" ]; then
        python -m neurosleep.v11.data_pipeline_v11 --out "${DATA_DIR}" --cache "${DATA_DIR}_cache" --target-tokens 410000000 --wiki-tokens 95000000 --fineweb-tokens 275000000 --relational-sft 120000 --vocab-size 16384 --seed 11
        python -m neurosleep.v11.data_pipeline_v11 --expand --out "${DATA_DIR}" --cache "${DATA_DIR}_cache" --target-tokens 1050000000 --wiki-tokens 240000000 --relational-sft 250000 --seed 111
        python -m neurosleep.v11.enrich_data_v11 --out "${DATA_DIR}" --cache "${DATA_DIR}_hq_cache" --anneal-tokens 200000000 --min-edu-score 5 --seed 333
    fi
fi

echo "[1/5] Stage 11.1-M: MathNet v11 (${MATH_PRESET}, 60 tasks, max_digits=${MAX_D}) SFT..."
python -m neurosleep.v11.train_v11 --stage math --math-preset "${MATH_PRESET}" --max-digits "${MAX_D}" \
    --out "${OUT_DIR}" --steps "${MATH_STEPS}" --micro-batch "${MATH_BS}" --lr 3.5e-4 --device cuda

echo "[2/5] Stage 11.1-M: MathNet v11 Online GRPO RL (60 tasks -> 95-97%+)..."
python -m neurosleep.v11.train_v11 --stage math-grpo --max-digits "${MAX_D}" \
    --resume "${OUT_DIR}/mathnet_v11.pt" --out "${OUT_DIR}" --steps 1500 --lr 3.5e-5 --device cuda

echo "[3/5] Stage 11.1-B: RelationalBrain v11 (${PRESET}, seq=${SEQ}, Gated DeltaNet + WSD + High-IQ Anneal)..."
python -m neurosleep.v11.train_v11 --stage pretrain --preset "${PRESET}" --data "${DATA_DIR}" --out "${OUT_DIR}" \
    --steps "${STEPS}" --seq-len "${SEQ}" --micro-batch "${MB}" --grad-accum "${GA}" --lr "${LR}" \
    --save-every 1000 --eval-every 1000 --anneal-frac 0.20 ${CKPT_FLAG} --compile --device cuda

echo "[4/5] Stage 11.2-B: Multi-Turn Coconut Latent Thinking + Tool-Use + Human Dialogue/STEM SFT..."
python -m neurosleep.v11.train_v11 --stage sft --data "${DATA_DIR}" --resume "${OUT_DIR}/brain_v11_pretrain.pt" \
    --out "${OUT_DIR}" --steps 6000 --micro-batch 12 --grad-accum 4 --lr 1.2e-4 --device cuda

echo "[5/5] Stage 11.3-B: DPO Alignment (Negation, Entity-Binding, Epistemic Honesty, Anti-Parrot)..."
python -m neurosleep.v11.train_v11 --stage dpo --data "${DATA_DIR}" --resume "${OUT_DIR}/brain_v11.pt" \
    --out "${OUT_DIR}" --steps 1200 --micro-batch 6 --grad-accum 4 --lr 2.0e-5 ${CKPT_FLAG} --device cuda

python -m neurosleep.v11.eval_v11 --data "${DATA_DIR}" --brain "${OUT_DIR}/brain_v11_dpo.pt" \
    --math "${OUT_DIR}/mathnet_v11_grpo.pt" --out "${OUT_DIR}/eval_v11_report.json" --device cuda

echo "========================================================================="
echo " DONE! Download these 3 files to your laptop (1.17 GB VRAM peak in BF16!):"
echo "   1) ${DATA_DIR}/tokenizer_v11.json"
echo "   2) ${OUT_DIR}/brain_v11_dpo.pt"
echo "   3) ${OUT_DIR}/mathnet_v11_grpo.pt"
echo "========================================================================="
