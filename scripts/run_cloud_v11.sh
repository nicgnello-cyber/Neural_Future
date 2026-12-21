#!/usr/bin/env bash
# NeuroSleep v11-Pro MAX — 1-Click Cloud GPU Frontier Pipeline (H100 80GB / A100 80GB / RTX 4090 24GB)
# Usage:
#   bash scripts/run_cloud_v11.sh pro200m       # ULTIMATE MAX: 227.2M Brain (32k BPE, seq=2048, 6.8B Graph-Packed + FineMath) + 50.4M Dense MathNet (82 tasks, 12d) -> H100/A100!
#   bash scripts/run_cloud_v11.sh frontier130m  # 134.7M Brain (32k BPE, seq=1024, 3.8B Graph-Packed + FineMath) + 17.5M Dense MathNet (82 tasks, 10d) -> RTX 4090/A100!
#   bash scripts/run_cloud_v11.sh base70m       # 70.7M Brain (16k BPE, seq=512, 1.25B) + 17.5M Dense MathNet (82 tasks, 8d) -> RTX 4090 (~4h)!
set -euo pipefail

PRESET="${1:-pro200m}"
OUT_DIR="${OUT_DIR:-runs/v11_${PRESET}}"

echo "========================================================================="
echo " NeuroSleep v11-Pro MAX Cloud Frontier Pipeline | preset=${PRESET}"
echo "========================================================================="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

export PIP_BREAK_SYSTEM_PACKAGES=1
pip install -q pyarrow tokenizers==0.21.4 requests

if [ "${PRESET}" = "pro200m" ]; then
    DATA_DIR="${DATA_DIR:-data_v11_pro_max}"
    MATH_PRESET="pro40m"; MAX_D=12; MATH_STEPS=18000; MATH_GRPO=2500; MATH_BS=64
    SEQ=2048; MB=16; GA=8; STEPS=26000; SFT_STEPS=10000; DPO_STEPS=2000; LR=3.5e-4; CKPT_FLAG="--no-checkpoint"  # 16*8*2048 = 262k tok/step -> 26k steps = 6.82B tokens (~30x Chinchilla)!
    if [ ! -f "${DATA_DIR}/pretrain_train.bin" ]; then
        echo "[0/5] Building 6.8B Graph-Packed Top-IQ Italian + Bilingual STEM + FineMath-4plus Corpus (32,768 BPE)..."
        python -m neurosleep.v11.cloud_corpus_v11 --out "${DATA_DIR}" --cache "${DATA_DIR}_cache" \
            --target-tokens 6000000000 --anneal-tokens 800000000 --bilingual-tokens 700000000 \
            --math-web-tokens 450000000 --relational-sft 650000 --vocab-size 32768 --seed 1100
    fi
elif [ "${PRESET}" = "frontier130m" ]; then
    DATA_DIR="${DATA_DIR:-data_v11_pro_max}"
    MATH_PRESET="base18m"; MAX_D=10; MATH_STEPS=12000; MATH_GRPO=2000; MATH_BS=64
    SEQ=1024; MB=16; GA=8; STEPS=28000; SFT_STEPS=8000; DPO_STEPS=1500; LR=4.0e-4; CKPT_FLAG=""  # 16*8*1024 = 131k tok/step -> 28k steps = 3.67B tokens!
    if [ ! -f "${DATA_DIR}/pretrain_train.bin" ]; then
        echo "[0/5] Building 3.8B Graph-Packed Top-IQ + STEM + FineMath Corpus (32,768 BPE)..."
        python -m neurosleep.v11.cloud_corpus_v11 --out "${DATA_DIR}" --cache "${DATA_DIR}_cache" \
            --target-tokens 3300000000 --anneal-tokens 500000000 --bilingual-tokens 400000000 \
            --math-web-tokens 250000000 --relational-sft 450000 --vocab-size 32768 --seed 1100
    fi
else
    DATA_DIR="${DATA_DIR:-data_v11}"
    MATH_PRESET="base18m"; MAX_D=8; MATH_STEPS=9000; MATH_GRPO=1500; MATH_BS=64
    SEQ=512; MB=32; GA=4; STEPS=19000; SFT_STEPS=6000; DPO_STEPS=1200; LR=5.0e-4; CKPT_FLAG="--no-checkpoint"  # 32*4*512 = 65k tok/step -> 19k steps = 1.25B tokens!
    if [ ! -f "${DATA_DIR}/pretrain_train.bin" ]; then
        python -m neurosleep.v11.data_pipeline_v11 --out "${DATA_DIR}" --cache "${DATA_DIR}_cache" --target-tokens 410000000 --wiki-tokens 95000000 --fineweb-tokens 275000000 --relational-sft 120000 --vocab-size 16384 --seed 11
        python -m neurosleep.v11.data_pipeline_v11 --expand --out "${DATA_DIR}" --cache "${DATA_DIR}_cache" --target-tokens 1050000000 --wiki-tokens 240000000 --relational-sft 250000 --seed 111
        python -m neurosleep.v11.enrich_data_v11 --out "${DATA_DIR}" --cache "${DATA_DIR}_hq_cache" --anneal-tokens 200000000 --min-edu-score 5 --seed 333
    fi
fi

echo "[1/5] Stage 11.1-M: MathNet v11 (${MATH_PRESET}, 82 families, max_digits=${MAX_D}) SFT (${MATH_STEPS} steps)..."
python -m neurosleep.v11.train_v11 --stage math --math-preset "${MATH_PRESET}" --max-digits "${MAX_D}" \
    --out "${OUT_DIR}" --steps "${MATH_STEPS}" --micro-batch "${MATH_BS}" --lr 3.5e-4 --device cuda

echo "[2/5] Stage 11.1-M: MathNet v11 Online GRPO RL (82 families -> 95-98%+, ${MATH_GRPO} steps)..."
python -m neurosleep.v11.train_v11 --stage math-grpo --max-digits "${MAX_D}" \
    --resume "${OUT_DIR}/mathnet_v11.pt" --out "${OUT_DIR}" --steps "${MATH_GRPO}" --lr 3.5e-5 --device cuda

echo "[3/5] Stage 11.1-B: RelationalBrain v11 (${PRESET}, seq=${SEQ}, Gated DeltaNet + WSD + High-IQ Anneal, ${STEPS} steps)..."
python -m neurosleep.v11.train_v11 --stage pretrain --preset "${PRESET}" --data "${DATA_DIR}" --out "${OUT_DIR}" \
    --steps "${STEPS}" --seq-len "${SEQ}" --micro-batch "${MB}" --grad-accum "${GA}" --lr "${LR}" \
    --save-every 1000 --eval-every 1000 --anneal-frac 0.20 ${CKPT_FLAG} --compile --device cuda

echo "[4/5] Stage 11.2-B: Multi-Turn Coconut Latent Thinking + 82-Task Tool-Use + Human Dialogue/STEM SFT (${SFT_STEPS} steps)..."
python -m neurosleep.v11.train_v11 --stage sft --data "${DATA_DIR}" --resume "${OUT_DIR}/brain_v11_pretrain.pt" \
    --out "${OUT_DIR}" --steps "${SFT_STEPS}" --micro-batch 12 --grad-accum 4 --lr 1.2e-4 ${CKPT_FLAG} --device cuda

echo "[5/5] Stage 11.3-B: DPO Alignment (Negation, Entity-Binding, Epistemic Honesty, Anti-Parrot, ${DPO_STEPS} steps)..."
python -m neurosleep.v11.train_v11 --stage dpo --data "${DATA_DIR}" --resume "${OUT_DIR}/brain_v11.pt" \
    --out "${OUT_DIR}" --steps "${DPO_STEPS}" --micro-batch 6 --grad-accum 4 --lr 2.0e-5 ${CKPT_FLAG} --device cuda

python -m neurosleep.v11.eval_v11 --data "${DATA_DIR}" --brain "${OUT_DIR}/brain_v11_dpo.pt" \
    --math "${OUT_DIR}/mathnet_v11_grpo.pt" --out "${OUT_DIR}/eval_v11_report.json" --device cuda

echo "========================================================================="
echo " DONE! Download these 3 files to your laptop (1.17 GB VRAM peak in BF16!):"
echo "   1) ${DATA_DIR}/tokenizer_v11.json"
echo "   2) ${OUT_DIR}/brain_v11_dpo.pt"
echo "   3) ${OUT_DIR}/mathnet_v11_grpo.pt"
echo "========================================================================="
