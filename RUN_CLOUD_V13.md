# Runpod Cloud Playbook — NeuroSleep v13-TIR (`~730M` Unified LLM + Safe Python/SymPy Sandbox)

> **Perché `v13-TIR` è ~2,5× più veloce ed economico di `v12`:**
> - Un **unico modello** Transformer moderno (`GQA + RoPE + QK-Norm + SwiGLU + FlashAttention/SDPA`, tutte le dimensioni multiple di `128`) -> **niente `MathNet`, niente `Callosum`, niente `DeltaNet`**, solo **3 stage puliti** (`pretrain -> sft -> dpo`)!
> - **Ragionamento matematico concettuale** (dimostrazioni, controesempi, `IMPROVABLE`, `Alien-Axiom`) dentro il modello, e **calcolo/algebra/disequazioni/radici/derivate/integrali/matrici/conteggi esatti al 100%** delegati a **`<PYTHON>...</PYTHON>`** nella nostra sandbox SymPy sicura!
> - Tutti i **9 pilastri** + `13,3B` token (`epfml/FineWeb2-HQ` IT + Wikipedia IT cappata + `FineMath-4plus` + `Python-Edu` AST + `<PARSE>` + ponti `<REL>` + logica + RAG) invariati e potenziati!

---

## Fase 1 — Pod CPU Economico (`~$0,15/hr`, 8–16 vCPU + Network Volume `100 GB` su `/workspace`)
```bash
cd /workspace
git clone https://github.com/nicgnello-cyber/Neural_Future.git
cd Neural_Future
PIP_BREAK_SYSTEM_PACKAGES=1 pip install -q tokenizers==0.21.4 datasets numpy spacy sympy
python3 -m spacy download it_core_news_lg

# Costruisce corpus Chinchilla-esatto 12,5B train (5% <PARSE>) + 2,0B High-IQ Anneal (10% <PARSE>) = 14,5B + 450k SFT TIR/Synergy + 12k DPO!
# Mix ottimizzato v13-TIR: 60% Italiano pulito (FineWeb2-HQ + Wiki cappata) / 22% Python+SymPy / 18% FineMath+InfiWebMath!
python3 -u -m neurosleep.v13.cloud_corpus_v13 \
  --out /workspace/data_v13 \
  --train-tokens 12500000000 \
  --anneal-tokens 2000000000 \
  --sft-rows 450000 \
  --dpo-pairs 12000 \
  --parse-ratio 0.05 \
  --anneal-parse-ratio 0.10
```
> Terminata la Fase 1, **termina il Pod CPU** (il Network Volume mantiene tutti i `~28 GB` pronti su `/workspace/data_v13`).

---

## Fase 2 — Pod GPU (1× RTX PRO 6000 Blackwell 96 GB o H100 SXM, montando lo STESSO Network Volume!)
Grazie a FlashAttention/SDPA puro + `Muon + AdamW` ibrido + `head_dim=128`:
- **Throughput atteso (`730M` BF16):** `~350M – 500M` token/ora (`~$4–$6` per ogni miliardo di token su `RTX PRO 6000` / `H100`!).
- **Costo stimato totale (`13,3B` epoca piena + SFT + DPO):** **`~$65 – $95`** (oppure **`~$40 – $55`** per un run bilanciato da **`~7B` token**, `--steps 27000`!).

```bash
cd /workspace/Neural_Future
PIP_BREAK_SYSTEM_PACKAGES=1 pip install -q tokenizers==0.21.4 sympy
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=true

# 1. Pretrain Causal LLM (~732,9M, seq-len 2048, 262.144 tok/step, Muon+AdamW, --compile + --fast-causal FlashAttention-2!)
#    --steps 55000 = 14,42B token (epoca piena 20x Chinchilla!) | --steps 27000 = ~7,1B token (budget ~$35-50 con --compile!)
python3 -u -m neurosleep.v13.train_v13 \
  --stage pretrain --preset frontier720m --optimizer muon --eval-every 500 --fast-causal --compile \
  --data /workspace/data_v13 --out /workspace/runs/v13 \
  --steps 55000 --seq-len 2048 --micro-batch 16 --grad-accum 8 --lr 3.0e-4 --no-checkpoint

# 2. Stratified SFT (400k: TIR + C.E. + Self-Doubt + Multi-Turn Math/Python + Prove + Logica + RAG + val_loss + sft_best.pt!)
python3 -u -m neurosleep.v13.train_v13 \
  --stage sft --preset frontier720m --eval-every 500 --compile \
  --data /workspace/data_v13 --out /workspace/runs/v13 \
  --resume /workspace/runs/v13/llm_v13_pretrain.pt \
  --steps 8000 --micro-batch 8 --grad-accum 4 --lr 1.0e-4 --no-checkpoint

# 3. Verified GRPO RL (DeepSeek-R1 style — libero di pensare quanto serve, premiato dalla sandbox SymPy/Python!)
python3 -u -m neurosleep.v13.train_v13 \
  --stage grpo --preset frontier720m \
  --data /workspace/data_v13 --out /workspace/runs/v13 \
  --resume /workspace/runs/v13/llm_v13_sft_best.pt \
  --steps 300 --group-size 4 --grpo-max-new 768 --lr 1.5e-5

# 4. Short Python-Tool & Self-Doubt Protected DPO (300 step, >= 50% coppie <PYTHON>!)
python3 -u -m neurosleep.v13.train_v13 \
  --stage dpo --preset frontier720m \
  --data /workspace/data_v13 --out /workspace/runs/v13 \
  --resume /workspace/runs/v13/llm_v13_grpo.pt \
  --steps 300 --micro-batch 4 --grad-accum 4 --lr 3.0e-5

# 5. Confronto Permanente SFT vs GRPO vs DPO (scegli sempre il checkpoint migliore!)
python3 -u -m neurosleep.v13.eval_v13 --data /workspace/data_v13 --ckpt /workspace/runs/v13/llm_v13_sft_best.pt --out /workspace/runs/v13/eval_sft.json
python3 -u -m neurosleep.v13.eval_v13 --data /workspace/data_v13 --ckpt /workspace/runs/v13/llm_v13_grpo.pt --out /workspace/runs/v13/eval_grpo.json
python3 -u -m neurosleep.v13.eval_v13 --data /workspace/data_v13 --ckpt /workspace/runs/v13/llm_v13_dpo.pt --out /workspace/runs/v13/eval_dpo.json
```

---

## Fase 3 — Inferenza Locale su RTX 3050 4 GB (`~1,5 GB` picco BF16!)
Scarica in locale `tokenizer_v13.json` e `llm_v13_dpo.pt` (e confronta con `llm_v13_sft.pt`), poi fai doppio clic su **`Avvia_NeuroSleep_v13.cmd`**!
