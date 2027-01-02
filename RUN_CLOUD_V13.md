# Runpod Cloud Playbook — NeuroSleep v13-Max (`~1.65B` Fine-Grained MoE / `~632M` Active + MTP-2 + Value Residual + Safe Python/SymPy Sandbox)

> **Perché `v13-Max` è il massimo che si possa addestrare e far girare su RTX 3050 4 GB:**
> - **Fine-Grained MoE (`max1700m_moe`, DeepSeek-V3 / Qwen3-MoE style):** `1` Shared Expert + `8` Routed Experts (`Top-2`) con **Aux-Loss-Free Dynamic Bias Balancing** -> **`~1,65B` parametri di memoria/conoscenza** al costo computazionale di un modello denso da **`~632M`**!
> - **Multi-Token Prediction (`MTP-2`) + Value Residual (`ResFormer`):** testa `t+2` attiva SOLO in pretraining (`0` VRAM in inferenza!) + residui dei `Value` dallo strato 0 per perplessità più bassa e fedeltà al prompt.
> - **Pure-PyTorch Weight-Only `INT8` automatico:** in locale su **RTX 3050 4 GB** il modello completo da `~1,65B` gira comodamente sotto i **`~2,0 GB` di VRAM** (con zero librerie esterne!).
> - **Corpus `20,5B` token + `500k` SFT ricchissimo + Motore Statistico di Qualità:**
>   - `50%` Italiano pulito (`FineWeb2-HQ` + Wiki cappata) + `12%` **`Cosmopedia-v2`** + `22%` Python+SymPy + `16%` FineMath+InfiWebMath, filtrati in streaming da **Goldilocks Shannon Entropy**, **MinHash LSH** (elimina quasi-duplicati web) e **DSIR Importance Resampling** (`log p_gold / p_bg`).
>   - SFT con **`OASST1/2 IT`, `Aya IT`, `openai/MMMLU (IT_IT)`, `alpaca-gpt4-italian`, `evol-instruct-italian`, `alpaca-cleaned-italian`** + TIR, C.E., Self-Doubt e Synergy!
> - **Statistica dentro Training & Inferenza:** **Selective Token Weighting** (`--selective-ratio 0.75`, stile RHO-1/Goldilocks), **CPU-offloaded Weight EMA** (`--ema-decay 0.995`, zero VRAM extra!), **Split Conformal Epistemic Calibration** (garanzia statistica su `<ABSTAIN>`) e **Bayesian Self-Consistency** in `Pensa di più`!
> - **Full-Suite GRPO RL (18 famiglie verificabili):** include **esecuzione live di unit test `assert` Python nella sandbox** oltre a matematica, C.E., conversioni di unità (`km/h -> m/s`), puzzle logici e trappole!

---

## Fase 1 — Pod CPU Economico (`~$0,15/hr`, 8–16 vCPU + Network Volume `120 GB` su `/workspace`)
```bash
cd /workspace
git clone https://github.com/nicgnello-cyber/Neural_Future.git
cd Neural_Future
PIP_BREAK_SYSTEM_PACKAGES=1 pip install -q tokenizers==0.21.4 datasets numpy spacy sympy
python3 -m spacy download it_core_news_lg

# Costruisce corpus 18,0B train (5% <PARSE>) + 2,5B High-IQ Anneal (10% <PARSE>) = 20,5B + 500k SFT + 12k DPO!
# Mix v13-Max: 50% Italiano pulito / 12% Cosmopedia-v2 / 22% Python+SymPy / 16% FineMath+InfiWebMath!
python3 -u -m neurosleep.v13.cloud_corpus_v13 \
  --out /workspace/data_v13 \
  --train-tokens 18000000000 \
  --anneal-tokens 2500000000 \
  --sft-rows 500000 \
  --dpo-pairs 12000 \
  --parse-ratio 0.05 \
  --anneal-parse-ratio 0.10
```
> Terminata la Fase 1, **termina il Pod CPU** (il Network Volume mantiene tutti i `~41 GB` pronti su `/workspace/data_v13`).

---

## Fase 2 — Pod GPU (1× RTX PRO 6000 Blackwell 96 GB o H100 SXM, montando lo STESSO Network Volume!)
Grazie a MoE `~632M` attivi + FlashAttention/SDPA puro + `Muon + AdamW` ibrido + `MTP-2` + `--compile`:
- **Run Budget Bilanciato (`~10,5B` token, `--steps 40000`):** `~$60 – $85` totali.
- **Run Full `20,5B` token (`--steps 78000`):** `~$115 – $160` totali (massima resa di `max1700m_moe`).
- *(Se preferisci il modello denso da `733M` senza MoE, sostituisci `--preset max1700m_moe` con `--preset frontier720m`!)*

```bash
cd /workspace/Neural_Future
PIP_BREAK_SYSTEM_PACKAGES=1 pip install -q tokenizers==0.21.4 sympy
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=true

# 1. Pretrain Causal MoE LLM (~1.63B totali / ~634M attivi, MTP-2, Value Residual, Selective Token Loss 0.75, Weight EMA, Muon+AdamW, --fast-causal --compile!)
#    --steps 78000 = 20,4B token (full) | --steps 40000 = 10,5B token (budget)
python3 -u -m neurosleep.v13.train_v13 \
  --stage pretrain --preset max1700m_moe --optimizer muon --eval-every 500 \
  --selective-ratio 0.75 --ema-decay 0.995 --fast-causal --compile \
  --data /workspace/data_v13 --out /workspace/runs/v13 \
  --steps 78000 --seq-len 2048 --micro-batch 16 --grad-accum 8 --lr 3.0e-4 --no-checkpoint

# 2. Stratified SFT (500k: Rich Italian OASST/Aya/MMMLU/Evol-Instruct + TIR + C.E. + Self-Doubt + Synergy + Python!)
python3 -u -m neurosleep.v13.train_v13 \
  --stage sft --preset max1700m_moe --eval-every 500 --compile \
  --data /workspace/data_v13 --out /workspace/runs/v13 \
  --resume /workspace/runs/v13/llm_v13_pretrain.pt \
  --steps 10000 --micro-batch 8 --grad-accum 4 --lr 8.0e-5 --no-checkpoint

# 3. Full-Suite Verified GRPO RL (18 famiglie incl. LIVE Python `assert` unit tests + C.E. + unità fisiche + Zebra!)
python3 -u -m neurosleep.v13.train_v13 \
  --stage grpo --preset max1700m_moe \
  --data /workspace/data_v13 --out /workspace/runs/v13 \
  --resume /workspace/runs/v13/llm_v13_sft_best.pt \
  --steps 400 --group-size 4 --grpo-max-new 768 --lr 1.5e-5

# 4. Short Python-Tool & Self-Doubt Protected DPO (300 step, >= 50% coppie <PYTHON>!)
python3 -u -m neurosleep.v13.train_v13 \
  --stage dpo --preset max1700m_moe \
  --data /workspace/data_v13 --out /workspace/runs/v13 \
  --resume /workspace/runs/v13/llm_v13_grpo.pt \
  --steps 300 --micro-batch 4 --grad-accum 4 --lr 2.5e-5

# 5. Confronto Permanente SFT vs GRPO vs DPO (incl. `python_code_pass_rate` + `tir_acc` + `self_doubt_pushback_acc`!)
python3 -u -m neurosleep.v13.eval_v13 --data /workspace/data_v13 --ckpt /workspace/runs/v13/llm_v13_sft_best.pt --out /workspace/runs/v13/eval_sft.json
python3 -u -m neurosleep.v13.eval_v13 --data /workspace/data_v13 --ckpt /workspace/runs/v13/llm_v13_grpo.pt --out /workspace/runs/v13/eval_grpo.json
python3 -u -m neurosleep.v13.eval_v13 --data /workspace/data_v13 --ckpt /workspace/runs/v13/llm_v13_dpo.pt --out /workspace/runs/v13/eval_dpo.json
```

---

## Fase 3 — Inferenza Locale su RTX 3050 4 GB (`~1,8 GB` picco in `INT8` automatico!)
Scarica in locale `tokenizer_v13.json` e il checkpoint vincente (`llm_v13_dpo.pt` o `llm_v13_grpo.pt`), poi fai doppio clic su **`Avvia_NeuroSleep_v13.cmd`**!
La quantizzazione `INT8` pura PyTorch si attiva **automaticamente** su GPU `<= 6,5 GB` per modelli `> 1B`, lasciando `~2 GB` liberi sulla tua RTX 3050 4 GB!
