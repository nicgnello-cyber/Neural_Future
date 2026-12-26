# Runpod Cloud Playbook — NeuroSleep v12-Frontier (`722,4M`, CPU/GPU Network-Volume Split + Triton DeltaNet)

> **Regola d'oro del risparmio cloud:** MAI costruire il corpus su una GPU da `$2,69/hr`!
> Con un **Runpod Network Volume (`100 GB`)** prepariamo l'intero corpus **`11,5B` + `1,8B` High-IQ Anneal = `13,3B` token** (`~22,8 tok/param` sul Brain `582,1M`, 9 pilastri completi: **`epfml/FineWeb2-HQ` IT + Wikipedia IT cappata + `FineMath-4plus` + Python-Edu AST-verificato interleaved** + annotazioni `spaCy`/`ast` `<PARSE>`) su un **Pod CPU economico (`~$0,15/hr`)**, lo spegniamo, e accendiamo la GPU **solo** quando i file sono già pronti su `/workspace`!

---

## Fase 1 — Pod CPU Economico (`~$0,15/hr`, 8–16 vCPU + Network Volume `100 GB` su `/workspace`)
```bash
cd /workspace
git clone https://github.com/nicgnello-cyber/Neural_Future.git
cd Neural_Future
PIP_BREAK_SYSTEM_PACKAGES=1 pip install -q tokenizers==0.21.4 datasets numpy spacy
python3 -m spacy download it_core_news_lg

# Costruisce corpus 11,5B train (20% <PARSE>) + 1,8B High-IQ Anneal (45% <PARSE>, 2 frasi variegate/doc + AST Python!)
# Interleaved: epfml/FineWeb2-HQ IT + Wikipedia IT cappata + FineMath-4plus + Python-Edu (AST) + Geo-Spaziale + Botta e Risposta OASST/Aya IT!
python3 -u -m neurosleep.v12.cloud_corpus_v12 \
  --out /workspace/data_v12 \
  --train-tokens 11500000000 \
  --anneal-tokens 1800000000 \
  --sft-rows 400000 \
  --dpo-pairs 12000 \
  --parse-ratio 0.20 \
  --anneal-parse-ratio 0.45
```
> Terminata la Fase 1, **termina il Pod CPU** (il Network Volume resta intatto con tutti i file su `/workspace/data_v12`!).

---

## Fase 2 — Pod GPU (1× RTX PRO 6000 Blackwell 96 GB o H100/H200, montando lo STESSO Network Volume!)
Su Linux CUDA con `triton` preinstallato in `runpod/pytorch`, `ChunkwiseDeltaNetMemoryV12` attiva automaticamente il **kernel Triton SRAM-resident (`triton_deltanet_v12.py`)** (`~3×` throughput rispetto al ciclo Python di `v11`!).

```bash
cd /workspace/Neural_Future
PIP_BREAK_SYSTEM_PACKAGES=1 pip install -q tokenizers==0.21.4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=true

# 1. MathNetV12-Pro (140,3M 100% DENSE — Muon+AdamW ibrido + vero --resume!)
python3 -u -m neurosleep.v12.train_v12 \
  --stage math --math-preset pro110m --optimizer muon --out /workspace/runs/v12 \
  --steps 24000 --micro-batch 64 --lr 3.0e-4

# 2. Brain v12-Frontier (582,1M + Callosum 9,2M — Muon+AdamW ibrido, val_ppl ogni 500 step, vero --resume!)
#    --steps 50000 @ 262.144 tok/step (micro-batch 32 x grad-accum 8 x seq-len 1024) = 13,11B token (9 pilastri incl. Python!)
#    (Con Muon converge ~25-35% più in fretta; per un run budget da ~7B token usa --steps 27000)
python3 -u -m neurosleep.v12.train_v12 \
  --stage pretrain --preset frontier480m --optimizer muon --eval-every 500 \
  --data /workspace/data_v12 --out /workspace/runs/v12 \
  --steps 50000 --seq-len 1024 --micro-batch 32 --grad-accum 8 --lr 3.0e-4 --no-checkpoint

# 3. Stratified SFT (68% Italiano Naturale/Botta-e-Risposta/Multi-Turno/7 Pilastri vs 32% Tool Unificati)
python3 -u -m neurosleep.v12.train_v12 \
  --stage sft --preset frontier480m \
  --data /workspace/data_v12 --out /workspace/runs/v12 \
  --resume /workspace/runs/v12/brain_v12_pretrain.pt \
  --steps 8000 --micro-batch 8 --grad-accum 4 --lr 1.2e-4 --no-checkpoint

# 4. Joint Dual-Hemisphere Callosum Fine-Tuning (MathNetV12 vivo nel loop!)
python3 -u -m neurosleep.v12.train_v12 \
  --stage joint-callosum --preset frontier480m \
  --data /workspace/data_v12 --out /workspace/runs/v12 \
  --resume /workspace/runs/v12/brain_v12.pt \
  --math-ckpt /workspace/runs/v12/mathnet_v12.pt \
  --steps 1500 --micro-batch 8 --lr 6.0e-5

# 5. Short Tool-Protected DPO (300 step, >= 45% coppie <TOOL>!)
python3 -u -m neurosleep.v12.train_v12 \
  --stage dpo --preset frontier480m \
  --data /workspace/data_v12 --out /workspace/runs/v12 \
  --resume /workspace/runs/v12/brain_v12_callosum.pt \
  --steps 300 --micro-batch 4 --grad-accum 8 --lr 4.0e-5

# 6. Eval Permanente (Anti-Pappagallo + Algebra + Prove + Biologia/Chimica/Storia/Geografia/Filosofia/Grammatica)
python3 -u -m neurosleep.v12.eval_v12 \
  --data /workspace/data_v12 \
  --brain /workspace/runs/v12/brain_v12_dpo.pt \
  --math /workspace/runs/v12/mathnet_v12.pt \
  --out /workspace/runs/v12/eval_v12_report.json
```

---

## Fase 3 — Scaricamento & Inferenza Locale su RTX 3050 4 GB (`1,49 GB` picco BF16!)
Scarica in locale `tokenizer_v12.json`, `brain_v12_dpo.pt` (e confronta con `brain_v12_callosum.pt`), `mathnet_v12.pt` e avvia **`Avvia_NeuroSleep_v12.cmd`**!
