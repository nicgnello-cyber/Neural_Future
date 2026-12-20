# NeuroSleep v11-Pro — Guida Training su GPU Cloud (H100 / A100 / RTX 4090)

Senza il tetto dei 4 GB di VRAM in training, **`NeuroSleep v11-Pro`** libera tutte le sue capacità di frontiera (**Gated Delta-Rule / *Titans* Associative Memory**, **`seq_len = 2.048`**, **Multi-Turno vero**, **`vocab = 32.768` BPE**, **Causal Left-Overlap Chunk Encoder**, **`Local-Window Decoder W=32`**, **`3,9 MILIARDI` di token solo top-IQ + STEM bilingue impacchettati via *Relational Graph Packing* con ponti `<REL>`**, **`MathNetV11-Pro` 50,4M 100% denso 12 cifre + GRPO 60 task**, **SFT + DPO**) — e i due modelli insieme (`277,6M` parametri totali!) sono stati **misurati dal vivo sulla tua RTX 3050 4 GB a `1,17 GB` VRAM di picco in `BF16`**, girando istantaneamente in locale!

## Confronto Preset (`scripts/run_cloud_v11.sh <preset>`)

| Preset | Brain (`Token-Free Core`) | MathNet (`100% DENSE`) | Corpus & Contesto | GPU consigliata & tempo | Costo stimato | Inferenza locale RTX 3050 (BF16) |
|---|---|---|---|---|---|---|
| **`pro200m`** *(Top Assoluto!)* | **`227,2M`** (`W=768, 8 Core Rel, 8 Dec, 32k BPE`) | **`50,4M`** (`12 cifre, 60 task + GRPO`) | **`3,9B` top-IQ** (`seq=2048`) | **1× H100 80 GB** (~4–5h) o **1× A100 80 GB** (~8h) | **`~$9–12`** | **`1,17 GB` VRAM picco** *(misurato!)* |
| **`frontier130m`** | **`134,7M`** (`W=640, 6 Core Rel, 6 Dec, 32k BPE`) | **`17,5M`** (`10 cifre, 60 task + GRPO`) | **`2,2B` top-IQ** (`seq=1024`) | **1× RTX 4090 24 GB** (~9–10h) o **A100** (~4h) | **`~$4–5`** | **`~0,65 GB` VRAM** |
| **`base70m`** | **`70,7M`** (`W=512, 4 Core Rel, 6 Dec, 16k BPE`) | **`17,5M`** (`8 cifre, 60 task + GRPO`) | **`1,25B`** (`seq=512`) | **1× RTX 4090 24 GB** (~4h) | **`~$1,80`** | **`~0,40 GB` VRAM** |

## Come lanciarlo in 3 comandi sulla GPU noleggiata (es. RunPod / Vast.ai, PyTorch 2.2+ CUDA 12, 45 GB disco)

```bash
git clone https://github.com/nicgnello-cyber/Neural_Future.git
cd Neural_Future
# Lancia tutto end-to-end (download 3.9B su fibra datacenter ~25 min + MathNet 60-task GRPO + Brain WSD+Anneal + Multi-Turn SFT + DPO + eval_v11!):
bash scripts/run_cloud_v11.sh pro200m
```

## Per usarlo in locale sul tuo portatile alla fine
Scarica dal server cloud **solo questi 3 file** (`~560 MB` totali in BF16 / `~1,1 GB` FP32!):
1. `data_v11_pro/tokenizer_v11.json` → `NeuroSleep/data_v11/tokenizer_v11.json`
2. `runs/v11_pro200m/brain_v11_dpo.pt` → `NeuroSleep/runs/v11/brain_v11.pt`
3. `runs/v11_pro200m/mathnet_v11_grpo.pt` → `NeuroSleep/runs/v11/mathnet_v11.pt`

Poi doppio clic su **`Avvia_NeuroSleep_v11.cmd`** sul tuo portatile (`dialogo_v11.py` carica automaticamente i modelli in `BF16` su CUDA → `1,17 GB` VRAM)!
