# NeuroSleep v11 — Guida Rapida Training su GPU Cloud (RTX 4090 / A100 / H100)

Se vuoi addestrare **`NeuroSleep v11`** su tutti i **`1,26 MILIARDI` di token** (`1,05B` base + `200M` High-IQ Anneal) + **`MathNet v11` 60-task GRPO** + **SFT (`362.942` righe)** + **DPO** senza aspettare giorni sul portatile, noleggiare una GPU cloud (es. **RunPod**, **Vast.ai** o **Lambda**) con immagine `PyTorch 2.2+ CUDA 12` ti permette di fare **tutto in ~4–6 ore con ~$2–4** — e poi far girare il modello finale **in locale sulla tua RTX 3050 4 GB**!

## Confronto Preset (`--preset`)

| Preset | Parametri Brain | + MathNet v11 | Tempo stimato su RTX 4090 (24 GB) | Costo stimato (`~$0.40/h`) | Inferenza locale su RTX 3050 4 GB |
|---|---|---|---|---|---|
| **`local35m`** | `~35M` | `+18M` (`53M` tot) | Ideale per training locale RTX 3050 (`~300–400M` tok/notte) | `$0` (locale) | `< 0,25 GB` VRAM (istantaneo) |
| **`base70m`** *(consigliato 4090)* | `~70,8M` | `+18M` (`89M` tot) | **~3,5–4,5 ore** per `1,25B` token + Math GRPO + SFT + DPO | **`~$1,60–$2,00`** | `< 0,35 GB` VRAM (istantaneo) |
| **`frontier130m`** *(massima frontiera)* | `124,4M` | `+18M` (`142,4M` tot) | **~5,5–6,5 ore** su RTX 4090 (o **~2,5–3 ore** su A100 80 GB) | **`~$2,50–$3,80`** | `< 0,50 GB` VRAM (istantaneo) |

## Come lanciarlo in 3 comandi sulla GPU noleggiata

```bash
git clone https://github.com/nicgnello-cyber/Neural_Future.git
cd Neural_Future
# Lancia l'intera pipeline (download 1.26B in fibra datacenter ~12 min + MathNet 60-task GRPO + Brain 1.25B WSD+Anneal + SFT + DPO + eval_v11!):
bash scripts/run_cloud_v11.sh base70m
# (oppure per la versione massima da 135M parametri:)
bash scripts/run_cloud_v11.sh frontier130m
```

## Alla fine del training (per usarlo in locale sul tuo PC)
Scarica dal server cloud **solo questi 3 file** (`~180–310 MB` totali!) e mettili in `NeuroSleep/`:
1. `data_v11/tokenizer_v11.json` (se già non l'hai uguale in locale)
2. `runs/v11_<preset>/brain_v11_dpo.pt` → copialo in `NeuroSleep/runs/v11/brain_v11.pt`
3. `runs/v11_<preset>/mathnet_v11_grpo.pt` → copialo in `NeuroSleep/runs/v11/mathnet_v11.pt`

Poi fai doppio clic su **`Avvia_NeuroSleep_v11.cmd`** sul tuo portatile e ci parli in locale con la tua RTX 3050!
