# NeuroSleep

Insegnare a una rete neurale piccola (`1,91M`–`8,05M` parametri), **non pre-allenata** e **completamente generica**, a **capire davvero matematica, decimali, frazioni (`+-*/`), algebra generalizzata (equazioni in qualunque forma con radici negative e frazionarie, precedenza implicita PEMDAS, disequazioni 1/2 lati, sistemi 2×2 generali `b1 ≠ b2`), insiemistica, logica proposizionale profonda (Modus Tollens, Mini-SAT/DPLL, Tautologie) e Logica del Primo Ordine (quantificatori `ogni`/`esiste`, `filtra`, sillogismi categorici)** sulla RTX 3050 — generalizzando OOD fino a 20 cifre, 60 oggetti, 10 salti deduttivi, 4 variabili SAT e 14 elementi quantificati, rispettando **51 leggi formali mai insegnate (`90,0%`!)** e trasferendo i concetti a basi numeriche nuove (Base 8).

## Regole scientifiche del progetto

1. **Impara solo la rete.** Python genera gli esempi e verifica le risposte a posteriori; all'esame la rete riceve solo la domanda grezza (es. `somma 987972 850819 =`) e genera da sola ogni simbolo fino a `<END>`.
2. **Architettura generica.** Nessuna colonna o posizione di cifra calcolata da Python, nessuna maschera ad hoc per compito, nessun router per comando, nessuna patch su singoli embedding.
3. **Ragionamento solo in testo semplice.** I passaggi intermedi (`cot`) sono semplice testo generato autonomamente dalla rete.
4. **Controlli forti e zero leakage.** Partizione deterministica SHA-256 sia sugli operandi sia sulle coppie non ordinate, sempre confrontata con baseline causale e controllo da zero.

## Architettura attuale (`Prefix-Pointer v4 — Dual Closed-Loop Gated-Reset + NTM Bookmark`)

`neurosleep/models.py` implementa `MathNet` (`1,89M` parametri, `width=160, depth=4, heads=10`):

- **Prefix-LM:** attenzione bidirezionale su tutta la domanda fino a `=`, strettamente causale sulla risposta (verificato da test unitario `test_zero_future_leakage_in_all_architectures`).
- **Dual Closed-Loop Gated-Reset + Bookmark Shift-Attention (Blocco 0 + Blocco 2):** 20 teste puntatore gerarchiche (10 al Blocco 0 + 10 al Blocco 2) in stile Neural Turing Machine (Graves 2014), 100% agnostiche al compito, con **6 operazioni generiche** `[salto per contenuto, sinistra -1, fermo 0, destra +1, ANCHOR(t-1), JUMP_BOOKMARK(m_{t-1})]`, feedback chiuso `r_{t-1} = alpha_{t-1} @ V` modulato da `reset_gate = sigmoid(W_r h_t)`, registro segnalibro causale `m_t = w_s·alpha_t + (1-w_s)·m_{t-1}` per salti a lungo raggio, bordo sinistro *sticky* e sharpening appreso $\gamma \ge 2$.
- **Accelerazioni a zero perdita di qualità:** kernel Shift con hoisting fuori dal loop temporale + `LengthBucketSampler` (~1,7–3× throughput training) + **KV/Shift/LSTM cache incrementale bit-esatta** in `generate()` (**5,8×–10×** più veloce, esame OOD completo in ~90 secondi). (`batch_size=192` è stata testata e scartata perché riduce la qualità OOD a parità di esempi.)
- **Training continuo `NeuroSleep` in 7 fasi (`kd_weight: 1,2 → 0,12` a coseno):** Gradini 1–3 (`18` compiti) → Step 4 (`sottrai`, negativi) → Step 5 (`moltiplica`) → Step 6 (`dividi` euclidea) → Step 7 (`logica` + 6 operazioni di insiemistica) → Consolidamento Fase A → Step 8 (`valuta`, `risolvi`, `deduci`) → **Step 9 (`ordina` selection sort, `mcd` euclideo ricorsivo + Composizione a Subroutine per `valuta`/`risolvi`)** in un **unico modello da `1,91M` parametri su tutti i 37 compiti** (`VOCAB_SIZE = 83`).
- **Grounding cross-modale diretto:** `confronta`, `corrisponde`, `successivo`, `somma`, `sottrai`, `moltiplica` e `dividi` operano direttamente sia su file di oggetti (`●●●`) sia su cifre (`3`).

## Risultati verificati su RTX 3050 (esame automatizzato OOD fino a 20 cifre e 60 oggetti)

| Modello | Compiti (split `test`) | `somma 12+12` / `16+16` / `20+20` OOD | `sottrai 7-7` / `8-8` OOD (both) | `next` / `prev` 20 cifre OOD | `cifra` / `valore` 20d | `conta 21–40` | Leggi Algebriche |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline causale (`954k`, 1–5d) | 97,2% (18) | 0% / 0% / 0% | — | 0% / 0% | — | — | 74,5% |
| `Prefix-LSTM + CoT` `joint` (`1,18M`, 1–5d) | 99,2% (18) | 0% / 0% / 0% | — | 0% / 0% | 67,7% | 15% | 84,9% |
| `Prefix-Pointer v1` (`1,19M`, 1–7d) | 98,4% (18) | 6,3% / 0% / 0% | — | 3,1% / 0% | 78,1% / 40,6% | 30% | 87,9% |
| `Prefix-Pointer v2` (`1,19M`, Gradini 1–3) | 99,5% (18) | 75,0% / 3,1% / 0% | — | **100%** / 84,4% | **96,9% / 96,9%** | **95,0%** (41–60: 20%) | 87,9% (7/8 al 100%) |
| `NeuroSleep` continuo Step 4 (`v2`, `1,19M`, KD fisso 1,5) | 99,3% (21) | 96,9% / **96,9%** / 34,4% (`57,8%` sng) | 3,1% / 0% | **100% / 100%** | 70,3% | 35% (`mostra`: 40%) | 75,8% (`a-a=0`: **96,9%**) |
| `Prefix-Pointer v2` Gradini 1–4 `joint` (`1,87M`, 21 compiti) | **100,0%** (21) | 25,0% / 0% / 0% (`8+8`: 96,9%) | **100,0%** / 40,6% (`59,4%` sng) | **100%** / 87,5% | 95,3% | 15% (`mostra`: 35%) | 88,0% (10/12 al 100%) |
| `Prefix-Pointer v3` Unificato 2-Fasi (`1,20M`, Gradini 1–4, 21 compiti) | **99,9%** (`671/672`) | **100,0% / 78,1% / 50,0%** (`59,4%` sng) | 71,9% / 78,1% (`87,5%` sng) | **100% / 100%** | **93,8% / 93,8%** | **85,0%** | 89,8% (11/12) |
| `Prefix-Pointer v3` Unificato Gradini 1–5 (`1,20M`, 23 compiti) | 99,6% (`733/736`) | 93,8% / 59,4% / 18,8% (`20+7`: 84,4%) | **87,5% / 90,6%** (`95,3%` sng) | **100%** / 96,9% | 73,4% | 50,0% | 92,9% (14/18 al 100%) |
| `Prefix-Pointer v4` Unificato Gradini 1–6 (`1,89M`, 25 compiti) | **99,3%** (25) | **100,0% / 96,9% / 50,0%** (`67,2%` sng!, `20+7`: **93,8%**) | 78,1% / 68,8% (`20-7`: **53,1%**, `12-12`: **3,1%**) | **100%** / **93,8%** | 81,2% (`cmp20`: **93,8%**) | **100,0%** (`41–60`: **40%**) | **90,1%** (**15/22 al 100%!**) |
| `Prefix-Pointer v4` Unificato Gradini 1–7 (`1,90M`, 32 compiti) | **96,1%** (32) | **100,0% / 87,5% / 50,0%** (`20+7`: **96,9%**) | 81,2% / 59,4% (`20-7`: 46,9%) | **100% / 100%** | 82,8% (`cmp20`: **100%**) | 85,0% | 79,5% (30 leggi) |
| `Prefix-Pointer v4` Consolidato Fase A (`1,90M`, 32 compiti) | **97,8%** (32) | **100,0%** / 75,0% / 18,8% (`20+7`: **100%**) | 75,0% / **90,6%** (`20-7`: **59,4%**) | 96,9% / **100%** | 82,8% (`cmp20`: 96,9%) | **100,0%** (`41–60`: **100%!**) | **83,2%** (30 leggi) |
| `Prefix-Pointer v4` Unificato Gradini 1–8 (`1,90M`, 35 compiti) | **96,3%** (35) | 90,6% / 75,0% / 6,2% (`20+7`: 93,8%) | 71,9% / 62,5% | 93,8% / 93,8% | 81,2% (`cmp20`: 96,9%) | **100,0%** (`41–60`: **100%!**) | 77,6% (34 leggi) |
| `Prefix-Pointer v4` Unificato Gradini 1–9 (`1,91M`, 37 compiti) | 96,8% (37; 27/37 al 100%) | 100,0% / 84,4% / 15,6% (`20+7`: 100%) | 84,4% / 68,8% | 96,9% / 100% | 79,7% (`cmp20`: 100%) | 100,0% (`41–60`: 100%) | 82,5% (38 leggi) |
| **`Prefix-Pointer v4` Step 10 — Adaptive NeuroSleep (`1,91M`, 37 compiti)** | **97,7%** (37) | **100,0% / 100,0% / 78,1%** (`20+7`: 93,8%) | 81,2% / **84,4%** | 93,8% / **100%** | 75,0% (`cmp20`: **100%**, `signed`: **100%**) | **100,0%** (`41–60`: **100%!**) | **86,8%** (38 leggi; 18/38 al 100%) |
| `Prefix-Pointer v5` 2-Stadi (`3,60M`, 3× Dual-Bookmark, 37 compiti) | 91,9% (37) | 43,8% / 9,4% / 0,0% (`8+8`: 100%) | **93,8%** / 9,4% | 93,8% / 96,9% | 60,9% | 100,0% (`41–60`: 0%) | 73,9% (38 leggi) |
| **`Prefix-Pointer v5` Distillato da Step 10 (`3,60M`, 3× Dual-Bookmark, 37 compiti)** | **97,5%** (37; 26/37 al 100%) | 37,5% / 9,4% / 0,0% (`8+8`: **100%**) | **93,8%** / 25,0% | **96,9% / 100%** | 70,3% (`ood_pv`: **87,5%**) | **100,0%** (`41–60`: 65%, `show`: **45%!**) | **85,4%** (**20/38 al 100%!**) |
| `Prefix-Pointer v5` Grokked 3-Stage + Polish (`3,60M`, `V=99`, 37 compiti) | 95,9% (37; 26/37 al 100%) | **100,0% / 100,0%** / 40,6% *(G3: 68,8%)* | **87,5%** / 46,9% | 90,6% / 96,9% | (`cmp20`: **100%**) | 95,0% (`show`: **45%**) | 84,4% (38 leggi) |
| `Prefix-Pointer v5` Gradino 11 v2 — Mate Estesa (`3,60M`, 42 compiti) | 94,4% (42; 37 vecchi: 96,8%) | **100,0% / 100,0%** / 21,9% | 90,6% / 43,8% | — | (`cmp20`: **100%**) | — | 84,1% (42 leggi) |
| `Prefix-Pointer v5` Gradino 12 — Algebra & Alberi (`3,60M`, 45 compiti) | 94,9% (45; 28/45 al 100%) | **100,0%** / 96,9% / 18,8% | 90,6% / 50,0% | — | (`cmp20`: 96,9%) | — | 84,8% (43 leggi) |
| **`Prefix-Pointer v5` Gradino 13 (`3,60M`, 48 compiti)** | 93,9% (48; 30/48 al 100%, 37 orig: 97,0%) | **100,0% / 100,0% / 87,5%!** *(record unificato!)* | **90,6%** / 62,5% | 65,6% / 96,9% | (`cmp20`: **100%**) | 85,0% (`show`: 35%) | 85,2% (45 leggi, 21/45 al 100%) |
| `Prefix-Pointer v5` Gradino 13b — Repair (`3,60M`, 48 compiti) | **95,3%** (48; **34/48 al 100%**, 37 orig: 98,0%) | **100,0%** / 93,8% / 62,5% | **90,6%** / 28,1% | 65,6% / 96,9% | (`cmp20`: **100%**) | 60,0% | 86,7% (45 leggi, 23/45 al 100%, 38 orig: 87,1%) |
| `Prefix-Pointer v5` Gradino 13c — All-48 Unified (`3,60M`, 48 compiti) | 95,1% (48; 33/48 al 100%, 37 orig: 98,1%) | **100,0%** / 75,0% / 37,5% | **90,6%** / — | — | (`cmp20`: **100%**) | 35,0% | 87,5% (45 leggi, 24/45 al 100%) |
| `Prefix-Pointer v5` Gradino 13d — Perfected (`3,60M`, 48 compiti) | 95,5% (48; 35/48 al 100%, 37 orig: 98,4%) | 96,9% / 78,1% / 28,1% | **96,9%** / 56,2% | — | (`cmp20`: 90,6%) | **100,0%** (`41–60`: 10%) | 88,4% (45 leggi, 27/45 al 100%) |
| `Prefix-Pointer v5` Gradino 14 — FOL (`3,61M`, `V=107`, 51 compiti) | **96,0%** (51; 34/51 al 100%, 37 orig: 98,6%) | **100,0% / 93,8% / 62,5%** (`20+7`: **100%**) | **96,9%** / 40,6% | — | (`cmp20`: 93,8%) | **100,0%** (`41–60`: 95,0%) | 89,1% (48 leggi, 26/48 al 100%) |
| `Prefix-Pointer v6` Generalizzato — Stage 5 (`8,05M`, `V=107`, 51 compiti) | 95,9% (51; 34/51 al 100%) | 93,8% / 59,4% / 12,5% (`8+8`: **100%**) | 90,6% / 43,8% | **81,2%** / 78,1% | 79,7% (`ood_pv`: 88,0%) | **100,0%** (**`41–60`: 100,0%!**) | 89,5% (51 leggi, 27/51 al 100%) |
| `Prefix-Pointer v6` Stage 5b — Campione 51 task (`8,05M`, `V=107`, 51 compiti) | **96,1%** (51 generalizzati; 33/51 al 100%) | 93,8% / 50,0% / 15,6% (`8+8`: **100%**) | 90,6% / **50,0%** | 68,8% / 59,4% | **81,2%** (`ood_pv`: **89,6%**) | **100,0%** (**`41–60`: 100,0%!**) | **90,0%** (51 leggi, 28/51 al 100%) |
| **`Prefix-Pointer v7` Stage 5 — Campione 62 task (`8,06M`, `V=117`, EMA, 62 compiti!)** | **93,9%** (62 compiti; **48/62 ≥ 90%**) | 90,6% / **65,6%** / **21,9%** *(S2: **100/95,8%**! S3: **100/75%**!)* | **93,8%** / 18,8% | **96,9% / 93,8%** | **96,9%** (`ood_pv`: **98,4%!**) | **100,0%** (`41–60`: 70%, S3–4: **100%**) | **84,1%** (**58 leggi: 28/58 al 100%, 43/58 ≥ 90%**; 51 orig: **88,1%**) |

*(Nuovo **Campione Unificato di default** in `experiments/dialogo.py`: **`Prefix-Pointer v7` Stage 5 (`runs/v7_compositional/seed-1/stage5_unified_all62/model.pt`, `8,056M` parametri, `VOCAB_SIZE=117`, 4× Dual-Bookmark Shift-Pointer con `QK-Norm + Soft-Cap 30.0` + 4× Flash-SDPA ALiBi + `ModelEMA`, 62 compiti, 103 benchmark OOD, 58 leggi formali mai insegnate!)**:  
• **Ablazione chiave da paper (`QK-Norm` su Shift-Pointer):** rimuovere `QK-Norm` dai 4 blocchi `Shift` fa raggiungere `seen=100%` (`loss=0.0000`) ma collassa l'estrapolazione (`somma 12+12 = 0%`, `next 20d = 0%`); mantenerlo su tutti gli 8 blocchi con `logit_cap=30.0` + `ModelEMA` + replay `UNIFIED_62_WEIGHTS` porta lo Stage 1 a `12+12=93,8%`, `16+16=68,8%`, `20+20=50,0%`, `count 41–60=95%`, lo Stage 2 a **`16+16=100% / 20+20=95,8%` (record storico!)** e lo Stage 3 (45 task) a **`16+16=100% / 20+20=75,0% / mul 4×4=75,0%`**.  
• **Nuove competenze composizionali, 2° grado e induzione (Stage 5, `n=32`):** **`primo = 100,0%`** (incl. 35% semiprimi dispari duri), **`mediana / minimo / massimo / semplifica / deduci_neg = 100,0%`**, **`media = 96,9%`**, **`espandi` (lineare + binomi $x^2$) = `93,8%`**, **`mcm = 93,8%`**, **`risolvi` (incl. parentesi & 2° grado $\Delta = B^2 - 4AC$ / `insodd`) = `84,4%`**, **`sequenza` (induzione 4 famiglie) = `62,5%`**.  
• **Nuove leggi cross-domain mai insegnate (`n=32`):** **`quadratic_expand_solve_law` (`espandi (x-r1)(x-r2) → risolvi P(x)=0`) = `96,9%` (`31/32`!)**, **`factor_product_and_prime_law = 93,8%`**, **`lcm_gcd_product_law = 90,6%`**, **`deduci 6–8 / 9–10 / MT 6–8 = 100,0%`**, **`deduci_sillogismo_distractor_ood = 93,8%`**, **`sillogismo 6–8 OOD = 90,6%`**.  
• **Limiti onesti esposti dagli stress-test anti-pappagallo:** su `8,056M` densi i test più severi restano la frontiera per `v8`: `logica_smt_flip_ood = 9,4%`, `sequenza_ood = 9,4%`, `sat_taut_flip_ood = 21,9%`, `primo_fattorizza_ood (150..350) = 28,1%`, `fattorizza seen = 50,0%`.)*

### Esame automatizzato OOD fino a 20 cifre, 60 oggetti, 9 operatori logici e 10 salti deduttivi

Al termine di ogni training (`joint`, `neurosleep`, `step4/5/6/7/8/9-neurosleep`, `consolidate-step7`) viene eseguito automaticamente `neurosleep/exam.py` (accelerato ~10× con KV/Shift-cache esatta) su:
- tutti i compiti attivi (fino a **37 compiti**) su split riservati (`test`),
- somme, sottrazioni, moltiplicazioni, divisioni euclidee e MCD ricorsivo OOD fino a **20 cifre** (`20+20`, `20-20`, `20×1`, `4×4`, `20÷1`, `8÷2`, `mcd` 3 cifre),
- `successivo`, `precedente`, `cifra`, `valore`, `aggiungi`, `confronta` (positivi e negativi) fino a **20 cifre**,
- `conta` fino a **60 oggetti** e `mostra` fino a **40 oggetti**,
- **logica booleana OOD fino a 9 operatori annidati**, **insiemistica & ordinamento OOD fino a 10–32 elementi**, **algebra `valuta`/`risolvi` OOD 6–8 cifre** e **deduzione `deduci` OOD fino a 10 salti**,
- fino a **38 leggi formali mai insegnate** (incluse De Morgan, Inclusione-Esclusione cross-dominio, linearità di `valuta`, coerenza `risolvi → valuta`, transitività e asimmetria deduttiva, idempotenza e conservazione cardinalità di `ordina`, divisibilità e commutatività di `mcd`) e sonde lineari interne `objects ↔ digits`.

Puoi lanciarlo in qualsiasi momento — oppure aprire il **Visualizzatore Interattivo dei Puntatori Shift-Attention & Bookmark**:

```powershell
python -m experiments.ablation exam --ckpt runs/final_unified_v4_step10/seed-1/model.pt --cases 32
python -m experiments.viz_pointers --ckpt runs/final_unified_v4_step10/seed-1/model.pt --out runs/final_unified_v4_step10/pointer_viz.html
python -m experiments.viz_pointers --ckpt runs/final_unified_v5/seed-1/model.pt --out runs/final_unified_v5/pointer_viz.html
```

### Prova di trasferimento concettuale in Base 8 (allenato solo su 1–2 cifre in Base 8)

Test eseguito sul campione unificato `Prefix-Pointer v3` Gradini 1–5 (`pretrained_decimal`) contro un controllo da zero di architettura identica (`fresh_control`):

| Compito OOD in Base 8 (mai visto in Base 8) | `v3` decimale (200 step) | `v3` decimale (400 step) | Controllo `v3` da zero (600 step) |
|---|---:|---:|---:|
| `base8 somma 3+3` OOD | 97,9% | **100,0% (48/48)** | 0,0% |
| `base8 somma 4+4` OOD | 91,7% | **95,8% (46/48)** | 0,0% |
| `base8 successivo` 3d / 4d OOD | **100,0% / 100,0%** | **100,0% / 100,0%** | 0,0% / 0,0% |
| **`base8 successivo 6 cifre` OOD (3× lunghezza vista)** | **97,9% (47/48)** | **97,9% (47/48)** | **0,0%** |

Tutto lo storico degli esperimenti precedenti (fasi 1–9) e i dettagli completi sono in [docs/RENDICONTO.md](docs/RENDICONTO.md). La visione originale è in [docs/PROGETTO_NEUROSLEEP.md](docs/PROGETTO_NEUROSLEEP.md).

## Struttura del progetto

```text
neurosleep/
  vocab.py         vocabolario unificato, encoder/decoder testuale
  tasks.py         curriculum Gradini 1–3, split SHA-256 zero-leakage, Base 8, CoT
  models.py        MathNet (Causal, Prefix-ALiBi, Prefix-LSTM Hybrid, Looped)
  exam.py          esame OOD (lunghezza), leggi algebriche, sonde lineari interne
  train.py         addestramento joint, NeuroSleep sequenziale, trasferimento Base 8
experiments/
  ablation.py      CLI per ablazioni, training multi-seme, NeuroSleep e Base 8
  dialogo.py       console desktop Tkinter per interrogare e verificare i checkpoint
tests/
  test_core.py     test su split, formati, assenza di leakage futuro e sonde
  test_dialogo.py  test sulla console e sul salvataggio/caricamento checkpoint
docs/
  RENDICONTO.md    storia completa di tutti gli esperimenti, risultati e lezioni
  PROGETTO_NEUROSLEEP.md
runs/              risultati e checkpoint delle prove (non in git)
```

## Comandi rapidi

```powershell
# 1. Eseguire tutti i test unitari
python -m pytest tests -v

# 2. Aprire la console grafica (carica runs/final_unified_v4_step10/seed-1/model.pt — Step 10 Adaptive NeuroSleep, 37 compiti)
.\Avvia_NeuroSleep.cmd
# oppure da terminale:
python -m experiments.dialogo

# 3. Riprodurre il modello unificato Prefix-Pointer v4 (Gradini 1–3 -> Step 4 -> Step 5 -> Step 6 -> Step 7)
python -m experiments.ablation joint --out runs/replica_v4_s13 --preset prefix_pointer_v4_s13_7d --seeds 1 --steps 5000 --batch 96 --lr 1.1e-3
python -m experiments.ablation step4-neurosleep --ckpt runs/replica_v4_s13/seed-1/model.pt --out runs/replica_v4_step4/seed-1 --steps 3500 --batch 96 --lr 8e-4 --kd-start 1.2 --kd-end 0.12 --long-every 3 --seed 1
python -m experiments.ablation step5-neurosleep --ckpt runs/replica_v4_step4/seed-1/model.pt --out runs/replica_v4_step5/seed-1 --steps 3800 --batch 96 --lr 8e-4 --kd-start 1.2 --kd-end 0.12 --long-every 3 --seed 1
python -m experiments.ablation step6-neurosleep --ckpt runs/replica_v4_step5/seed-1/model.pt --out runs/replica_v4_step6/seed-1 --steps 3800 --batch 96 --lr 8e-4 --kd-start 1.2 --kd-end 0.12 --long-every 3 --seed 1
python -m experiments.ablation step7-neurosleep --ckpt runs/replica_v4_step6/seed-1/model.pt --out runs/replica_v4_step7/seed-1 --steps 4000 --batch 96 --lr 8e-4 --kd-start 1.2 --kd-end 0.12 --long-every 3 --seed 1

# 4. Fase A (consolidamento mirato Gradini 1–7) -> Fase B (Gradino 8: variabili, algebra lineare e deduzione multi-step, 35 compiti)
python -m experiments.ablation consolidate-step7 --ckpt runs/final_unified_v4_step7/seed-1/model.pt --out runs/final_unified_v4_step7_cons/seed-1 --steps 2500 --batch 96 --lr 6e-4 --kd-start 1.0 --kd-end 0.10 --long-every 3 --seed 1
python -m experiments.ablation step8-neurosleep --ckpt runs/final_unified_v4_step7_cons/seed-1/model.pt --out runs/final_unified_v4_step8/seed-1 --steps 4000 --batch 96 --lr 8e-4 --kd-start 1.2 --kd-end 0.12 --long-every 3 --seed 1
python -m experiments.ablation step9-neurosleep --ckpt runs/final_unified_v4_step8/seed-1/model.pt --out runs/final_unified_v4_step9/seed-1 --steps 4500 --batch 96 --lr 8e-4 --kd-start 1.2 --kd-end 0.12 --long-every 3 --seed 1

# 5. Strada 1 (Step 10 su v4 1,91M: logica O(N) anti-cortocircuito, clausole di Horn, algebra 2 lati, mcd ibrido + Replay Adattivo)
python -m experiments.ablation step10-neurosleep --ckpt runs/final_unified_v4_step9/seed-1/model.pt --out runs/final_unified_v4_step10/seed-1 --steps 3800 --batch 96 --lr 7e-4 --kd-start 1.1 --kd-end 0.10 --adapt-every 600 --seed 1

# 6. Strada 2 (Prefix-Pointer v5 ~3,8M, 3 blocchi Shift + Doppio Bookmark m1/m2 + Replay Adattivo su tutti i 37 compiti)
python -m experiments.ablation v5-curriculum --out runs/final_unified_v5/seed-1 --stage1-steps 6500 --stage2-steps 5500 --batch 96 --lr 9e-4 --adapt-every 750 --seed 1

# 7. Riprodurre il test di trasferimento concettuale in Base 8 su v3
python -m experiments.ablation base8 --ckpt runs/final_unified_v3_step5/seed-1/model.pt --out runs/replica_base8_v3 --steps 600 --seed 77
```
