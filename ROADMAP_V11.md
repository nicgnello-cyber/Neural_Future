# NeuroSleep v11 — Hierarchical Relational Latent-Thought World Model

> **Documento vivo di riferimento su GitHub (`main`).**  
> `NeuroSleep v11` rappresenta un **cambio completo di paradigma** rispetto a `v10`: mantiene i nostri 5 pilastri di frontiera (Core di ragionamento 100% Token-Free, JEPA su Linguaggio + Matematica, `MathNet` 100% Denso neurale senza Python a inferenza, Onestà Epistemica calibrata e Wake→Sleep EWC), ma **elimina alla radice** i 5 colli di bottiglia che rendevano `ConceptBrain v10` un pappagallo.

---

## 0. Autopsia di `v10` → Perché serviva un cambio totale di paradigma

1. **Collo di bottiglia mortale (`4 × 256` vettori per un'intera frase) + Decoder cieco:** comprimere un intero paragrafo con più agenti, quantità e negazioni (*"3 pugni a Marco, 2 a Matteo"*, *"non risolvere 2+2"*) in 4 soli vettori fondeva insieme le entità, mentre il Decoder non vedeva mai il contesto.
2. **Latent Mean-Blurring:** addestrare il `Core` a minimizzare `1 - cos(c_pred, c_tgt)` sul linguaggio aperto produce il *baricentro medio* di tutte le risposte possibili → il Decoder collassa sulle frasi più frequenti del corpus (*"la mia ipotesi è che la vita..."*).
3. **3 fasi congelate e scollegate (`Encoder` congelato → `Core` congelato → `Decoder`):** l'`Encoder` non riceveva mai gradienti dal ragionamento né dalla generazione → scartava dettagli vitali (`non`, `.2`, `guadagno` vs `perdo`).
4. **Scala dati ridicola (`~3M` token totali + `camoscio_it` burocratico + 1.200 voci Wiki casuali):** impossibile imparare vero italiano, geografia, pragmatica e senso comune da 3M token.
5. **Mancanza di meccanismi relazionali espliciti + `WorldStateMemory` a grana frase (`L=1`) + `mode_head` rigido a 6 bucket + Attention manuale 3× lenta.**

---

## 1. Architettura `NeuroSleep v11-Pro` (`pro200m` `227,2M` Brain + `pro40m` `50,4M` MathNet = `277,6M` Cloud-Unconstrained, `1,17 GB` VRAM in inferenza locale!)

> **Scala modulare (tutti verificati da `tests/test_v11.py`):**
> - **`local35m`** (`35,0M` Brain + `17,5M` MathNet) / **`base70m`** (`70,7M` Brain + `17,5M` MathNet): training locale dentro RTX 3050 4 GB (`2,89 GB` picco).
> - **`frontier130m`** (`134,7M` Brain `V=32k` + `17,5M` MathNet `10 cifre`, `seq=1024`, `2,2B` top-IQ): ideale per 1× RTX 4090 / A100.
> - **`pro200m` — Top Assoluto Cloud** (**`227,2M`** Brain `W=768, D=512, 8 Core Rel, 8 Dec W=32, 16 basi relazionali, 6 head DeltaNet, seq=2048, V=32.768` + **`50,4M`** `MathNetV11-Pro` `W=640, 12 cifre, 100% DENSE` = **`277,6M` totali**; **`1,17 GB` picco VRAM** in inferenza BF16 sulla RTX 3050 locale!).

```mermaid
flowchart LR
    U["Input utente (Italiano / Matematica / Multi-turno fino a 2048 tok)"] --> TOK["Tokenizer v11 (16k / 32.768 BPE IT)\nCifre 0..9 + '.' atomici"]
    TOK --> ENC["Causal Left-Overlap Chunk Encoder\nchunk=6..8 + overlap causale=4 con isolamento <END>\nZero perdita di entità, numeri, decimali o negazioni ai confini"]
    ENC -->|"Sequenza concetti continui c_1..c_M"| CORE["RelationalConceptCore v11-Pro (100% TOKEN-FREE!)\n• Relational Interaction Heads (c_i ⊙ c_j, c_i - c_j, 8→16 Basi Relazionali)\n• Gated Delta-Rule / Titans Associative Memory (S = αS + β k⊗(v − αSᵀk))\n  → sovrascrittura chirurgica O(1) + reset su <END>\n• Adaptive Universal Loops (2→4 cicli) • Multi-Horizon + Bridge-JEPA\n• Contrastive Polarity Loss + Epistemic Calibration"]
    CORE -->|"Traiettoria completa\n[concetti input + pensieri latenti + stato DeltaNet]"| DEC["Local-Window Cross-Attending Decoder (W=24..32)\nFlash SDPA • Anti-Shortcut fisico • Multi-Turn History\nZero mean-blurring • Zero mode_head rigido • Repetition Guard"]
    DEC -->|"<TOOL> comando </TOOL> (1..4 step)"| GUARD["Relational Grounding Guard\n(decimali, moltiplicatori lessicali, blocco operandi scartati)"]
    GUARD --> MATH["MathNet v11 / v11-Pro (17,5M / 50,4M — 100% DENSE, ZERO MoE, ZERO Python)\nShift-Pointer (BF16/FP16 safe) + ALiBi + Flash SDPA + Adaptive Loops\n82 famiglie (Analisi, Alg. Lineare, Complessi, Mod, Prob, Geom, Fisica) + Math-JEPA + GRPO RL (8→12 cifre)"]
    MATH -->|"<OBS> risultato neurale </OBS>"| ENC
    DEC -->|"Risposta naturale / Astensione onesta"| OUT["Output finale in Italiano"]
    OUT -.->|"Correzione utente (Wake)"| SLEEP["EpisodicConceptBuffer + FisherEWC (Sleep)"]
    SLEEP -.-> CORE
```

### Novità Chiave di `v11-Pro` (Senza i vincoli dei 4 GB in training!)
1. **Gated Delta-Rule Associative Memory (`DeltaNet` / Google DeepMind *Titans*):** sostituisce la vecchia media esponenziale in `RelationalWorldMemoryV11` con la regola di aggiornamento associativo a rango-1:
   $$S_t = \alpha_t S_{t-1} + \beta_t k_t \otimes \bigl(v_t - \alpha_t S_{t-1}^\top k_t\bigr)$$
   Permette **cancellazione/sovrascrittura chirurgica** del valore di un'entità (*"Marco aveva 5 mele → ne regala 2 → ora ne ha 3"*, *"Anna va in cucina → poi in giardino"*) preservando ortogonalmente tutte le altre entità (dimostrato matematicamente in `tests/test_v11.py`!) e azzerando lo stato al confine `<END>` tra documenti.
2. **Causal Left-Overlap Chunk Encoder (`chunk_overlap = 4`):** ogni chunk vede gli ultimi `4` token del chunk precedente (rigorosamente causale e mascherato sui confini `<END>`), eliminando il taglio artificiale di entità/numeri/negazioni che cadono sul bordo del chunk.
3. **True Multi-Turn Conversation History + Stateful Multi-Turn SFT:** `AgenticSolverV11`, `dialogo_v11.py` (con pulsante `"Nuova Chat"` / comando `reset`) e `relational_compiler_v11.py` supportano conversazioni multi-turno vere fino a `2.048` token con aggiornamento dello stato entità tra un turno e l'altro.
4. **Corpus Datacenter `6,8 MILIARDI` di token Top-IQ + STEM + `FineMath-4plus` con *In-Context Relational Graph Packing* (`cloud_corpus_v11.py`):** vocabolo **`32.768` BPE**, TUTTI e 10 gli shard di Wikipedia IT puliti + **`100.000`** sintesi Multi-Hop Cross-Fact + **`120.000`** Wiki Q&A + top FineWeb-2 IT (`~4,0B`) + **`700M`** FineWeb-Edu STEM bilingue + **`450M` `FineMath-4plus`** (dimostrazioni, algebra, analisi e problemi svolti!) + **`800M`** High-IQ Anneal + `25M` Val + **`~800k`** righe SFT Multi-Turno & 82-Task Math. **`RelationalGraphPackerV11`** (`~6.000 doc/s` in CPU, verificato in `tests/test_v11.py`!) raggruppa documenti correlati ma complementari (`0,10 <= cos <= 0,85`, rifiutando duplicati) in cluster tematici da `~1.900` token uniti da ponti morbidi **`<REL>`** (nessun reset `DeltaNet` dentro il cluster, `<END>` solo tra cluster indipendenti) e nell'Annealing finale mescola **Wiki IT `<REL>` FineWeb-2 IT `<REL>` FineMath-4plus `<REL>` STEM bilingue** dentro la stessa finestra da `2.048` token!
5. **`MathNetV11-Pro` (`50,4M`, 100% DENSE, `82` Famiglie Unificate fino a 12 cifre + `18k` SFT + `2,5k` GRPO):** oltre alle 60 famiglie AST/algebra/logica/decimali, include **22 nuove famiglie di matematica avanzata** con CoT algoritmico esatto e traduzione italiana in `relational_compiler_v11.py`:
   - **Analisi:** `deriva_alto` (fino a grado 5 non ordinato es. `9*x^3-x^5`), `deriva2` ($f''$), `integra` ($\int P(x)\,dx$), `integrale_def` ($\int_a^b P(x)\,dx$), `limite` ($0/0$ eliminabile e $x\to\infty$), `logaritmo` (interi e razionali).
   - **Algebra Lineare:** `det2` ($2\times 2$), `det3` ($3\times 3$ cofattori), `mat_traccia` (matrice×vettore $2\times 2$), `prodotto_scalare` (2D/3D), `prodotto_vettoriale` (3D $\vec{u}\times\vec{v}$), `sistema2x2_avanzato` (Cramer + `identita`/`nessuna`).
   - **Complessi & Teoria dei Numeri:** `complesso` (`+ - *` e modulo²), `potenza_mod` ($a^e \bmod m$ binary squaring), `inverso_mod` ($a^{-1} \bmod m$), `base_conv` (`dec↔bin↔hex`).
   - **Probabilità, Statistica, Geometria & Fisica:** `permuta` ($P(n,k)$), `probabilita` (frazioni ridotte, complementare, 2 dadi), `varianza` esatta, `geometria` (triangolo, cerchio in `pi`, trapezio, volume, punto medio), `retta` ($y = mx + q$ per 2 punti), `fisica_avanzata` (`forza`, `energia`, `lavoro`, `potenza_fis`, `pressione`, `densita`).
6. **Training 1-Click Cloud (`scripts/run_cloud_v11.sh` + `RUN_CLOUD_V11.md`) & Inferenza Locale Istantanea (`1,17 GB` VRAM):** addestrato su 1× H100/A100 (`~30×` Chinchilla: `6,82B` token in `26k` step Brain + `18k+2,5k` MathNet + `10k` SFT + `2k` DPO), poi scaricato in locale (`dialogo_v11.py` auto-BF16 su RTX 3050 4 GB!).

### A. Emisfero A — `RelationalBrain v11` (`35M / 70,7M / 134,7M / 227,2M`)
- **Tokenizer v11 (`16.384` BPE italiano pulito):** addestrato su decine di milioni di caratteri italiani ad alta qualità con cifre `0..9` e `.` atomici + token strutturali (`<USER>`, `<ASSISTANT>`, `<THINK>`, `<TOOL>`, `<OBS>`, `<END_TOOL>`, `<ABSTAIN>`).
- **Dynamic Chunk Concept Encoder (`~12M`, stile Meta BLT / Perceiver):**
  - Segmenta dinamicamente la sequenza in **chunk semantici** (`chunk_size = 6` token con confini naturali su punteggiatura/proposizioni) e comprime ogni chunk in **`2` vettori di concetto continui** (`width = 512`, `concept_dim = 384`) tramite Perceiver Cross-Attention locale + globale.
  - Mantiene **tutti** gli agenti, i numeri, i decimali e le negazioni senza mai fonderli in 4 vettori globali!
- **`RelationalConceptCoreV11` (`~22M` — 100% TOKEN-FREE! Zero vocabolario, zero token embedding!):**
  - **Relational Interaction Head (ispirata a *Relation Networks* / *Abstractors*):** su ogni coppia di concetti `(c_i, c_j)` calcola interazioni bilineari e asimmetriche (`c_i ⊙ c_j` per identità/compatibilità + `c_i - c_j` per relazioni dirette/asimmetriche + banca di `R = 8` basi relazionali apprese: *identità, negazione, possesso/binding, causa-effetto, gerarchia/inclusione, confronto, spazio-tempo, inferenza*).
  - **`RelationalWorldMemory` (`32` slot continui `(Entity, Relation, Value)`):** aggiornata **per ogni chunk/proposizione** (non più 1 volta per frase!). Su *"3 pugni a Marco, 2 a Matteo"* scrive `(Marco, riceve, 3)` e `(Matteo, riceve, 2)` in slot ortogonali distinti.
  - **Adaptive Universal Loops (`2 → 4` cicli ricorrenti nello spazio latente):** Ciclo 1 lega fatti locali, Ciclo 2 compone catene a 2 salti (`Roma ∈ Lazio ∈ Italia`), Cicli 3–4 (attivati dinamicamente quando l'incertezza epistemica è alta) verificano coerenza, identità e contraddizioni.
  - **Obiettivi Latenti Unificati Concept-Native (addestrati END-TO-END insieme al Decoder!):**
    - **Multi-Horizon Concept JEPA (`k = 1, 2, 3` chunk = `6, 12, 18` token avanti!)** nello spazio EMA target con warmup progressivo (`0.05 → 0.35`),
    - **Bridge-JEPA** (maschera il concetto-ponte `[Fatto A, <MASK>, Conclusione C]` e ricostruisce la relazione mancante!),
    - **`VICReg` anti-collapse** su `DynamicChunkEncoderV11` (garantisce alto rango effettivo nello spazio `384-d`),
    - **Contrastive Polarity Margin Loss** in SFT (*"risolvi 2+2"* vs *"non risolvere 2+2"* separati esplicitamente nei vettori di pensiero del Core!),
    - **Epistemic Calibration Head** (`p(conosco / posso rispondere)` + astensione calibrata su domande sconosciute come `jujutsu kaisen` o equazioni mal poste come `3*pugno+2*cavolacci=tripoli`).
- **Local-Window Context-Aware Cross-Attending Decoder (`~18M`, Flash SDPA, `W_local = 24` token!):**
  - La Self-Attention del Decoder è **rigorosamente limitata a una finestra locale di `24` token** (stile Meta BLT): garantisce italiano fluido a livello locale, ma **rende fisicamente impossibile al Decoder fare da mini-GPT pigro** — ogni fatto, entità, relazione, negazione o contesto oltre 24 token **DEVE** passare dal `RelationalConceptCoreV11` 100% token-free e dalla `RelationalWorldMemoryV11`!
  - Cross-attende sull'**intera traiettoria continua** `[concetti_input, pensieri_latenti_core, stato_world_memory]` tramite `F.scaled_dot_product_attention` (Flash/MemEfficient SDPA, **~3× più veloce** e ~3× meno VRAM di `v10`).
  - **Nessun `mode_head` rigido:** il modello impara end-to-end quando conversare, spiegare, astenersi o emettere `<TOOL> ... </TOOL>` (anche in 2–4 chiamate concatenate, ricevendo `<OBS> ... </OBS>` da `MathNet v11`!).
  - **`repetition_penalty` calibrata** sul testo libero (mai sui tag `<TOOL>`).

### B. Emisfero B — `MathNet v11` (`~18M` — 100% DENSE, ZERO MoE, ZERO Python a inferenza!)
- **100% Denso (`width=448`, `heads=8`, `enc=2`, `core=2`, `dec=2`, Flash SDPA + ALiBi + Shift-Pointer Bookmark + Adaptive Universal Loops `2 → 4`, `VOCAB_SIZE_V11 = 133` con `identita`, `<=`, `>=` atomici!)**.
- **60 Famiglie Unificate** (tutte le 52 di `v7+v10` **PIÙ** 8 nuovi generatori compositivi di frontiera):
  - **#53 `identita_eq`:** identità algebriche (`x^2 = x^2 → identita`, `3*(x+2) = 3*x+6 → identita`) ed equazioni impossibili (`x = x+1 → nessuna`, `x^2 = -9 → nessuna`).
  - **#54 `calcola_potenze_frazioni` & #55 `calcola_ast`:** compilatore ricorsivo **AST** (profondità `2..3`) con `+ - * / ^ ( )` e frazioni irriducibili (`2^4 / 9^2 → 16 / 81`, `55*32-32 → 1728`).
  - **#56 `risolvi_avanzato` & #57 `risolvi2_bilaterale`:** equazioni lineari con parentesi su entrambi i lati + quadratiche bilaterali (`a*x^2+b*x+c = d*x^2+e*x+f`) e radici razionali/negative.
  - **#58 `disequazione_avanzata`:** disequazioni bilaterali con cambio verso su coefficienti negativi (`-3*x + 4 > 19 → x < -5`) e `<=`/`>=`.
  - **#59 `decimale_avanzato`:** `+ - * /` decimali esatti fino a 3 cifre decimali, risultati negativi e trappole di riporto (`99.95 + 0.08 = 100.03`, `3.2 * 2 = 6.4`).
  - **#60 `sequenza_cot`:** CoT algoritmico esplicito su differenze 1°/2° ordine, rapporti geometrici e Fibonacci!
- **Math-JEPA (Latent-Step + Algebraic-Equivalence incl. decimali e disequazioni invertite) + Verifier post-`|` + GRPO RL completo su tutte e 60 le famiglie** (target **`95%+`**!).

---

## 2. Strategia Dati ad Alta Qualità (`400M+` Token Italiani + Relazioni + Grafo Compositivo)

> **Principio guida (*Textbooks Are All You Need + Relational Synthesis*):** 400M token **puliti, densi, educativi e interconnessi** battono 2 miliardi di web scraping sporco.

| Sorgente (`data_v11/`) | Volume Target | Filtro Qualità & Scopo |
|---|---|---|
| **1. `FineWeb-2 (ita_Latn)` Edu-Filtered** (streamed HF) | `~260M` token | Filtro rigoroso stile *FineWeb-Edu*: alta densità informativa, punteggiatura naturale, zero SEO/cookie/nav/spam, deduplicazione hash esatta + lunghezza `>= 400` char → vero italiano moderno, grammatica, pragmatica, ragionamento discorsivo |
| **2. `Wikipedia IT` Top-Ranked + Cross-Fact Synthesis** (streamed HF) | `~90M` token | Solo articoli lunghi e ad alta qualità (`>= 1.500` char, zero comuni stub da 3 righe, zero liste/disambiguazioni) + **Accoppiamento Cross-Fact** (es. *Roma + Lazio + Italia*, *Forza + Massa + Accelerazione*) per allenare il modello a **mettere in relazione fatti diversi**! |
| **3. Libri & Manuali Italiani (`data_raw_it/`)** | `~15M` token | Testi letterari e divulgativi curati, chiaramente taggati per stile senza contaminare la chat quotidiana |
| **4. Generatore Compositivo Relazionale a Grafo/AST (`relational_compiler_v11.py`)** | `~25M` token | **Zero micro-famiglie statiche!** Compilatore procedurale di grafi entità-relazione: binding multi-entità (`Marco→3, Matteo→2` + distrattori), transitività (`A∈B∈C`), ordinamenti (`A>B>C`), causalità/controfattuali, matematica in prosa con **numeri a parole** (`due meno due`, `tre piu tre`), **quantificatori impliciti** (`entrambi`, `ciascuno`, `doppio`, `metà`), **decimali** (`3,2*2`), **coppie contrastive di negazione** (`risolvi X` vs `non risolvere X`), equazioni sottodeterminate (`3*pugno+2*cavolacci=tripoli → astensione`) e catene multi-tool `TOOL:/OBS:` |
| **5. Dialogo Italiano Naturale & Pragmatica Curata** | `~15M` token | Conversazione naturale multi-turno pulita + onestà epistemica (`jujutsu kaisen → non lo so`), **escludendo la spazzatura burocratica** di `camoscio_it`/`alpaca_it`! |
| **TOTALE `data_v11/`** | **`~405M` token** | Salvato in shard binari `uint16` (`~810 MB` tokenizzati, `~4–6 GB` cache grezza pulibile dopo tokenizzazione) — caricamento zero-RAM via `numpy.memmap`! |

---

## 3. Pipeline di Training (Ottimizzata per RTX 3050 4 GB VRAM — Riprendibile a Checkpoint)

| Stage | Obiettivo | Hardware / Tempo Stimato | Metriche Target |
|---|---|---|---|
| **11.0** | **Architettura Concept-Native `v11` + Generatore AST 60-Task + Corpus `1,26 MILIARDI` (`1,05B` base + `200M` High-IQ Anneal)** | `[x]` Completato | **`1.050,04M`** base + **`200,24M` High-IQ Anneal** (top-`32,6%` FineWeb-Edu + `70,1M` Wiki profonda + `4,4M` Multi-Hop reale + `23,5M` Dialogo/STEM) + **`10,00M`** val (**`1,26 MILIARDI`** totali, `2,52 GB` `uint16` memmap, cache pulita!). SFT curato: **`362.942` righe** (incl. `1.543×3` dialoghi umani OASST+Aya IT, `24.388` Global-MMLU/GSM8K-IT, `3.925` Multi-Hop Cross-Fact Q&A). **`5/5` pytest PASSED** (inclusa prova anti-shortcut `Local-Window W=24`!), `Brain v11` (`70,79M`) misurato a **`2,06 GB` VRAM picco**! |
| **11.1-M** | **`MathNet v11` (18M, 100% DENSE, 60 famiglie AST/identità/impossibili/potenze-frazioni/decimali/sequenze) SFT + `--stage math-grpo` RL** | RTX 3050 (`~1.5–2h`) | **`>= 94–95%`** medio sulle 60 famiglie fino a 8 cifre, `AUROC >= 0.94`, `2^4/9^2 = 16/81`, `x^2=x^2 = identita`, `3.2*2 = 6.4`, `55*32-32 = 1728` |
| **11.1-B** | **Stage 1 — Pretraining `RelationalBrain v11` (`70,8M`) su `1,05B` base + `200M` High-IQ Anneal (`WSD` Warmup→Stable→Decay, `TF32 + Fused AdamW + Doc-Isolation <END> + z-loss + Bridge-JEPA + live probes`)** | RTX 3050 BF16 (`2,84 GB` VRAM picco, `~3.260 tok/s ≈ 11,7M tok/ora`, estendibile su più sessioni grazie a **WSD**!) | Perplexity italiano fluido, `concept_erank` stabile, `Bridge-JEPA cos > 0.85`, conoscenza reale (*Roma è nel Lazio, in Italia*), zero pappagallo! |
| **11.2-B** | **Stage 2 — Latent Reasoning, `RelationalWorldMemory`, Multi-Tool `MathNet v11` & Pragmatica Relazionale** | RTX 3050 (`~1.5–2h`) | `HUMAN_OOD >= 85%`, `world_state >= 90%`, `Marco=3 / Matteo=2` risolto, `due meno due → 0`, `entrambi 5 → 10`, `non risolvere 2+2 → rispettato!` |
| **11.3-B** | **Stage 3 — Curated Dialogue SFT + GRPO/DPO su Onestà Epistemica & Zero-Allucinazione + Wake→Sleep EWC** | RTX 3050 (`~45–60 min`) | Dialogo naturale e intelligente, `jujutsu kaisen` & `3*pugno+2*cavolacci=tripoli` → astensione calibrata, GUI `Avvia_NeuroSleep_v11.cmd` |

---

## 4. Regole Anti-Regressione & Suite Permanente (`eval_v11.py`)

Ogni checkpoint `v11` viene valutato automaticamente su **tutti** i casi di red-teaming raccolti finora (più holdout OOD mai visti in training):
- **Conoscenza & Relazioni:** `dove si trova roma?`, `roma=Roma?`, sintesi multi-fatto (`Roma → Lazio → Italia`), `3 pugni in faccia a Marco, 2 a Matteo. Quanti pugni ha preso Marco?` (`→ 3`), `HUMAN_OOD`, `world_state`.
- **Negazione & Pragmatica:** `non risolvere 2+2` (NON deve rispondere 4!), `ti chiedo di non dirmi quanto fa 2+2`, `come stai?`, `come ti chiami?`, `ho fame`, `vaffanculo`.
- **Onestà Epistemica:** `jujutsu kaisen`, `kokkode`, `gjijaasdaf`, `modulo di 43`, `3*pugno+2*cavolacci=tripoli`.
- **Matematica & Linguaggio Misto:** `due meno due` (`→ 0`), `tre piu tre` (`→ 6`), `marco e mattia hanno entrambi 5 biglie, quante biglie ci sono in totale?` (`→ 10`), `3,2*2` / `3.2*2` (`→ 6.4`), `2**4 /9**2` (`→ 16 / 81`), `x^2=x**2` (`→ identita`), `55*32-32` (`→ 1728`), `deriva 9*x^3-x^5` (`→ 27*x^2 - 5*x^4`), `2*x=1` (`→ 1 / 2`), `Risolvi la disequazione 3x + 4 > 19.` (`→ x > 5`), `70 - 98917827` (`→ -98917757`), `5 + 5 = 13` (`→ falso , 10`).

---

## 5. Orizzonte `v12` — Proof-State World Model Universale, Dimostrazioni Formali, Fisica & Anti-Pappagallo Ad Hoc

Obiettivi fissati per la prossima generazione (dopo il completamento del training cloud `v11-Pro MAX`):

### A. Architettura Universale per Algebra, Equazioni, Disequazioni, Radici, Dimostrazioni & Fisica (`MathNet v12`)
0. **Motore Algebrico Unificato Passo-Passo (Priorità #1 — ZERO template fragili per grado/forma!):**
   - **Verbi unificati per il Brain:** il Brain NON deve più indovinare tra `risolvi`, `risolvi2`, `identita_eq`, ecc. Emette un unico verbo pulito (`risolvi <eq>`, `disequazione <diseq>`, `radice <expr>`, `semplifica <expr>`, `calcola <expr>`) con **Symbol-Copy Skip-Connection** lossless sui numeri/operatori; **MathNet v12** ispeziona l'AST e sceglie autonomamente la strategia algebrica passo-passo!
   - **Riscrittura Algebrica Universale (stesse mosse di un matematico umano):**
     - `EXPAND / COLLECT`: parentesi, $x$ su entrambi i lati ($3x + 2 = x + 10$, $2(x-3) = 14$), riduzione a forma normale per grado.
     - **Equazioni complete di ogni tipo:** lineari, quadratiche **tutti i casi** ($b=0$ pura $x^2 - c = 0 \to \pm\sqrt{c}$, $c=0$ spuria $x(ax+b)=0$, completa $\Delta \gtrless 0$, doppia $\Delta=0$, impossibili e identità), **grado superiore / cubiche / biquadratiche / potenze $n$-esime** ($x^3 + 11 = 23 \to x = \sqrt[3]{12}$, $2x^3 = 25 \to x = \sqrt[3]{25/2}$, scomposizione di Ruffini/prodotti notevoli), **fratte** con Condizioni di Esistenza (C.E. $D(x) \neq 0$), **irrazionali** ($\sqrt{f(x)} = g(x)$ con C.E. + verifica radici estranee), **valore assoluto** ($|f(x)| = k$), **esponenziali & logaritmiche** ($a^{f(x)} = b$, $\log_a f(x) = c$).
     - **Disequazioni complete:** lineari con **inversione obbligatoria del verso** dividendo per negativi (`< 0` $\Rightarrow$ `>` ↔ `<`), **disequazioni di 2° grado e superiore** (studio del segno / parabola: valori esterni $x < r_1 \lor x > r_2$ vs interni $r_1 \le x \le r_2$), **fratte** ($N(x)/D(x) \gtrless 0$ con tabella dei segni), **sistemi di disequazioni** (intersezione di intervalli) e **valore assoluto**.
     - **Radici & Radicali veri (non solo quadrati perfetti!):** radice quadrata, cubica e $n$-esima ($\sqrt[n]{k}$), **semplificazione esatta di radicali** ($\sqrt{12} = 2\sqrt{3}$, $\sqrt[3]{16} = 2\sqrt[3]{2}$), razionalizzazione del denominatore ($1/\sqrt{2} = \sqrt{2}/2$), operazioni tra radicali, gestione segno pari ($\pm$, inesistente in $\mathbb{R}$ se $k < 0$) vs dispari ($\sqrt[3]{-8} = -2$), e approssimazione decimale esatta quando richiesta.
     - **Operazioni & Aritmetica robusta:** frazioni annidate, potenze negative/frazionarie ($a^{-n} = 1/a^n$, $a^{p/q} = \sqrt[q]{a^p}$), decimali/percentuali, PEMDAS arbitrario annidato, espansione e scomposizione polinomiale (prodotti notevoli, raccoglimenti, trinomio speciale).
     - **Auto-verifica neurale per sostituzione (`CHECK_SUB`):** prima di emettere la risposta finale dopo `|`, `MathNet` controlla coerenza (somma/prodotto radici, sostituzione, C.E.) bloccando subito errori tipo `x^2 - 1 = 0 -> -1, -1`.
1. **Proof-State World Model `(Contesto Γ, Obiettivo G)`:** invece di famiglie rigide di esercizi, ogni problema di qualsiasi ramo (aritmetica, algebra, insiemi, analisi, geometria, fisica) è rappresentato come stato formale `[Assiomi + Definizioni + Ipotesi + Lemmi dimostrati ⊢ Goal]`.
2. **Operatori Universali di Ragionamento (Forward + Backward Chaining in `DeltaNet`):**
   - `UNFOLD(def)` (espansione definizioni), `REWRITE(eq)` (riscrittura algebrica/strutturale), `INTRO` / `INSTANTIATE` / `WITNESS` (quantificatori `∀`/`∃`), `APPLY(lemma)` (ragionamento a ritroso per sotto-obiettivi!), `SPLIT_CASES`, `INDUCT`, `CONTRAPOSITIVE`, `CONTRADICT`, `COUNTEREXAMPLE(t)` e `DIM_CHECK` (analisi dimensionale fisica `[M, L, T, I, Θ]`).
   - **Core Concettuale su AST & Isomorfismi Strutturali (Math-JEPA + Universal Loops + Search guidata dal Verifier):** riconosce la stessa struttura logica anche cambiando simboli o dominio (es. linearità in algebra = derivate = integrali = circuiti lineari; transitività su `<` = `⊆` = divisibilità `|`).
3. **Domini Coperti:**
   - **Logica & Fondamenti:** quantificatori `∀`/`∃`, insiemi, funzioni (iniettive/suriettive/biiettive, inverse, composizione), relazioni d'equivalenza/ordine, invarianti/monovarianti, principio dei cassetti.
   - **Algebra & Analisi Avanzata:** congruenze $\mathbb{Z}/m\mathbb{Z}$, spazi vettoriali (basi, dipendenza lineare, nucleo/immagine, autovalori $2\times 2$), disuguaglianze (`AM-GM`, `Cauchy-Schwarz`), derivate composte (`sin/cos/exp/ln`, catena/prodotto/quoziente), ODE 1°/2° ordine, serie.
   - **Fisica Concettuale & Analisi Dimensionale:** verifica dimensionale prima del calcolo, cinematica 1D/2D, dinamica/attrito, conservazione energia e quantità di moto (urti), gravitazione, elettromagnetismo (Coulomb, Kirchhoff, Lorentz), termodinamica ($PV=nRT$, Carnot) e ottica/onde.

### B. I 5 Controlli Anti-Pappagallo Ad Hoc per le Dimostrazioni (impossibile memorizzare!)
1. **α-Renaming & Permutazione Simboli:** rinomina sistematica di variabili, funzioni e ordine delle ipotesi (`x,y,f → α,β,φ`) — il pappagallo crolla, il ragionatore concettuale mantiene la stessa accuratezza.
2. **Premise-Ablation & Distractor Trap:** rimozione chirurgica di una singola ipotesi necessaria (es. togliere $x > 0$ o la primalità di $p$) o aggiunta di ipotesi irrilevanti — il modello NON deve mai sparare *"QED!"* a memoria, ma rispondere **`IMPROVABLE / MANCA IPOTESI`**!
3. **False-Conjecture Adversarial Suite:** congetture "quasi vere" ma false (es. $n^2+n+41$ sempre primo, o $a \mid bc \Rightarrow a \mid b \lor a \mid c$ senza $a$ primo) — il modello deve **rifiutare la prova e produrre un controesempio esatto** (`n=40`, `a=6, b=2, c=3`).
4. **Alien-Axiom World Test (Anti-Memorizzazione Assoluto):** assiomi e operatori inventati al volo nel prompt (`★`, regole mai viste in nessun libro!) da cui derivare una proprietà usando *solo* quelle regole → misura al 100% deduzione pura zero-memorizzazione!
5. **Micro-Kernel Verificatore Passo-Passo (stile mini-Lean in training/GRPO, zero Python a inferenza):** ogni singolo passo viene controllato formalmente (`regola + premesse valide`); qualsiasi salto logico (*"è ovvio che..."*) azzera la ricompensa (`reward = 0`)!

### C. Upgrade Infrastruttura, Ottimizzazione Cloud & Dialogo `v12`
- **Kernel Triton chunkwise parallelo per `Gated DeltaNet`** (stile *FlashLinearAttention*): elimina il ciclo Python sequenziale da `128–256` iterazioni che su `v11-Pro` limita la RTX PRO 6000 Blackwell a `~46–55k tok/s` (`69–86%` GPU) → obiettivo **`150k+ tok/s`** (`~3×` più veloce / `3×` meno spesa cloud, abilitando `4k–8k` token nativi!).
- **Separazione CPU/GPU su Network Volume (Risparmio `~$5–8` a run):** costruire e impacchettare il corpus (`cloud_corpus_v11.py`, `~2,3h` su CPU pura) su un **Pod CPU economico (`~$0,15/h`)** collegato a un Network Volume, spegnerlo e accendere la GPU (`$2,69/h`) **solo** quando `pretrain_train.bin` + `pretrain_hq_anneal.bin` sono già pronti!
- **Training `MathNet` & `Brain` senza sprechi:** se `MathNet` gira in parallelo al corpus, proteggere sempre con lockfile `.mathnet_running`/`.mathnet_done`; conservare sempre sia il checkpoint SFT (`mathnet_v11.pt`) sia GRPO (`mathnet_v11_grpo.pt`) e selezionare automaticamente il migliore per `overall_acc`!
- **Pin esplicito `tokenizers==0.21.4` + `PIP_BREAK_SYSTEM_PACKAGES=1` + `assert tok.backend == "hf"`:** evita il silent fallback Python `(py)` causato da `tokenizers 1.0.0` (che raddoppiava il numero di token) e il blocco PEP 668 su Ubuntu 24.04.
- **Arricchimento SFT dialogo umano italiano naturale** per unire rigore dimostrativo/fisico a una conversazione ancora più fluida e umana.

---

## 6. Post-Mortem Empirico `NeuroSleep v11-Pro MAX` (Run Cloud `$35.90` — Risultati & Correzioni Obbligatorie per `v12`)

### A. Cosa ha funzionato in modo eccellente (`v11-Pro MAX` verificato su RTX 3050 4 GB)
- **Scaling & Stabilità del Core Token-Free (`227,2M` parametri):** pretraining completato su `1,442B` token (`11.000` step con 20% High-IQ Anneal) su RTX PRO 6000 Blackwell → `val_ppl = 14.1` (`val_lm = 2.6462`), `jepa = 0.486`, `bridge = 0.575`, **`concept_erank = 109.1`** (zero collasso dimensionale!).
- **`MathNetV11-Pro` (`50,4M` parametri, 100% DENSE, zero Python a inferenza):** **`84,45%`** medio su **82 famiglie matematiche/STEM** fino a 12 cifre (**55/82 al `100%`**); inferenza locale esatta verificata su decimali (`3,2*2 = 6.4`), determinanti (`det2 = 7`), logaritmi (`log_2 32 = 5`), fisica (`energia 10 kg, 4 m/s = 80 J`), derivate, integrali, complessi, modulare.
- **Impronta VRAM locale eccezionale:** entrambi i modelli caricati insieme in BF16 (`277,6M` totali) occupano solo **`0,59 GB` di picco VRAM** sulla RTX 3050 4 GB.
- **Obbedienza alla negazione & Onestà Epistemica (`AUROC = 1.000`, `ECE = 0.000` su `sft_test`):** `non risolvere 2+2`, `jujutsu kaisen`, `modulo di 43`, `3*pugno+2*cavolacci=tripoli` gestiti al `100%` senza allucinazioni né tool leak.
- **Routing `<TOOL>` avanzato:** il Brain SFT (`brain_v11.pt`) ha tradotto correttamente **15/16** prompt naturali di Analisi/Algebra Lineare/Complessi/Modulare/Fisica in comandi formali esatti; dopo il fix del prefill KV-cache al Turno 2 (`783cbb0`), il Brain copia fedelmente l'esito di `MathNet` nella risposta italiana (**8/8** sul test locale end-to-end).

### B. Errori Empirici Emersi dal Red-Teaming Utente & Fix Obbligatori in `v12`
Ogni problema emerso nei test reali con l'utente **NON deve ripetersi in `v12`**:
1. **Avvelenamento da Cronologia Multi-Turno (Multi-Turn History Poisoning):**
   - *Sintomo osservato:* concatenando 5 turni indipendenti (`come va?` → `chi sei?` → `cosa è la matematica?` → `2*x^3=25` → `1+1`), il modello perdeva focus sull'ultimo turno e a `quanto fa 1+1?` rispondeva `x^3 = 25/2` (la domanda del turno precedente!), mentre in single-turn rispondeva correttamente (`2`).
   - *Causa:* ~`98%` di `sft_train.jsonl` era a turno singolo, e in inferenza venivano incollati fino a 8 turni senza separatore `<END>` né training su cambi di argomento.
   - *Fix `v11` (GUI):* aggiunta checkbox `Memoria multi-turno` (spenta di default) in `dialogo_v11.py`.
   - *Fix strutturale `v12`:* **almeno il `30–40%` della SFT deve essere composto da vere conversazioni multi-turno (2–6 turni)**, includendo **sia** aggiornamenti dipendenti dallo stato (`DeltaNet` overwrite) **sia** cambi bruschi di argomento (`topic switch` in cui il modello DEVE ignorare i turni vecchi e rispondere solo all'ultimo `<USER>`), separando ogni turno con confine esplicito.
2. **Sbilanciamento SFT (`80%` Sintetico vs `20%` Italiano Naturale / Enciclopedico):**
   - *Sintomo osservato:* `come va?` rispondeva con il template di *"cosa sai fare?"*; `dove si trova roma?` rispondeva `"Simone ha 27 libri."` (contaminazione da template sintetici di entity-tracking); `cosa è la matematica?` entrava in loop definitorio (`"una funzione è una funzione..."`).
   - *Causa:* in `cloud_corpus_v11.py`, `650.000` righe SFT su `815.584` (`80%`) erano template sintetici relazionali/matematici contro solo `165.584` (`20%`) di dialogo/QA reale italiano, e in 6.000 step il modello ha visto solo `192k` esempi.
   - *Fix obbligatorio `v12`:* **invertire la proporzione SFT → `65–70%` dialogo umano italiano curato + QA enciclopedico (Wikipedia QA, spiegazioni chiare, conversazione multi-turno naturale), `30–35%` tool matematici & ragionamento relazionale** (con campionamento stratificato per fonte, così nessun template sintetico può mai schiacciare la chat naturale né far comparire *"Simone ha 27 libri"* su domande geografiche!).
3. **Pretraining Sotto-Soglia Chinchilla per `227M` Parametri:**
   - *Sintomo osservato:* conoscenza enciclopedica aperta ancora fragile (`1,44B` token visti su `227,2M` parametri ≈ `6,3` token/parametro, contro i `20+` token/parametro Chinchilla-optimal = `4,5B–6B` token).
   - *Fix obbligatorio `v12`:* grazie al **kernel Triton chunkwise per `DeltaNet` (`~3×` tok/s)** + **build del corpus su Pod CPU (`~$0,15/h`)**, allocare l'intero budget GPU a raggiungere **`>= 20` token/parametro** (es. `125M–150M` su `3,5B–4B` token oppure `227M` su `4,5B–5B` token).
4. **DPO Over-Optimization & Drift sui `<TOOL>`:**
   - *Sintomo osservato:* `1.500` step di DPO su sole coppie testuali (senza coppie `<TOOL>`) hanno portato `dpo_loss` a `0.0019` (`pref_acc=1.000` già allo step 200!), degradando la sintassi `<TOOL>` (corruzioni UTF-8 e loop `ide,ide,ide`) rispetto al checkpoint SFT puro (`brain_v11.pt`).
   - *Fix obbligatorio `v12`:* **DPO breve e regolare (`200–400` step con early-stop su `val_tool_syntax` + `pref_acc`)** includendo **almeno `40%` di coppie DPO con `<TOOL>...</TOOL><OBS>...</OBS>`** (chosen = comando esatto & grounding valido, rejected = comando corrotto o allucinato) e monitorando `KL divergence` dal modello SFT!
5. **Astensione su Matematica Fuori Dominio (`2*x^3=25`, `x^3+11=23`) & Collo di Bottiglia Simbolico (`x^2-1=0 → =10`):**
   - *Sintomi osservati:* (a) su equazioni cubiche fuori dominio (`2*x^3=25`, `x^3+11=23`), il Brain forzava `risolvi` alterando i numeri; (b) su espressioni compatte senza spazi (`x^2-1=0`), il collo di bottiglia `chunk_size=6 → slots=3` schiacciava `- 1 = 0` in `= 10` (`risolvi2 x ^ 2 = 10`); (c) in `agentic_v11.py`, quando la guardia di grounding bloccava il comando (`-> None`), il Brain ignorava `errore_comando` e inventava numeri falsi (`12 / 7`, `x = 1 e x = 1`); (d) in `MathNet`, `risolvi2` con termine $b = 0$ (quadratiche pure $x^2 - c = 0$, radici opposte $\pm \sqrt{c}$) era sotto-rappresentato (`-1 , -1` invece di `-1 , 1`).
   - *Fix `v11` applicato:* in `agentic_v11.py`, quando la guardia di grounding blocca un comando corrotto, il sistema ora si astiene onestamente invece di inventare numeri finti.
   - *Fix strutturali obbligatori `v12`:* (1) **Symbol-Copy Skip-Connection (Pointer-Copy)** dai token simbolici dell'Encoder agli span `<TOOL>` del Decoder — il ragionamento resta 100% Token-Free nei concetti, ma cifre e segni dentro `<TOOL>` vengono copiati senza perdita (`0%` corruzione `-1=0 → =10`!); (2) espandere `MathNet v12` a quadratiche pure ($b=0$), cubiche/grado superiore (`x^n = c`) e radicali, + SFT su `<OBS> errore_comando </OBS>` → auto-correzione o `<ABSTAIN>`.
6. **Checklist di Ingegneria Obbligatoria Prima di Ogni Run Cloud (`v12`):**
   - Test end-to-end locale obbligatorio che esegue **tutti** gli stage (`pretrain` + `sft` + `dpo` + `eval` in **BF16 puro** su entrambi i modelli `Brain` + `MathNet` + Turn-2 Decoder KV-cache prefill) prima di lanciare qualsiasi Pod GPU — elimina sul nascere bug come `BOS_ID` mancante o mismatch `Float vs BFloat16` nelle head di proiezione!
7. **4 Scoperte Aggiuntive dal Red-Teaming Utente (`risolvi x^2>4`, `derivata di log(x)`, `Bibbia / Verdi` multi-turno):**
   - **Attrattori Wikipedia di 2ª fascia (es. opere liriche):** filtrati i comuni (`Ferrara`), il secondo grande attrattore ripetitivo di Wikipedia IT sono gli stub di opere teatrali/liriche (*"La bibbia è un'opera teatrale in tre atti di Giuseppe Verdi..."*). In `v12`: **dedup/capping per pattern di apertura Wikipedia** (max N articoli per template *"è un comune" / "è un'opera" / "è un calciatore" / "è un asteroide"*) + pretraining Chinchilla-optimal su testo enciclopedico bilanciato!
   - **Shortcut Epistemico (`ep = 1.000` su parole italiane note ma fatti ignoti):** `epistemic_head` dava `0.00` solo su parole strane (`jujutsu kaisen`, `kokkode`) ma `1.000` su qualunque parola italiana nota (`bibbia`, `log(x)`) pur inventando tutto! In `v12`: **calibrare `epistemic_head` tramite self-consistency / log-prob verificata sul pretraining reale** (non solo parole inventate!), così il modello abbassa la confidenza anche su domande in italiano normale quando la propria conoscenza fattuale è incerta!
   - **Derivate di funzioni elementari + Grounding del Verbo/Operatore:** `derivata di log(x)` falliva perché `v11` derivava solo polinomi (`v12`: `ln/log, exp, sin, cos, tan, sqrt, catena, prodotto, quoziente`); `risolvi la x^2>4` ha chiamato `deriva2 x^2 > 4` perché la guardia controllava solo i numeri e non il verbo/relazione (`>` implica `disequazione`, MAI `deriva2`!).
   - **Auto-correzione conversazionale in multi-turno (`"strano, non era di Verdi"`, `"ma sei sicuro?"`, `"no"`):** in `v11` il Brain ricopiava all'infinito la propria allucinazione dal turno 1 mutandola (`bibbia → biella`, `Verdi → Luigi XIV`). In `v12`: inserire esplicitamente nella SFT multi-turno **dialoghi di contestazione/revisione epistemica** (quando l'utente segnala un errore, il modello riesamina e riconosce l'incertezza invece di ricopiare a pappagallo il turno precedente!).
8. **LA CAUSA ARCHITETTURALE RADICE DI `v11` (Scoperta Definitiva dal Red-Teaming: `Francia→luglio`, `Italia→unità`, `Titanic→ticeli`, `Bibbia→biella`, `3+3*34-5→sottrai 3 33`):**
   - *Diagnosi esatta:* in `v11` l'italiano generato è grammaticalmente perfetto (`val_ppl=14.1`), ma il Decoder **perde l'identità esatta delle entità e delle cifre del prompt** (`Francia`, `Italia`, `Titanic`, `Bibbia`, `3+3*34-5`, `x^2-1=0`)!
   - *Perché:* **disallineamento strutturale Pretrain vs SFT!** Durante tutto il Pretraining (`1,44B` token), il Decoder aveva una finestra locale **`dec_local_window = 32` token** che vedeva direttamente le ultime 32 parole — quindi per predire il testo dopo `"Francia"` o `"Titanic"` usava la propria finestra locale e **NON costringeva mai l'Encoder/Core (`chunk_size=6 → slots=3`) a preservare i nomi propri e le cifre esatte**! Poi in SFT, il prompt veniva passato SOLO all'Encoder mentre il Decoder partiva a finestra vuota (`W=0` sul prompt), ricevendo solo una "nebbia semantica" (*"paese europeo"* → `La luglio / Jena`, *"parola che inizia per ti-"* → `ticeli`, *"matematica con 3"* → `sottrai 3 33`)!
   - *In più:* ulteriori attrattori Wikipedia IT (*"è un film del 1975 diretto da..."*, *"è un manga scritto e disegnato da..."*) + sovra-ripetizione di pochi template SFT sintetici (*"Capisco, riposati un po'"*, *"non calcolo 10+4"*) che catturano prompt corti (`hai un cuore?`, `hai un quore?`).
   - **3 Fix Architetturali Obbligatori in `v12` (risolvono tutto alla radice!):**
     1. **Pretraining Allineato all'Inferenza (Split-Document Prefix→Suffix sul 50% degli step + `dec_local_window <= 4`):** metà degli step di pretraining passano il prefisso SOLO all'Encoder+Core e chiedono al Decoder di generare il suffisso da finestra vuota — costringendo l'Encoder e il Core Token-Free fin dal giorno 1 a preservare **al 100% entità, date (`1861`) e fatti**!
     2. **Doppia Cross-Attention Ibrida (Core Concettuale Token-Free + Banca Episodica Lossless / Pointer-Copy dal Prompt):** esattamente come corteccia semantica + indice episodico dell'ippocampo — tutto il ragionamento/world-model/pianificazione resta 100% Token-Free nel Core, mentre il Decoder può leggere senza perdita di bit i token verbatim del prompt (`Titanic`, `Francia`, `3+3*34-5`, `x^2-1=0`) → **`0%` distorsione di nomi e cifre**!
     3. **Zero template SFT sovra-ripetuti + Capping globale su tutti i template Wikipedia IT** (*comuni, opere liriche, film, manga, calciatori, asteroidi*) + controllo intento prima del tool (`dimmi un numero qualsiasi da 1 a 10` NON è un'operazione aritmetica!).
9. **Vincoli Negativi Conversazionali Generali & Conteggio Simboli/Caratteri (`v12`):**
   - *Sintomi osservati:* (a) `Malta → Malfa` e `degli addendi → deglifidenti` confermano al 100% la perdita di identità lessicale del collo di bottiglia `W=32` pretrain vs `W=0` SFT; (b) su `"non c'entra niente malfa"` e `"smettila di dire malfa"` in multi-turno, il modello ha continuato a ripetere `"Malfa"` per 3 turni (obbediva solo a `"non risolvere X"`, non a vincoli negativi generali di parola/argomento!); (c) su `"conta i simboli: +++++++++++"` e `"conta ................"` il tokenizer BPE fondeva simboli ripetuti e il modello ripeteva i puntini o emetteva `complesso mod2 +++++`.
   - *Fix obbligatori `v12`:* (1) **Simboli atomici nel tokenizer `v12`** (impedire il merge BPE di caratteri ripetuti come `+`, `.`, `-`, `*`, `?`, `!`, esattamente come le cifre `0..9`!); (2) **SFT su vincoli negativi generali di conversazione** (*"smettila di dire X"*, *"non usare la parola Y"*, *"cambia argomento"*) + **task procedurali di conteggio simboli/lettere/parole/occorrenze**!

---

> **Prossima Generazione:** l'intero progetto completo di **`NeuroSleep v12-Frontier (~600M)`** (Corpo Calloso Neurale `CorpusCallosumV12`, Pointer-Copy Lossless, Motore Algebrico Unificato, Proof-State World Model, Storia/Geografia/Chimica/Filosofia e Triton `DeltaNet`) è dettagliato in **[ROADMAP_V12.md](ROADMAP_V12.md)**.
