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

## 5. Orizzonte `v12` — Matematica Concettuale Avanzata, Dimostrazioni Formali & Fisica

Obiettivi già fissati per la prossima generazione (dopo il completamento del training cloud `v11-Pro MAX`):
1. **Core Matematico Concettuale su AST & Invarianti (`MathNet v12`):**
   - Evolvere `MathNet` verso un Core che manipola **rappresentazioni concettuali di alberi AST, teoremi e trasformazioni simboliche** nello spazio latente (Math-JEPA + Universal Loops + Verifier calibrato), tenendo le cifre atomiche solo per l'input/output numerico esatto.
2. **Dimostrazioni Formali & Ragionamento Deduttivo Passo-Passo:**
   - **Dimostrazioni verificabili a passi:** induzione matematica (caso base → ipotesi induttiva → passo induttivo), dimostrazioni per assurdo (irrazionalità, divisibilità, parità), disuguaglianze algebriche (`AM-GM`, `Cauchy-Schwarz`), teoria dei numeri (congruenze, divisibilità, Euclide), deduzione naturale e logica del primo ordine con catena di lemmi espliciti (`ipotesi → lemma → regola → QED`) e **Verifier + GRPO RL** su correttezza di ogni singolo passo (o verifica stile mini-Lean/micro-prover!).
   - **Analisi & Algebra Avanzata:** regola del prodotto/catena/quoziente (`sin`, `cos`, `exp`, `ln`), equazioni differenziali elementari (`ODE` 1°/2° ordine), serie/sommatorie, autovalori $2\times 2$ e spazi vettoriali.
3. **Fisica Concettuale & Analisi Dimensionale:**
   - **Motore di Analisi Dimensionale e Unità (`[M, L, T, I, Θ]`):** il modello verifica fisicamente che le unità tornino prima di calcolare!
   - **Nuove aree di fisica:** cinematica 1D/2D (moto parabolico, accelerato, circolare), dinamica e piano inclinato / attrito, conservazione di energia e quantità di moto (urti elastici/anelastici), gravitazione universale, elettromagnetismo base (Coulomb, Ohm/Kirchhoff serie-parallelo, campo elettrico/magnetico, forza di Lorentz), termodinamica (gas ideali $PV=nRT$, primo principio, rendimento Carnot) e onde/ottica (Snell, lenti).
4. **Upgrade Dialogo & Kernel:**
   - **Kernel Triton chunkwise parallelo per `Gated DeltaNet`** (`~2×` più veloce su `4k–8k` token).
   - **Arricchimento SFT dialogo umano italiano naturale** per unire rigore matematico/fisico a una conversazione ancora più fluida e umana.
