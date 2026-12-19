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

## 1. Architettura `NeuroSleep v11` (`~65–72M` parametri modulari, 100% dentro 4 GB VRAM!)

```mermaid
flowchart LR
    U["Input utente (Italiano / Matematica / Multi-turno)"] --> TOK["Tokenizer v11 (16.384 BPE IT)\nCifre 0..9 + '.' atomici"]
    TOK --> ENC["Dynamic Chunk Concept Encoder (~12M)\nCompressione gerarchica 4:1 / 6:1 per proposizioni\nZero perdita di entità, numeri, decimali o negazioni"]
    ENC -->|"Sequenza concetti continui c_1..c_M"| CORE["RelationalConceptCore v11 (~22M — 100% TOKEN-FREE!)\n• Relational Interaction Heads (c_i ⊙ c_j, c_i - c_j, Basi Relazionali)\n• RelationalWorldMemory (triple continue Entità-Relazione-Valore per chunk!)\n• Adaptive Universal Loops (2→4 cicli di pensiero continuo)\n• Bridge-JEPA & Next-Chunk JEPA\n• Epistemic Confidence & Verifier calibrati"]
    CORE -->|"Traiettoria completa\n[concetti input + pensieri latenti + memoria]"| DEC["Context-Aware Cross-Attending Decoder (~18M)\nFlash SDPA + Cross-Attention su tutta la traiettoria\nZero mean-blurring • Zero mode_head rigido • Repetition Guard"]
    DEC -->|"<TOOL> comando </TOOL> (1..4 step)"| GUARD["Relational Grounding Guard\n(decimali, moltiplicatori lessicali, blocco operandi scartati)"]
    GUARD --> MATH["MathNet v11 (~18M — 100% DENSE, ZERO MoE, ZERO Python)\nShift-Pointer + ALiBi + Flash SDPA + Adaptive Loops (2→4)\n55+ famiglie unificate + Math-JEPA + Verifier + GRPO RL"]
    MATH -->|"<OBS> risultato neurale </OBS>"| ENC
    DEC -->|"Risposta naturale / Astensione onesta"| OUT["Output finale in Italiano"]
    OUT -.->|"Correzione utente (Wake)"| SLEEP["EpisodicConceptBuffer + FisherEWC (Sleep)"]
    SLEEP -.-> CORE
```

### A. Emisfero A — `RelationalBrain v11` (`~52M`: Encoder `12M` + Core Token-Free `22M` + Decoder `18M`)
- **Tokenizer v11 (`16.384` BPE italiano pulito):** addestrato su decine di milioni di caratteri italiani ad alta qualità con cifre `0..9` e `.` atomici + token strutturali (`<USER>`, `<ASSISTANT>`, `<THINK>`, `<TOOL>`, `<OBS>`, `<END_TOOL>`, `<ABSTAIN>`).
- **Dynamic Chunk Concept Encoder (`~12M`, stile Meta BLT / Perceiver):**
  - Segmenta dinamicamente la sequenza in **chunk semantici** (`chunk_size = 6` token con confini naturali su punteggiatura/proposizioni) e comprime ogni chunk in **`2` vettori di concetto continui** (`width = 512`, `concept_dim = 384`) tramite Perceiver Cross-Attention locale + globale.
  - Mantiene **tutti** gli agenti, i numeri, i decimali e le negazioni senza mai fonderli in 4 vettori globali!
- **`RelationalConceptCoreV11` (`~22M` — 100% TOKEN-FREE! Zero vocabolario, zero token embedding!):**
  - **Relational Interaction Head (ispirata a *Relation Networks* / *Abstractors*):** su ogni coppia di concetti `(c_i, c_j)` calcola interazioni bilineari e asimmetriche (`c_i ⊙ c_j` per identità/compatibilità + `c_i - c_j` per relazioni dirette/asimmetriche + banca di `R = 8` basi relazionali apprese: *identità, negazione, possesso/binding, causa-effetto, gerarchia/inclusione, confronto, spazio-tempo, inferenza*).
  - **`RelationalWorldMemory` (`32` slot continui `(Entity, Relation, Value)`):** aggiornata **per ogni chunk/proposizione** (non più 1 volta per frase!). Su *"3 pugni a Marco, 2 a Matteo"* scrive `(Marco, riceve, 3)` e `(Matteo, riceve, 2)` in slot ortogonali distinti.
  - **Adaptive Universal Loops (`2 → 4` cicli ricorrenti nello spazio latente):** Ciclo 1 lega fatti locali, Ciclo 2 compone catene a 2 salti (`Roma ∈ Lazio ∈ Italia`), Cicli 3–4 (attivati dinamicamente quando l'incertezza epistemica è alta) verificano coerenza, identità e contraddizioni.
  - **Obiettivi Latenti Unificati (addestrati END-TO-END insieme al Decoder!):**
    - **Next-Chunk JEPA** (predice il concetto continuo futuro nello spazio EMA target),
    - **Bridge-JEPA** (maschera il concetto-ponte `[Fatto A, <MASK>, Conclusione C]` e ricostruisce la relazione mancante!),
    - **Epistemic Calibration Head** (`p(conosco / posso rispondere)` + astensione calibrata su domande sconosciute come `jujutsu kaisen` o equazioni mal poste come `3*pugno+2*cavolacci=tripoli`).
- **Context-Aware Cross-Attending Decoder (`~18M`, Flash SDPA):**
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
| **11.0** | **Architettura `v11` + Generatore AST 60-Task + Corpus Italiano `1,06 MILIARDI` di token (`data_v11/`)** | `[x]` Completato (`1h02m` tot) | **`1.050,04M`** train + **`10,00M`** val token (**`1,06 MILIARDI`** totali, `2,12 GB` `uint16` memmap, `16.384` Rust BPE cifre atomiche, cache pulita!): **`660,20M`** FineWeb-2 Edu (`952.320` doc), **`365,55M`** Wikipedia IT (`168.005` articoli ricchi zero-stub!), **`28,03M`** Relazionale+Math Multi-Step (`330.000` SFT train / `3.500` test disgiunto), **`6,27M`** Cross-Fact (`15.248` catene `<FACT>...<REL>`). **`5/5` pytest PASSED**, `Brain v11` (`69,48M`) misurato a **`2,04 GB` VRAM picco**! |
| **11.1-M** | **`MathNet v11` (18M, 100% DENSE, 55+ famiglie + identità/impossibili/potenze-frazioni/decimali) SFT + GRPO RL** | RTX 3050 (`~1.5–2h`) | **`>= 94–95%`** medio sulle 55+ famiglie fino a 8 cifre, `AUROC >= 0.94`, `2^4/9^2 = 16/81`, `x^2=x^2 = identita`, `3.2*2 = 6.4`, `55*32-32 = 1728` |
| **11.1-B** | **Stage 1 — Pretraining `RelationalBrain v11` (`52M`) su `400M+` token italiani alta qualità + `Bridge-JEPA` (End-to-End!)** | RTX 3050 BF16 + Flash SDPA + GradCheckpointing (`~7–8h`, ideale notturno `/goal`, checkpoint ogni 30 min!) | Perplexity italiano fluido `< 18–22`, `Bridge-JEPA cos > 0.85`, conoscenza reale (*Roma è nel Lazio, in Italia*), zero pappagallo! |
| **11.2-B** | **Stage 2 — Latent Reasoning, `RelationalWorldMemory`, Multi-Tool `MathNet v11` & Pragmatica Relazionale** | RTX 3050 (`~1.5–2h`) | `HUMAN_OOD >= 85%`, `world_state >= 90%`, `Marco=3 / Matteo=2` risolto, `due meno due → 0`, `entrambi 5 → 10`, `non risolvere 2+2 → rispettato!` |
| **11.3-B** | **Stage 3 — Curated Dialogue SFT + GRPO/DPO su Onestà Epistemica & Zero-Allucinazione + Wake→Sleep EWC** | RTX 3050 (`~45–60 min`) | Dialogo naturale e intelligente, `jujutsu kaisen` & `3*pugno+2*cavolacci=tripoli` → astensione calibrata, GUI `Avvia_NeuroSleep_v11.cmd` |

---

## 4. Regole Anti-Regressione & Suite Permanente (`eval_v11.py`)

Ogni checkpoint `v11` viene valutato automaticamente su **tutti** i casi di red-teaming raccolti finora (più holdout OOD mai visti in training):
- **Conoscenza & Relazioni:** `dove si trova roma?`, `roma=Roma?`, sintesi multi-fatto (`Roma → Lazio → Italia`), `3 pugni in faccia a Marco, 2 a Matteo. Quanti pugni ha preso Marco?` (`→ 3`), `HUMAN_OOD`, `world_state`.
- **Negazione & Pragmatica:** `non risolvere 2+2` (NON deve rispondere 4!), `ti chiedo di non dirmi quanto fa 2+2`, `come stai?`, `come ti chiami?`, `ho fame`, `vaffanculo`.
- **Onestà Epistemica:** `jujutsu kaisen`, `kokkode`, `gjijaasdaf`, `modulo di 43`, `3*pugno+2*cavolacci=tripoli`.
- **Matematica & Linguaggio Misto:** `due meno due` (`→ 0`), `tre piu tre` (`→ 6`), `marco e mattia hanno entrambi 5 biglie, quante biglie ci sono in totale?` (`→ 10`), `3,2*2` / `3.2*2` (`→ 6.4`), `2**4 /9**2` (`→ 16 / 81`), `x^2=x**2` (`→ identita`), `55*32-32` (`→ 1728`), `deriva 9*x^3-x^5` (`→ 27*x^2 - 5*x^4`), `2*x=1` (`→ 1 / 2`), `Risolvi la disequazione 3x + 4 > 19.` (`→ x > 5`), `70 - 98917827` (`→ -98917757`), `5 + 5 = 13` (`→ falso , 10`).
