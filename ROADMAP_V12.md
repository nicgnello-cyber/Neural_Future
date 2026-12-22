# NeuroSleep v12-Frontier (`~600M`) — Architettura, Corpo Calloso Neurale, Matematica Unificata & Conoscenza Multidisciplinare

> **Obiettivo:** Superare strutturalmente tutti i limiti empirici emersi in [ROADMAP_V11.md](ROADMAP_V11.md) (collo di bottiglia `W=32` vs `W=0`, corruzione cifre/entità `774→777` / `Titanic→ticeli`, sbilanciamento SFT `80%` sintetico, attrattori Wikipedia IT, assenza di multi-turno reale e matematica a scatole rigide) costruendo un sistema **Dual-Hemisphere Concept-Native da `~600M` parametri (`~2,2×` `v11`)** che gira ancora comodamente in **`~1,4 GB` VRAM (BF16)** sulla RTX 3050 4 GB locale!

---

## 1. Scala & Budget Parametri (`722,4M` Totali Verificati — 2,6× `v11`, `1,49 GB` VRAM BF16 locale!)

| Modulo | `v11-Pro MAX` | **`v12-Frontier` (Verificato)** | Ruolo | VRAM BF16 (RTX 3050) |
|---|---:|---:|---|---:|
| **`RelationalBrainV12` + `CorpusCallosumV12`** | `227,2M` | **`582,1M`** (`W=1280, D=768, H=16, 4 enc + 8 core + 8 dec, V=32.768`, di cui `Callosum = 9,2M`) | Linguaggio naturale, ragionamento concettuale Token-Free (`Gated DeltaNet` + Relational Attention + Multi-Horizon JEPA + Coconut), Pointer-Copy Lossless & Ponte Latente Bidirezionale | `~1,17 GB` |
| **`MathNetV12-Pro`** | `50,4M` | **`140,3M`** (100% DENSE, `W=896, H=14, 3 enc + 6 core + 4 dec, max_loops=4`) | Motore Algebrico Unificato, Proof-State World Model, Fisica & Chimica/Stechiometria (zero Python a inferenza) | `~0,28 GB` |
| **TOTALE SISTEMA** | **`277,6M`** | **`722,4M`** | **2,60× più grande di `v11`** | **`1,49 GB` picco misurato!** *(>2,5 GB liberi su RTX 3050 4 GB!)* |

> **Regola Chinchilla Obbligatoria (lezione da `v11`):**
> In `v11` un Brain da `227M` su soli `1,44B` token (`6,3 tok/param`) ha appreso grammatica perfetta (`val_ppl=14.1`) ma memoria fattuale fragile. Un **`Brain v12` da `~480M`** richiede **`8B–10B` token** (`~17–21 tok/param`) per consolidare davvero Storia, Geografia, Chimica, Filosofia e linguaggio fluido. Grazie al **kernel Triton chunkwise per `DeltaNet` (`~3×` più veloce)** + `torch.compile` + **Pod CPU separato (`~$0,15/h`) su Network Volume** per il corpus, questo pretraining diventa sostenibile anche su budget cloud contenuti (e riprendibile in più sessioni grazie a **WSD**).

---

## 2. Architettura `Brain v12` + `CorpusCallosumV12` (Addio al "Telefono Senza Fili"!)

### A. Soluzione alla Radice del Bug `Francia→luglio`, `Titanic→ticeli`, `774→777`
1. **Pretraining Allineato all'Inferenza (`Split-Document Prefix→Suffix` + `dec_local_window <= 4`):**
   - Sul **50% degli step di pretraining**, il documento viene diviso in `(Prefisso → Suffisso)`: il Prefisso entra **solo nell'Encoder + Core Token-Free** e il Decoder genera il Suffisso partendo da finestra locale vuota (`W=0` sul prefisso!).
   - Sull'altro 50% (autoregressivo continuo), `dec_local_window` scende da `32` a **`4`** (`<= chunk_size`).
   - Risultato: fin dal giorno 1 del pretraining, Encoder e Core sono **costretti** a trasportare fedelmente nomi propri, date (`1861`), luoghi (`Francia`, `Italia`, `Malta`) e fatti!
2. **Doppia Cross-Attention Ibrida (Corteccia Semantica Token-Free + Banca Episodica Lossless):**
   - **Stream A — Core Concettuale 100% Token-Free (`DeltaNet` Triton + Relational Attention + Coconut):** fa tutto il ragionamento, world-state tracking, pianificazione e decisione epistemica.
   - **Stream B — Banca Episodica / Pointer-Copy Lossless dal Prompt:** una *Copy-Attention differenziabile* diretta sui token grezzi dell'Encoder (zero compressione `6→3`) permette al Decoder di copiare verbatim entità (`Titanic`, `Malta`), cifre (`774`, `978`) e operatori (`x^2-1=0`, `3+3*34-5`) con **`0%` di errore di trascrizione**!
3. **Tokenizer `v12` con Simboli Ripetuti Atomici:**
   - Oltre alle cifre `0..9`, anche simboli e punteggiatura critica (`+`, `-`, `*`, `/`, `^`, `=`, `<`, `>`, `.`, `!`, `?`, `(`, `)`) restano **atomici (1 carattere = 1 token, zero merge BPE tipo `...` o `++++`)**, abilitando conteggio esatto di simboli/caratteri e parsing matematico pulito.

### B. Il Corpo Calloso Neurale (`CorpusCallosumV12` — Comunicazione Reale tra Emisferi)
1. **Verbi Unificati (zero fragilità sintattica):** il Brain usa solo pochi verbi universali (`risolvi`, `disequazione`, `calcola`, `radice`, `semplifica`, `deriva`, `integra`, `dimostra`, `fisica`, `chimica`, `conta`) passando l'espressione pulita copiata via Pointer-Copy — NON deve più indovinare grado 1 vs 2 vs 3 o `identita_eq`!
2. **Proiezione Latente Bidirezionale:**
   - **Brain → MathNet (`z_intent = W_B2M(h_brain)`):** passa l'intento contestuale nel Core di `MathNet` (*soluzioni reali vs complesse*, *approssimazione decimale*, *unità SI*, *spiegazione dettagliata*).
   - **MathNet → Brain (`z_math = W_M2B(h_math)` + CoT verificata + confidenza calibrata):** `MathNet` restituisce non solo il numero finale ma **i passaggi verificati** + lo **stato latente del proprio Verifier**, così il Brain può spiegare davvero i passaggi in italiano e "sentire" quando `MathNet` è incerto o fuori dominio.
3. **Controllo Intento + Verbo + Grounding:** la guardia controlla **sia** le cifre **sia** la coerenza verbo/operatore (`>`/`<` → `disequazione`, MAI `deriva2`; `"dimmi un numero da 1 a 10"` → NO tool aritmetico!).
4. **Stage 12.3 — Joint Dual-Hemisphere Fine-Tuning (Online con `MathNet` vivo nel loop!):**
   - `Brain` e `MathNet` si addestrano **insieme dal vivo**: reward positivo solo se `<TOOL>` produce il risultato esatto in `MathNet` e il Brain lo spiega correttamente; reward negativo + segnale di auto-correzione (`ERR_SYNTAX`, `ERR_OUT_OF_DOMAIN`, `ERR_MISSING_DATA`) su errori di verbo/cifre, così il Brain impara a **correggersi al Turno 2** o chiedere i dati mancanti!

---

## 3. `MathNet v12` (`~110M` DENSE) — Motore Algebrico Unificato, Dimostrazioni, Fisica & Chimica

### A. Motore Algebrico Unificato Passo-Passo (Priorità #1)
Stesse mosse di un matematico umano (`EXPAND / COLLECT`, `ISOLATE`, `FACTOR`, `QUADRATIC_FORMULA`, `NTH_ROOT`, `SIGN_STUDY`, `CHECK_SUB`):
- **Equazioni di ogni tipo:** parentesi e $x$ su entrambi i lati ($2(x-3)=x+4$), lineari, **quadratiche tutti i casi** ($b=0$ pura $x^2-c=0 \to \pm\sqrt{c}$, $c=0$ spuria, completa $\Delta \gtrless 0$, doppia, impossibile, identità), **cubiche e potenze $n$-esime** ($x^3+11=23 \to \sqrt[3]{12}$, $2x^3=25$, Ruffini/scomposizioni), **fratte** (con C.E. $D(x) \neq 0$), **irrazionali** ($\sqrt{f(x)}=g(x)$ con C.E. e scarto radici estranee), **valore assoluto** ($|f(x)|=k$), **esponenziali e logaritmiche**.
- **Disequazioni complete:** lineari con **inversione verso su negativi**, **2° grado e superiore** (parabola / studio del segno: esterni vs interni), **fratte** ($N(x)/D(x) \gtrless 0$, tabella dei segni), **sistemi di disequazioni** e **valore assoluto**.
- **Radici & Radicali veri:** radici quadrate, cubiche e $n$-esime ($\sqrt[n]{k}$), **semplificazione esatta di radicali** ($\sqrt{12}=2\sqrt{3}$, $\sqrt[3]{16}=2\sqrt[3]{2}$), razionalizzazione ($1/\sqrt{2}=\sqrt{2}/2$), segni pari ($\pm$, inesistente in $\mathbb{R}$ se $<0$) vs dispari ($\sqrt[3]{-8}=-2$), approssimazione decimale.
- **Operazioni & Analisi completa:** potenze negative/frazionarie ($a^{-n}, a^{p/q}$), frazioni annidate, decimali/percentuali, PEMDAS arbitrario, scomposizione polinomiale, **derivate e integrali di funzioni elementari e composte** (`ln/log, exp, sin, cos, tan, sqrt` + catena, prodotto, quoziente), **conteggio simboli/caratteri/sequenze**.
- **Auto-verifica per sostituzione (`CHECK_SUB`):** controlla somma/prodotto radici, sostituzione e C.E. prima della risposta finale dopo `|`.

### B. Proof-State World Model Universale + 5 Controlli Anti-Pappagallo Ad Hoc
- Stato formale `(Contesto Γ, Obiettivo G)` con operatori universali (`UNFOLD`, `REWRITE`, `INTRO/WITNESS`, `APPLY`, `SPLIT_CASES`, `INDUCT`, `CONTRAPOSITIVE`, `CONTRADICT`, `COUNTEREXAMPLE`, `DIM_CHECK`).
- **5 test anti-pappagallo obbligatori:** (1) $\alpha$-renaming & permutazione simboli; (2) Premise-Ablation (`IMPROVABLE / MANCA IPOTESI`); (3) False-Conjecture con controesempio esatto; (4) **Alien-Axiom World Test** (assiomi inventati `★`, zero memorizzazione); (5) Micro-Kernel Verificatore passo-passo in training/GRPO (zero Python a inferenza).

### C. Fisica, Chimica Quantitativa & Valutazione Spaziale 2D/3D (`spaziale`)
- **Fisica:** analisi dimensionale `[M, L, T, I, Θ]`, cinematica 1D/2D, dinamica/attrito, energia & quantità di moto (urti), gravitazione, elettromagnetismo (Ohm, Coulomb, Kirchhoff, Lorentz), termodinamica ($PV=nRT$, Carnot), ottica/onde.
- **Chimica di Base (calcolo esatto + teoria):** tavola periodica ($Z$, massa molare, gruppi/periodi), moli ($n=m/M$), concentrazione/molarità ($M=n/V$), diluizioni ($C_1V_1=C_2V_2$), pH acidi/basi forti, bilanciamento stechiometrico di reazioni semplici e resa percentuale.
- **Valutazione & Ragionamento Spaziale 2D/3D (`spaziale`):**
  - **Composizione & inversione cardinale/topologica 2D/3D** (`nord/sud/est/ovest`, `sopra/sotto`, `dentro/fuori`) + **trappola anti-pappagallo di sottodeterminazione spaziale** (`a nord b ; c nord b -> a ? c` = `non_determinabile`!).
  - **Navigazione egocentrica su griglia 2D** `(x, y, direzione)` con rotazioni `destra/sinistra`, passi `avanti` e distanza finale.
  - **Trasformazioni geometriche 2D** (rotazioni $90^\circ/180^\circ/270^\circ$ orario/antiorario e riflessioni su `asse_x`/`asse_y`).
  - **Incastro / Contenimento 3D (`scatola`):** stabilire se un oggetto $(l, w, h)$ entra in una scatola $(L, W, H)$ anche ruotandolo in 3D (`entra` / `non_entra`).
  - **Ponte Geo-Spaziale su Mappa 2D Reale (`GEO_MAP_COORDS_IT`):** collega la valutazione spaziale alla geografia reale con coordinate esatte di Stati europei/mediterranei e regioni italiane (*"l'Italia sta a sud dell'Austria e a nord della Libia"*, *"la Francia sta a ovest dell'Italia"*, *"la Lombardia sta a nord della Sicilia"*), generando relazioni dirette, inverse e deduzioni multi-hop prive di contraddizioni!

---

## 4. Nuovi Domini di Conoscenza Curati & Corpus `v12` (`8B–10B` Token Puliti)

### A. I 7 Pilastri Umanistico-Scientifici & Linguistici (Bilanciati per `~582M` — Zero "Minestrone"!)
- **Principio guida di capacità:** i principi/leggi (**Matematica, Logica, Fisica, Chimica, Biologia, Filosofia, Grammatica**) si comprimono benissimo e generano infinite risposte esatte; i fatti storici/geografici minuti invece collidono nei pesi. Quindi **alta profondità sui principi**, **essenzialità pulita (zero minestrone) su Storia e Geografia**, e **astensione calibrata** sui dettagli oscuri!
1. **Grammatica, Ortografia & Stile Italiano Curato (per scrivere bene e capire la struttura profonda della frase!):**
   - Le **3 analisi complete dell'italiano** applicate **direttamente agli stessi testi reali del corpus (Paired Text ↔ Structural Parse!)**:
     - **Analisi grammaticale** (morfologia: parti del discorso, coniugazioni, tempi/modi inclusi congiuntivo e condizionale);
     - **Analisi logica** (soggetto, predicato verbale/nominale, attributi, apposizioni e complementi — insegna al Core chi compie e chi subisce l'azione, potenziando l'*entity binding*!);
     - **Analisi del periodo** (proposizione principale, coordinate e subordinate causali/finali/relative/concessive/ipotetiche esplicite e implicite — insegna al Core la struttura logica e causale delle frasi complesse!).
   - **Allineamento Multi-Vista sul medesimo testo (`<TEXT> ... <REL> <PARSE> ... </PARSE>`):** sul **`12%`** del pretraining/anneal (su frasi reali di **Storia, Geografia, Chimica, Biologia, Matematica, Fisica, Filosofia e dialoghi** — generate offline su Pod CPU via parser UD italiano `spaCy it_core_news_lg`, **zero librerie a inferenza!**), il modello vede **insieme** il testo originale con i suoi tag di dominio e la relativa analisi grammaticale/logica/del periodo racchiusa in `<PARSE>...</PARSE>`. In questo modo **Bridge-JEPA** allinea superficie e struttura sintattica nello stesso spazio concettuale, mentre il tag isolato `<PARSE>` impedisce al modello di emettere analisi grammaticali non richieste durante la chat normale (ma gli permette di eseguirle su richiesta su qualsiasi frase!).
   - Concordanze genere/numero, articoli/apostrofi (*un'amica* vs *un amico*, *qual è* senza apostrofo), ortografia (*cuore* vs *quore*), punteggiatura e riformulazioni (stop a tautologie tipo *"un manga di genere manga"* o *"una funzione è una funzione"*).
   - Task SFT di **correzione e riscrittura stilistica** (*frase sgrammaticata/ripetitiva → italiano pulito e naturale*) + **filtro anti-traduzioni automatiche scadenti** (elimina calchi come *"il metodo è la seguente"*!).
2. **Macro-Storia Essenziale (~200–400 grandi snodi, NO enciclopedia infinita di battaglie/biografie minori!):**
   - Epoche, cause→effetti e date chiave (Impero Romano 476 d.C., Medioevo, Rinascimento, 1492, Rivoluzione Francese 1789, **Unità d'Italia 1861**, 1ª/2ª Guerra Mondiale, Costituzione 1948, Guerra Fredda), collegati via `<REL>` (`causa <REL> evento <REL> conseguenza`); sui dettagli minori il modello si astiene onestamente.
3. **Geografia Essenziale (Stati, Capitali, Regioni Italiane, Continenti, Grandi Fiumi/Mari/Montagne):**
   - Copertura pulita e ad alta ripetizione di geografia principale (*Francia → Europa occidentale, Parigi*; *Italia → Europa meridionale, Roma*; *Malta → Mediterraneo, La Valletta*), **eliminando il rumore degli 8.000 micro-comuni**!
4. **Chimica di Base:**
   - Struttura atomica, tavola periodica, legami (ionico, covalente, metallico, a idrogeno), stati della materia, acidi/basi, reazioni redox e chimica organica introduttiva — collegata via `<REL>` ai relativi esercizi di stechiometria in `MathNet v12`.
5. **Biologia (Cellula, Genetica, Evoluzione & Corpo Umano):**
   - Cellula procariote vs eucariote e organelli (nucleo, mitocondri, cloroplasti, ribosomi), **DNA, RNA e sintesi proteica** (trascrizione e traduzione), **mitosi vs meiosi**, **fotosintesi clorofilliana vs respirazione cellulare**, genetica mendeliana (genotipo/fenotipo, alleli dominanti/recessivi), evoluzione per selezione naturale (Darwin), ecosistemi e principali apparati del corpo umano (nervoso, circolatorio, respiratorio, immunitario) — collegati via `<REL>` per confronti contrastivi e relazioni causa→effetto!
6. **Matematica Discorsiva & Concettuale (oltre ai calcoli formali di `MathNet`!):**
   - Spiegazioni chiare in italiano di funzioni, limiti, derivate (pendenza della tangente / tasso di variazione), integrali (area sotto la curva), principi di equivalenza di equazioni/disequazioni, numeri primi, teorema di Pitagora, probabilità e logica — eliminando per sempre risposte circolari come *"una funzione è una funzione..."*.
7. **Filosofia (Storia della Filosofia, Logica & Filosofia della Scienza):**
   - Presocratici, Socrate, Platone, Aristotele, Stoicismo/Epicureismo, Agostino/Tommaso, Cartesio, Spinoza, Locke, Hume, Kant, Hegel, Schopenhauer, Nietzsche, Popper, Kuhn — impacchettati via `<REL>` per **confronti dialettici** (`Razionalismo <REL> Empirismo <REL> Criticismo Kantiano`), ideali per il Core Relazionale!

### B. Pulizia Corpus & Controllo Anti-Attrattore Wikipedia IT
- **Capping globale su TUTTI i template ripetitivi di Wikipedia IT:** tetto massimo rigido per pattern di apertura (*"è un comune italiano"*, *"è un'opera teatrale/lirica"*, *"è un film del..."*, *"è un manga scritto e disegnato da..."*, *"è un calciatore..."*, *"è un asteroide..."*, *"è una frazione..."*) → **zero allucinazioni tipo "Ferrara", "opera di Verdi", "film del 1975", "manga di Mihoko Nobumoto"**!
- **Fonti di qualità alta:** Wikipedia IT curata (articoli lunghi su Storia, Geografia, Chimica, Filosofia, Scienze, Letteratura) + FineWeb-Edu IT filtrato (score alto) + manuali/testi educativi STEM & umanistici + FineMath-4plus/OpenWebMath + Multi-Hop Cross-Fact su tutti i domini.

---

## 5. SFT, Dialoghi Botta e Risposta, Calibrazione Epistemica Reale & DPO Sicuro (`v12`)

1. **Inversione del Mix SFT (`65–70%` Reale/Conversazionale/Enciclopedico vs `30–35%` Formale/Tool):**
   - **Dialoghi "Botta e Risposta" in italiano naturale (Priorità conversazionale!):** ampio corpus di scambi rapidi, spontanei e realistici (saluti, chiacchiera quotidiana, domande informali/ironiche tipo *"hai un cuore?"*, *"io sono tuo padre"*, *"sono una seppia"*, richieste di chiarimento, risposte brevi e dirette) da fonti di dialogo umano italiano curato (OASST IT, Aya IT, dialoghi naturali/narrativi puliti filtrati da burocratese e calchi), così il modello parla con **ritmo umano naturale** invece di rispondere in stile voce Wikipedia!
   - Campionamento **stratificato per fonte** (mai più 80% template sintetici che schiacciano la chat e producono *"Simone ha 27 libri"* o *"Ora hai 778 chiavi"*!).
   - Zero frasi prefabbricate ripetute migliaia di volte (`"Capisco, riposati un po'"`, `"non calcolo 10+4"`): alta diversità stilistica e risposte concise e naturali.
2. **Vero Multi-Turno (`30–40%` dell'intera SFT, 2–6 turni di botta e risposta):**
   - **Aggiornamenti di stato (`DeltaNet` overwrite)** + **cambi bruschi di argomento (`topic switch`)** dove il modello DEVE ignorare i turni vecchi;
   - **Dialoghi di contestazione & auto-correzione epistemica** (`"ma sei sicuro?"`, `"strano, non era di Verdi"`, `"no, hai sbagliato"`) → il modello riesamina e riconosce l'errore/incertezza invece di ricopiare l'allucinazione;
   - **Vincoli negativi generali di conversazione** (`"smettila di dire X"`, `"non usare la parola Y"`, `"non risolvere Z"`).
3. **Calibrazione Epistemica Reale (Addio Shortcut `ep=1.000` su Parole Italiane!):**
   - Addestrare `epistemic_head` usando **self-consistency / log-prob reale del modello pre-addestrato su domande vere in italiano** (Storia, Geografia, Chimica, Filosofia, Cultura Generale): se il modello sbaglia o oscilla tra risposte diverse, target `answerable = 0` → impara a dire *"Non ne sono sicuro / Non ho informazioni affidabili"* **anche su parole italianissime** come `"Bibbia"` o `"Titanic"` se non conosce davvero il fatto!
4. **DPO Breve & Protetto (`200–400` step, early-stop):**
   - Almeno **`40%` di coppie DPO con `<TOOL>...</TOOL><OBS>...</OBS>`** (chosen = comando esatto & grounding valido, rejected = cifra/verbo corrotto), monitorando `KL divergence` e `val_tool_syntax` per evitare il drift visto a 1.500 step in `v11`.

---

## 6. Infrastruttura Cloud & Regole di Ingegneria (`v12`)

1. **Kernel Triton Chunkwise per `Gated DeltaNet`** (`~3×` throughput → `~90k–120k tok/s` su 1× GPU Blackwell/Hopper, abilitando `4k–8k` contesto nativo!).
2. **Separazione CPU/GPU su Network Volume:** build & Graph-Packing del corpus `8B–10B` su Pod CPU economico (`~$0,15/h`), GPU accesa **solo** per il training vero.
3. **Gate di Verifica Locale Obbligatorio (RTX 3050 4 GB, `$0` cloud):** prima di lanciare qualsiasi Pod cloud, **tutta** la pipeline `v12` (`pretrain` + `split-pretrain` + `sft` + `joint-callosum` + `dpo` + `math` + `eval` in **BF16 puro** su entrambi gli emisferi + suite dei 5 test anti-pappagallo + test Pointer-Copy `774+978` / `x^2-1=0`) deve passare al **100%** in locale!
