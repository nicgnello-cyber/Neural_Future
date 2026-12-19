# NeuroSleep — Visione, Architettura & Roadmap di Frontiera

> **Documento vivo di riferimento su GitHub (`main`).**  
> Ogni nuovo stage o versione **DEVE** rispettare la visione, l'architettura e tutte le regole anti-regressione elencate qui, così nessuna capacità già conquistata (da `v6/v7` a `v10+`) viene mai persa o dimenticata.

---

## 0. Obiettivo: Superare la Frontiera & Come è Fatto il Modello

### La nostra missione (superare la frontiera)
Non stiamo costruendo "l'ennesimo mini-GPT" che indovina il prossimo token uno dopo l'altro sperando di azzeccare un ragionamento.  
L'obiettivo di **NeuroSleep** è **superare la frontiera dei modelli compatti** (`~56,6M` parametri addestrabili su una singola GPU laptop da 4 GB!) dimostrando che un'architettura biologicamente ispirata, modulare e priva di trucchi può combinare **5 pilastri di frontiera**:

1. **Pensiero 100% Token-Free nello spazio dei concetti:** il nucleo di ragionamento non manipola parole/token, ma **vettori di concetto continui** strutturati per ruoli semantici (`chi / cosa fa / su cosa / polarità`).
2. **JEPA unificata su Linguaggio + Matematica:** predizione nello spazio latente (Joint-Embedding Predictive Architecture) sia su paragrafi testuali (`Masked-Span Text-JEPA`) sia su trasformazioni matematiche (`Latent-Step` + `Algebraic-Equivalence Math-JEPA`, es. `a+b ↔ b+a`, `2x+4=10 ↔ x+2=5`).
3. **Calcolo neurale esatto 100% Denso + Auto-Verifica Calibrata:** un emisfero matematico compatto, 100% denso (zero MoE, zero calcolatrici Python a inferenza!), che ragiona con puntatori di cifra (`Shift-Pointer + Universal Loops`), verifica la propria risposta (`AUROC > 0.97`) e sceglie il miglior ragionamento via Best-of-N neurale.
4. **Onestà epistemica (Calibrazione OOD & Astensione):** sapere quando una domanda è senza senso, incompleta o fuori conoscenza — abbassare la confidenza e chiedere chiarimenti invece di allucinare con `conf=1.00`.
5. **Apprendimento Continuo Wake → Sleep:** raccogliere le correzioni reali dell'utente durante la veglia (`EpisodicConceptBuffer`) e consolidarle offline durante il "sonno" proteggendo la memoria esistente (`FisherEWC`).

### Architettura Dual-Hemisphere (`NeuroSleep v10`, `56,61M` parametri totali)

```mermaid
flowchart LR
    U["Input utente (Italiano / Matematica)"] --> ENC["ConceptEncoder v10 (11.77M)\n4 slot ruoli + mode_head + ood_head"]
    ENC -->|"mode=INCERTO / ood basso"| REF["Astensione calibrata\n(chiede chiarimento)"]
    ENC -->|"z_slots (4 x 256)"| CORE["PredictiveConceptCore v10 (17.16M)\n100% TOKEN-FREE\nWorldStateMemory (24 slot) + Text-JEPA\n+ Verifier + tool_head + Best-of-N"]
    CORE -->|"tool_head / BOS_FORMAL"| GUARD["Grounding Guard\n(blocca operandi inventati)"]
    GUARD --> MATH["MathNet v10 (13.28M, 100% DENSE)\nShift-Pointer + ALiBi + Universal Loops\nMath-JEPA + Verifier post-'|' + Best-of-N"]
    MATH -->|"OBS: risultato neurale"| ENC
    CORE -->|"concetto finale"| DEC["ConceptDecoder v10 (14.40M)\nMode-Conditioned + CopyBank v2"]
    DEC --> OUT["Risposta finale in Italiano"]
    OUT -.->|"Correzione utente (Wake)"| SLEEP["EpisodicConceptBuffer\n+ FisherEWC (Sleep)"]
    SLEEP -.-> CORE
```

#### Emisfero A — `ConceptBrain v10` (`43,33M`: linguaggio, memoria, ragionamento & orchestrazione)
- **`ConceptEncoderV10` (`11,77M`):** legge il testo italiano (BPE `8.192` token con cifre `0..9` atomiche) e lo comprime in **`K=4` slot concettuali ortogonali** (`Slot 0 = agente`, `Slot 1 = azione`, `Slot 2 = target`, `Slot 3 = polarità`), stimando anche la modalità (`CHAT / RAGIONAMENTO / MATE / CONOSCENZA / NARRATIVA / INCERTO`) e la confidenza in-distribution (`ood_head`).
- **`PredictiveConceptCoreV10` (`17,16M` — 100% TOKEN-FREE):** non possiede alcun embedding di vocabolario! Evolve la traiettoria di concetti tramite `Next-Concept JEPA`, `Rectified Flow`, `Masked-Span Text-JEPA` (su blocchi da 6 frasi), una **`WorldStateMemory` a 24 slot con gate** per tracciare lo stato delle entità nel tempo, `tool_head` (decide autonomamente quando invocare `MathNet`), `stop_head` e `Verifier` calibrato con anti-loop.
- **`ConceptDecoderV10` (`14,40M`):** verbalizza i concetti continui in italiano moderno (`BOS_TXT`, condizionato sulla modalità e sopprimendo `NARRATIVA` in chat) oppure in comando formale per l'emisfero matematico (`BOS_FORMAL`), supportato da **`CopyBank v2`** (copia fedele di numeri e nomi propri preservando la molteplicità, es. `5 + 5`).

#### Emisfero B — `MathNet v10` (`13,28M` — 100% DENSE, ZERO MoE, ZERO Python a inferenza)
- Vocabolario simbolico retrocompatibile da **`130` token** (`0..116` v7 + `117..129` v10), cifre `0..9` atomiche e separatore `,` automatico tra operandi numerici adiacenti.
- Blocchi **`Shift-Pointer Bookmark + ALiBi`** con **`Universal Loops` (`core_loops=2`)** e KV-cache statica bit-exact.
- Addestrato con **CoT algoritmici espliciti** (colonne cifra-per-cifra con riporto, divisione lunga esplicita, algebra simbolica, SAT/DPLL, FOL, derivate, 2° grado, fisica) + **Latent-Step & Algebraic-Equivalence Math-JEPA** + **Verificatore interno con pooling post-`|`** + **GRPO RL** (oracolo usato esclusivamente in training/audit, mai a inferenza).

---

## 1. Stato degli Stage (`NeuroSleep v10`, `56,61M` parametri modulari)

| Stage | Componente | Stato | Metriche reali / Output |
|---|---|---|---|
| **10.0** | **Corpus `data_v10/`** (`8.192` BPE, 6 modalità taggate, Wikipedia IT, 19 libri full 6-frasi, GSM8K `TOOL:/OBS:`, `data_raw_it/conoscenza/`) | `[x]` Completato | `78.264` train chains, `36.577` cluster, `5.703` test, `64.622` formal pairs, `0` overlap, `0` leak, `4/4` pytest |
| **10.1-M** | **`MathNet v10` Stage 1 + 1.5 + 1.6** (`13,28M` 100% DENSE, 27 famiglie, Math-JEPA + Algebraic-Equivalence + Verifier post-`|` + `,` SEP) | `[x]` Completato | `91,7%` greedy (6 cifre), `AUROC=0.975`, `ECE=0.075`, `18/27` al `100%` (`runs/v10_mathnet/seed-1_final/mathnet_v10.pt`) |
| **10.2-M** | **`MathNet v10` Stage 2 — GRPO RL** (verificato da oracolo solo in training, Best-of-2 neurale) | `[x]` Completato | **`92,59%`** overall, **`AUROC=0.9773`**, **`ECE=0.0726`**, **`21/27` al `100%`** (`mathnet_v10_grpo.pt`) |
| **10.1-B** | **`ConceptBrain v10` — Phase 10.1 (`Encoder`)** (`11,77M`, 4 slot ortogonali, Semantic Roles, Mode/OOD, CopyBank v2, `BOS_FORMAL`) | `[x]` Completato | `4.500` step (`29m`), `rec=0.0018`, `erank=32.2`, `role_cos=0.722` (`runs/v10_brain/seed-1/encoder_v10.pt`) |
| **10.2-B** | **`ConceptBrain v10` — Phase 10.2 (`Core` 100% Token-Free)** (`17,16M`, Next-Concept JEPA, Masked-Span Text-JEPA, `WorldStateMemory` 24 slot, `tool_head`, Verifier calibrato) | `[x]` Completato | `5.500` step (`1h07m`), **`AUROC=0.904`**, **`ECE=0.067`** (`pos=0.788, neg=0.202`, `n=420`), `span_cos=0.89–0.91`, `dir_cos=0.87–0.88` (`core_v10.pt`) |
| **10.3-B** | **`ConceptBrain v10` — Phase 10.3 (`Decoder`)** (`14,40M`, mode-conditioned + CopyBank v2 + `BOS_FORMAL` -> `world_model_v10.pt`) | `[x]` Completato | `3.600` step (`12m42s`), `loss=0.0161` -> `runs/v10_brain/seed-1/world_model_v10.pt` |
| **10.3b** | **Rifinitura `ConceptBrain v10.1`** sul corpus potato `v10.1` (zero catene PAWS-X, zero comuni Ferrara in `wiki_it`, `chat_identity=64`, `4.500` nuovi problemi matematici vari + `BOS_FORMAL` 52 famiglie) | `[x]` Completato | `Core CAL`: **`AUROC=0.938`**, **`ECE=0.033`** (`pos=0.789, neg=0.163`, `n=420`); `HUMAN_OOD=53,3%`, `Mode=99,0%`, `BOS_FORMAL neg=99,1%`. Risolti live: **`70 - 98917827 = -98917757`**, **`294389 - 57 = 294332`**, **`calcola (3+5)*2 = 16`**, **`disequazione 3x+4>19`**, zero Ferrara/PAWS-X/Tolstoj! |
| **10.4-M** | **`MathNet v10-Full` (52 famiglie unificate `v7+v10` + `max_digits=8` + `dividi` lungo esplicito + 9 forme PEMDAS + `x` su entrambi i lati)** | `[x]` Completato (`4.500` step) | **`83,3%`** medio su tutte e **52** le famiglie (`n=312`, 8 cifre!), **`AUROC=0.895`**, **`ECE=0.087`**, **`29/52` al `100%`**, **`40/52` tra `83–100%`**, **`dividi` `20% -> 83,3%`** (`532537/66 -> 8068, 49`), **`modulo=100%`**, **`somma/sottrai 8 cifre=100%`**, **`risolvi=100%`** (`runs/v10_mathnet/seed-1_full52/mathnet_v10.pt`) |
| **10.4b-M** | **Polish mirato `MathNet v10-Full` (52 famiglie + nuovi formati duri)** (`deriva` grado `1..9`, `calcola` 13 forme, `dividi` corto/`a<b`, `risolvi` frazioni proprie, `decimale` senza spazi) | `[x]` Completato (`3.500` step) | **`87,5%`** medio su **52** famiglie (`273/312`, 8 cifre!), **`AUROC=0.899`**, **`ECE=0.095`**, `ce=0.0176`, **`28/52` al `100%`**, **`41/52` tra `83–100%`**. Salti: `decimale` `0→66,7%`, `sistema` `33→66,7%`, `disequazione` `50→66,7%`, `valuta` `33→83,3%`, `deriva 1..9 = 83,3%`, `risolvi2 = 100%`! |
| **10.5b/c** | **Co-adattamento `ConceptBrain v10.2` (`Encoder + Core + Decoder` sincronizzati)** + priorità comandi simbolici puri prima del gate `INCERTO` + CopyBank non-numerico mascherato in `CHAT` | `[x]` Completato (`1.800` step) | `Mode Acc = 95,3%` (`MATE=97,0%`, `RAGIONAMENTO=94,5%`), `HUMAN_OOD = 53,3%` (`60%` semantico), `E2E_TEST_SYNTH = 50,0%` (`syllogism=100%`, `causal=95%`). Live risolti: **`ho 33 euro, ne guadagno 56 → 89`**, **`ho 55 cavoli, ne perdo 3 → 52`**, **`deriva 9*x^3-x^5 → 27*x^2 - 5*x^4`**, **`2*x=1 → 1 / 2`**, **`dividi 55 3 → 18 , 1`**, **`dividi 33 56 → 0 , 33`**, **`Risolvi la disequazione 3x+4>19 → x > 5`**, **`modulo di 43`** (spiega che servono 2 numeri!), **`kokkode`** (`ood=0.00`)! |
| **10.6** | **Prossimo (`v10.3`): GRPO 52-task su `MathNet` + Pulizia corpus `CHAT` conversazionale + Binding Entità-Quantità** | `[ ]` Prossimo | 1) GRPO RL sulle 52 famiglie (`87,5% → 93%+`, es. `calcola 55*32-32 = 1728`, `soddisfa`, `sequenza`); 2) Separare i `7.142` prompt istruzionali di `camoscio_it/alpaca_it` dalla modalità `CHAT` (che oggi inquinano `come ti chiami?` / `ho fame`) introducendo vero dialogo italiano colloquiale; 3) Rinforzare `Entity-Attribute Binding` (`3 pugni a Marco, 2 a Matteo → 3`) in `WorldStateMemory`. |

---

## 2. Registro Obbligatorio delle 52 Famiglie Matematiche & Logiche (`MathNet`)

> **Regola ferrea:** ogni nuova versione di `MathNet` deve coprire **tutte e 52** queste famiglie (mai regredire su capacità già presenti in `v6/v7`!). Tutti i 130 token (`0..116` v7 + `117..129` v10) restano retrocompatibili.

### A. Aritmetica & Teoria dei Numeri (13 — v10)
- [x] `somma` (colonna cifra-per-cifra con riporto `r`, fino a 8 cifre + edge cases — `100%`)
- [x] `sottrai` (segno + colonna cifra-per-cifra con prestito `r 1`, fino a 8 cifre — `100%`)
- [x] `moltiplica` (cifra-per-cifra / somme parziali cumulative — `83,3%–100%`)
- [x] `dividi` (**`20% -> 83,3%`!** CoT esplicito `rem / b = qd ; qd * b = prod ; rem - prod = new_rem`, es. `532537 / 66 -> 8068 , 49`)
- [x] `confronta` (confronto lunghezza-cifre prima — `100%`)
- [x] `modulo` (resti euclidei — **`100%`**!)
- [x] `ass` (valore assoluto — `100%`)
- [x] `potenza` (`100%`)
- [x] `radice` (radice intera — `100%`)
- [x] `mcd` (`83,3%`)
- [x] `mcm` (`100%`)
- [x] `primo` (`100%`)
- [x] `fattorizza` (`100%`)

### B. Algebra, Espressioni, Verifica & Calcolo (12 — v10 + v6/v7)
- [~] `calcola` (espressioni PEMDAS ampliate a 9 forme incl. `(a+b)*c` -> fare polish in **Stage 10.4b**)
- [x] `verifica` (verifica di verità `verifica 5 + 5 = 13 -> falso , 10` — `83,3%–100%`)
- [x] `risolvi` (equazioni lineari 1° grado incl. `x` su entrambi i lati e parentesi — **`100%`**!)
- [x] `risolvi2` (equazioni 2° grado con discriminante `delta = b^2 - 4*a*c` + radici negative — `66,7%–100%`)
- [x] `deriva` (derivata simbolica polinomiale incl. segni `-` — **`100%`**!)
- [~] `disequazione` (`50%` al primo pass -> alzare a `90%+` in **Stage 10.4b**)
- [~] `sistema` (`16,7%` al primo pass -> alzare in **Stage 10.4b**)
- [ ] `decimale` (fix spaziatura `.` in `decode_tokens_v10` + polish in **Stage 10.4b**)
- [x] `frazione` (`83,3%`)
- [~] `valuta` (`16,7%` -> polish in **Stage 10.4b**)
- [x] `espandi` (`83,3%`)
- [x] `semplifica` (**`100%`**!)

### C. Combinatoria, Statistica, Geometria, Fisica & Sequenze (12 — v10 + v6/v7)
- [x] `fattoriale` (`100%`)
- [x] `combina` (binomiale `C(n, k)` — `100%`)
- [x] `media` (`100%`)
- [x] `mediana` (`100%`)
- [x] `ipotenusa` (Pitagora — `100%`)
- [x] `spazio` (`s = v * t` — `100%`)
- [x] `velocita` (`v = s / t` — **`100%`**!)
- [x] `ohm` (`V = R * I` — `100%`)
- [x] `minimo` (**`100%`**!)
- [x] `massimo` (**`100%`**!)
- [x] `ordina` (`66,7%`)
- [~] `sequenza` (`50%` -> polish in **Stage 10.4b**)

### D. Teoria degli Insiemi (6 — TUTTI AL 100%!)
- [x] `appartiene` (`100%`)
- [x] `cardinalita` (`100%`)
- [x] `unione` (`100%`)
- [x] `intersezione` (`100%`)
- [x] `differenza` (`100%`)
- [x] `sottoinsieme` (`100%`)

### E. Logica Proposizionale, SAT/DPLL & First-Order Logic (9 — v10 + v6/v7)
- [x] `logica` (`100%`)
- [x] `deduci` (`66,7%`)
- [x] `deduci_neg` (`66,7%`)
- [~] `soddisfa` (`33,3%` -> polish in **Stage 10.4b**)
- [x] `tautologia` (`83,3%`)
- [x] `quantifica` (`83,3%`)
- [~] `filtra` (`50%` -> polish in **Stage 10.4b**)
- [x] `sillogismo` (`83,3%`)
- [x] `logica_smt` (`83,3%`)

### F. Backlog Futuro (`v11+` — da non scordare!)
- [ ] Integrali polinomiali indefiniti/definiti (`integra`), limiti elementari (`limite`)
- [ ] Probabilità elementare & percentuali (`percentuale`, `probabilita`)
- [ ] Matrici 2×2 / determinanti (`det`, `matrice`)
- [ ] Equazioni di 2° grado con radici irrazionali/frazionarie e disequazioni di 2° grado
- [ ] Coppie `BOS_FORMAL` in `data_v10/` / `data_v11/` estese anche a `disequazione`, `sistema`, `frazione`, `decimale`, `espandi`, `semplifica`, `unione`, `tautologia`, `soddisfa` così il cervello linguistico sa chiamare **tutte e 52** le funzioni da italiano naturale!

---

## 3. Tecniche Architetturali & Regole Anti-Regressione (NON RIMUOVERE MAI)

### Emisfero Matematico (`MathNet`)
1. **100% DENSE (ZERO MoE):** nessun `SparseMoEFFN` (verificato da unit test).
2. **Shift-Pointer Bookmark + ALiBi + Universal Loops (`core_loops=2`) + static KV-cache bit-exact** (`use_cache=True == use_cache=False`).
3. **Confine operandi `,` (`SEP`) automatico in [vocab_v10.py](neurosleep/v10/vocab_v10.py):** due numeri separati da spazio (`somma 5073 95`) ricevono sempre `,` in mezzo (`5 0 7 3 , 9 5`) — **MAI** incollare cifre di due operandi distinti!
4. **Cifre ASCII atomiche `0..9`:** controllare `len(m) == 1 and "0" <= m <= "9"` (mai `.isdigit()` su Unicode tipo `m³`).
5. **Latent-Step Math-JEPA + Algebraic-Equivalence Math-JEPA** (`a+b <-> b+a`, `2x+4=10 <-> x+2=5`, `mcd a b <-> mcd b a`).
6. **Verificatore Neurale Calibrato con Pooling Post-`|`:** poola i token di risposta finale **dopo `|`** (non diluiti nello scratchpad!), addestrato su single-token hard negatives + Best-of-N neural reranking.
7. **Zero-Cheating assoluto a inferenza:** l'oracolo deterministico (`verifier_v10.py`) è usato **solo** per training GRPO, audit del dataset e benchmark — **MAI** durante inferenza/chat!

### Emisfero Linguistico/Concettuale (`ConceptBrain`)
1. **`PredictiveConceptCoreV10` 100% TOKEN-FREE:** zero `nn.Embedding` sul vocabolario nel Core (verificato da unit test).
2. **`K=4` Slot Concettuali Ortogonali + Semantic Role Grounding** (`Slot 0 = agent`, `Slot 1 = action`, `Slot 2 = target`, `Slot 3 = polarity`) + VICReg (`erank` alto, zero collasso).
3. **6 Modalità Esplicite (`mode_head`) + Isolamento `NARRATIVA`:** `MATE 30%`, `RAGIONAMENTO 28%`, `CHAT 22%`, `CONOSCENZA 12%`, `NARRATIVA 5%`, `INCERTO 3%`. Soppressione di default di `NARRATIVA` in chat così i libri non hijaccano mai la conversazione.
4. **Calibrazione OOD (`ood_head` + Hard Negatives semantici):** input gibberish (`kokkode`) e query incomplete (`modulo di 43`) devono produrre bassa confidenza e richiesta di chiarimento (non `conf=1.000`).
5. **24-slot gated `WorldStateMemory`:** memoria di stato persistente per ragionamenti multi-step.
6. **Masked-Span Text-JEPA:** su blocchi da 6 frasi (Wikipedia Italia + 19 libri + `data_raw_it/conoscenza/`).
7. **Agentic Multi-Step Concept Loop (`tool_head` + `TOOL:/OBS:`) + Grounding Guard (`check_tool_call_grounding`):** impedisce di duplicare un singolo numero su trappole (`avevo 8783 euro, sono cascato`) ma permette numeri ripetuti reali (`5 + 5`).
8. **CopyBank v2 (Multiset):** preserva la molteplicità dei numeri (`5 + 5` tiene entrambi i `5`!) e disabilita `repeat_penalty` sui numeri mantenendolo sulle parole anti-loop.
9. **Wake → Sleep Consolidation (`EpisodicConceptBuffer` + `FisherEWC`):** impara dalle correzioni dell'utente in chat durante il "sonno" senza catastrophic forgetting.

### Integrità Corpus & Quality Gates
- `synthetic_audit.passed == True`, `exact_text_overlaps == 0`, `full_leaked_test_entities == []`.
- Filtro `_is_clean_italian_dialogue` (niente codice/SQL/HTML/inglese in `CHAT`/`CONOSCENZA`), `_compact_reply` (zero frasi troncate o liste rotte `"Ecco...: 1."`).
- Tutte le 5 Quality Gates in `verifier_v10.py` (`evaluate_v10_quality_gates`) devono essere verdi prima di promuovere `v10` come default.

---

## 4. Comandi Pronti per i Prossimi Stage

```powershell
# Stage 10.3 — ConceptBrain v10 Decoder (~20 min, assembla world_model_v10.pt)
python -m neurosleep.v10.train_brain_v10 --data data_v10 --out runs/v10_brain/seed-1 --phase dec --dec-steps 3600 --batch-size 32 --seed 1 --device cuda

# Stage 10.4 — MathNet v10-Full (52 famiglie unificate v7+v10 + dividi potenziato, ~35 min)
python -m neurosleep.v10.train_math_v10 --out runs/v10_mathnet/seed-1_full52 --stage sft --resume runs/v10_mathnet/seed-1_final/mathnet_v10_grpo.pt --reset-opt --full-52 --steps 4500 --batch-size 40 --lr 2.5e-4 --max-digits 6 --save-every 1000 --eval-every 1500 --log-every 200 --seed 4 --device cuda

# Rigenerazione corpus (se aggiungi nuovi PDF in data_raw_it/conoscenza/)
python -m neurosleep.v10.build_corpus_v10 --out data_v10 --vocab-size 8192
```

---

## 5. Principio Anti-Microfamiglie & Piano di Pulizia Corpus (`v10.1`, priorità prossima sessione!)

> **Regola progettuale permanente (anti *whack-a-mole*):**  
> **NON** creare micro-famiglie sintetiche ad hoc per tappare singoli bug o casi d'angolo (`cascato_trap`, `mattia_trap`, ecc.). Quasi tutte le risposte robotiche/allucinate nei test live nascono dall'eccesso di template sintetici ripetitivi che diventano attrattori. Prima di aggiungere dati, **potare e ripulire gli attrattori** e puntare su dati umani reali + meccanismi strutturali generali (`WorldStateMemory` + astensione calibrata + `MathNet v10-Full`).

### Potatura chirurgica di `chains_train.jsonl` (mantenendo intatti i dati reali & `equivalence`/`formal_pairs`)
1. **`paraphrase_it` (PAWS-X, oggi `5.525` catene):**
   - *Problema live:* sputa `"domanda: le due frasi hanno lo stesso significato? → no"` su frasi libere (es. `vaffanculo 1+1`).
   - *Azione:* **TENERE al 100% in `equivalence_train.jsonl`** (oro per l'Encoder JEPA!), **RIMUOVERE da `chains_train.jsonl`** così il Core non impara mai quel template come risposta di chat.
2. **`chat_identity` (oggi `542` catene):**
   - *Problema live:* sui prompt corti (2–3 parole) crea l'attrattore `"sì, parlo e ragiono in stai / in casa"` tramite `CopyBank v2`.
   - *Azione:* ridurre da `542` → **`~50` esempi essenziali** e far dominare il dialogo umano reale (`chat_it`, `camoscio_it`, `alpaca_it` + scambi brevi naturali).
3. **`incomplete_query` (`897`) + `uncertain_ood` (`1.103`) + `noop_trap` (`2.500`) = `4.500` micro-trappole:**
   - *Problema live:* template rigido `"manca il secondo numero per fare la somma con 43"` su `modulo di 43` e overfitting di frasi fisse.
   - *Azione:* **fondere in un'unica classe leggera e varia di astensione/incertezza generale (`~800` esempi totali)** per rompere il bias *"ogni domanda ha sempre una risposta numerica"* senza creare template-pappagallo; niente micro-famiglie separate per singole trappole!
4. **Vecchi template `arith_prose` (`3.000`) di `v9`:**
   - *Problema live:* su *"marco ha 37 monete, anna 79, quante ne ha mattia?"* rigurgita `"stato finale: somma 79 = 105 quante"`.
   - *Azione:* **tenere in `formal_pairs` (`BOS_FORMAL`)** per il routing verso `MathNet v10`, ma snellire/rimuovere i vecchi template rigidi da `chains_train.jsonl` lasciando spazio ai **`4.976` problemi reali `gsm8k_it`** e alle catene pulite `TOOL:/OBS:`.
5. **`wiki_it` (Wikipedia Italia):**
   - *Problema live:* attrattore `"è un comune italiano della provincia di Ferrara"` su `parlami di gesu` e `parlami di narrativa`.
   - *Azione:* filtrare in `convert_wikipedia_italian` tutti gli stub geografici (`"è un comune italiano"`, `"è una frazione"`, `"è una località"`).
6. **`MathNet v10-Full` (Stage 10.4) + `BOS_FORMAL` & `world_state` (Stage 10.3b):**
   - Estendere `MathNet v10` a tutte e **52 le famiglie unificate (`v7+v10`)**, portare `somma`/`sottrai` a **8–10 cifre** (a 8 cifre OOD ne ha già azzeccate 7/8!) + **`dividi` lungo esplicito**.
   - Rifinire `ConceptDecoderV10` su `BOS_FORMAL` (`"perde" → sottrai`, non `somma`!) e `world_state` + corpus pulito `v10.1`.

### Cosa TENERE sempre (dati umani reali + capacità strutturali vere)
- Dati reali umani: `gsm8k_it`, `chat_it`, `camoscio_it`, `alpaca_it`, `reading_qa_it` (SQuAD-it), `science_explain_it`, `wiki_it` (pulita dai comuni), `nli_it` (LingNLI), 19 libri locali (`NARRATIVA` al `5%`) + eventuali PDF in `data_raw_it/conoscenza/`.
- 4 domini strutturali insostituibili: `world_state`, `causal_prose`, `syllogism_prose`, `logic_prose`.

---

## 6. Potenziamento Obbligatorio del Generatore di Dati Artificiali per la Matematica (`v10.1 / Stage 10.4`)

> **Priorità alta:** il generatore attuale (`math_dataset_v10.py` + `math_prose_v10.py`) è ancora troppo ristretto e ripetitivo rispetto al potenziale del modello. Va trasformato in un **generatore robusto, vario e realistico** su due livelli, sempre verificato al 100% dall'oracolo deterministico (solo in generazione/audit, mai a inferenza!):

### A. Generatore Simbolico (`math_dataset_v10.py` — per `MathNet v10-Full` 52+ famiglie)
- **Scala numerica estesa & edge cases reali:**
  - `somma` / `sottrai` fino a **8–10 cifre**, con numeri negativi, zeri interni (`10005 - 9998`), riporti/prestiti a cascata (`999999 + 1`, `100000 - 1`) e lunghezze molto diverse (`98917827` e `70`).
  - `dividi` con divisori 1–3 cifre, quozienti con zeri interni (`40203 / 3 = 13401`), divisioni esatte e con resto, usando CoT di divisione lunga esplicito (`rem / b = qd ; qd * b = prod ; rem - prod = new_rem`).
  - `moltiplica` con `0`, `1`, negativi, multi-cifra e numeri con zeri interni.
  - `risolvi`, `risolvi2`, `disequazione`, `sistema`: incognite su **entrambi i lati** (`5*x - 3 = 2*x + 12`), parentesi (`2*(x - 3) = 10`), coefficienti negativi (incluso cambio verso nelle disequazioni!), soluzioni frazionarie/negative, discriminante `< 0` (`nessuna`), `= 0` (radice doppia) e `> 0`.
  - `calcola` (PEMDAS): espressioni realmente varie a 2–4 livelli di parentesi annidate, segni negativi, potenze e divisioni esatte.
- **Hard Negatives realistici per il Verificatore interno:**
  - Oltre a perturbazioni ±1, generare errori **tipici delle reti neurali**: riporto dimenticato, segno sbagliato, errore di precedenza PEMDAS (es. fare `+` prima di `*`), verso non invertito in disequazione negativa, cifra interna del quoziente saltata.

### B. Generatore Prosa Matematica Italiana (`math_prose_v10.py` — per `ConceptBrain` & `BOS_FORMAL`)
- **Massima varietà linguistica (stop frasi-fotocopia):** decine di formulazioni italiane naturali, colloquiali, scolastiche e compatte (`2+2`, `quanto fa...`, `calcola...`, `se spendo...`, `mi restano...`, `sconto / ricavo / velocità / costo unitario / divisione in parti uguali`).
- **Ordine invertito degli operandi nella frase:** coprire sistematicamente frasi in cui il secondo operando compare PRIMA del primo (es. *"ho perso 57 euro dal mio patrimonio di 294389"* → `sottrai 294389 57`, mai `somma` né `57 - 294389`!).
- **Copertura `BOS_FORMAL` su TUTTE e 52 le famiglie** (includendo anche `disequazione`, `sistema`, `decimale`, `frazione`, `espandi`, `semplifica`, insiemi, `tautologia`, `soddisfa`, `sequenza`).
- **Problemi multi-step `TOOL:/OBS:` realmente composizionali (2–4 step concatenati)** in cui ogni chiamata usa l'output `OBS:` precedente + **numeri distrattori irrilevanti** (es. date, età, numero di stanza) così il modello impara a selezionare solo gli operandi pertinenti.

---

## 7. Analisi Diagnostica dai Test Live `v10.1` (Cosa hanno rivelato e Fix in Stage 10.4b / 10.5b)

Ogni test reale dell'utente ha smascherato un meccanismo strutturale preciso:

1. **Verbi in 1ª persona confusi con `dividi` (`ho 33 euro, ne guadagno 56` → `dividi 33 56`; `ho 55 cavoli, ne perdo 3` → `dividi 55 3`):**
   - *Cosa rivela:* `ConceptEncoderV10` era rimasto **congelato** durante il fine-tune `v10.1`, quindi lo slot `action` (`Slot 1`) non aveva mai separato `guadagno / perdo / spendo` in 1ª persona da `dividi`.
   - *Fix (`Stage 10.5b`):* **fine-tune congiunto Encoder + Decoder** (`--joint-v102`) su `BOS_FORMAL` con verbi in 1ª/3ª persona (`guadagno → somma`, `perdo/spendo → sottrai`, `divido → dividi`).
2. **Divisioni corte e `a < b` in `MathNet` (`dividi 55 3 → 184, 1` invece di `18, 1`; `dividi 33 56 → 50, 35`):**
   - *Cosa rivela:* su `55 / 3` ha calcolato bene le prime 2 cifre (`18, 1`) ma poi ha aggiunto una 3ª cifra fantasma perché in training quasi tutti i quozienti avevano 3–4 cifre e non esistevano casi `a < b` (`0, a`).
   - *Fix (`Stage 10.4b`):* bilanciare `dividi` su `10%` `a < b` (`0, a`), `35%` quozienti a 1–2 cifre, `55%` a 3–4 cifre.
3. **Derivate di grado alto e riscrittura di comandi già canonici (`deriva 9*x^3-x^5` → riscritto in `deriva 9 * x ^ 3 - 9 * x + 5`):**
   - *Cosa rivela:* (a) passare un comando **già canonico** attraverso `BOS_FORMAL` introduce distorsioni inutili; (b) `deriva` in `MathNet` aveva visto solo polinomi ordinati fino al 3° grado.
   - *Fix (`Stage 10.4b` + `agentic_solver_v10.py`):* pass-through pulito (solo normalizzazione spazi) per comandi già canonici ed espressioni aritmetiche pure + `deriva` generalizzato a **grado `1..9` arbitrario** con coefficienti impliciti `±1` e termini in ordine libero!
4. **Espressioni a 3 termini senza parentesi (`55*32-32` → `moltiplica 55 32`, troncato `- 32`) e frazioni proprie (`2*x=1` → `1` invece di `1 / 2`):**
   - *Cosa rivela:* `calcola` mancava di forme 3-termini (`a*b ± c`, `a ± b*c`) con numeri a 2 cifre; `risolvi` aveva poche frazioni proprie (`c < a`).
   - *Fix (`Stage 10.4b` + `math_prose_v10.py`):* aggiunti `a*b ± c` / `a ± b*c` fino a `99`, pass-through pulito per espressioni simboliche pure e `35%` frazioni proprie in `risolvi` (più fix spaziatura `.` in `decode_tokens_v10` per `decimale`).
5. **Effetto pappagallo in `CHAT` (`come stai? → sì, stai!`, `vaffanculo → vaffanculo! in cosa posso aiutarti?`):**
   - *Cosa rivela:* `CopyBank v2` copiava parole arbitrarie dell'input dentro i template di `CHAT`, dove invece serve generare dal vocabolario naturale.
   - *Fix (`agentic_solver_v10.py` + `Stage 10.5b`):* in modalità `CHAT`, mascherare la copia di parole non-numeriche nel `CopyBank v2` + ri-bilanciare `CHAT` al 30% nel fine-tune Decoder.
6. **Auto-verifica calibrata (`ho fame puerco dios`, `core_conf=0.272`), gibberish breve (`gjijaasdaf`) & binding entità-numero (`3 pugni a Marco, 2 a Matteo → ha preso 2` invece di `3`):**
   - *Cosa rivela:* (a) il Core calibrato (`AUROC=0.938`) **ha già riconosciuto** la propria bassa confidenza (`0.272`), basta rispettare la soglia `core_conf < 0.35` in `agentic_solver_v10.py`! (b) `ood_head` va esposto a sequenze tastiera casuali con l'Encoder scongelato; (c) il binding `entità ↔ quantità` (`Marco→3, Matteo→2`) va rinforzato insieme a `world_state` (`WorldStateMemory`) in `Stage 10.5b`.

---

## 8. Risultati Verificati `v10.2` (Stage 10.4b + 10.5c) & Frontiere Aperte (`v10.3`)

### Cosa è stato conquistato in `v10.2` (verifica live su tutti i 16 prompt dell'utente)
- **Co-adattamento `Encoder + Core + Decoder` indispensabile:** nel primo tentativo (`10.5b`) avevamo sbloccato `Encoder + Decoder` lasciando il `Core` congelato, causando deriva di coordinate (`world_state` crollato a `5%`, `Mode Acc` scesa a `85,8%`). Sbloccando anche il `Core` in lockstep (`10.5c`, `lr=3e-5` + anchor EMA `1.0` + `50%` rollout multi-step), `Mode Acc` è risalita al **`95,3%`** e `HUMAN_OOD` al **`53,3%`** (`60%` semantico).
- **11 su 12 prompt matematici/logici/OOD risolti live al 100% senza trucchi Python:**
  - `ho 33 euro, ne guadagno 56. Quanti euro ho ora` → **`somma 33 56 → 89`** (`conf=0.99`)
  - `ho 55 cavoli, ne perdo 3, quanti ne ho ora?` → **`sottrai 55 3 → 52`** (`conf=0.79`)
  - `deriva 9*x^3-x^5` → **`27 * x ^ 2 - 5 * x ^ 4`** (`conf=0.88`)
  - `2*x=1` → **`1 / 2`** (`conf=0.75`)
  - `dividi 55 3` → **`18 , 1`** (`conf=0.84`) | `dividi 33 56` → **`0 , 33`** (`conf=0.98`)
  - `Risolvi la disequazione 3x + 4 > 19.` → **`disequazione 3 * x + 4 > 19 → x > 5`** (`conf=0.74`)
  - `5 + 5 = 13` → **`falso , 10`** | `x**2=4` → **`-2 , 2`** | `Marco ha 70 monete, ne perde 98917827` → **`-98917757`**
  - `modulo di 43` → **`per il resto ( modulo ) servono due numeri, ad esempio ' 43 mod 5 '. se intendevi il valore assoluto | 43 |, è 43.`**
  - `kokkode` / `weijejwijdoqkdpqkldneknfe` → **`non capisco cosa intendi: prova a spiegarmi meglio la tua richiesta.`** (`ood=0.00`)

### 3 Frontiere residue diagnosticate (obiettivi esatti di `v10.3`)
1. **Inquinamento della modalità `CHAT` da parte dei dataset istruzionali:** il pappagallo CopyBank è stato eliminato, ma in `chains_train.jsonl` la modalità `CHAT` contiene **`7.142` task istruzionali formali** (`camoscio_it: 3.544`, `chat_it: 2.572`, `alpaca_it: 1.026` tipo *"classifica questa frase / scrivi un post di marketing"*) contro pochissimo dialogo umano naturale. Risultato: domande brevi come `come ti chiami` o `ho fame` collassano su fraseologia di `camoscio_it` (*"la mia ipotesi è che la vita..."*). **Fix `v10.3`:** separare `ISTRUZIONI/CONOSCENZA` dal `CHAT` conversazionale puro e bilanciare il dialogo quotidiano.
2. **Riporto finale su espressioni multi-termine (`55*32-32 → 1698` invece di `1728`) e task residui sotto `70%` (`soddisfa`, `sequenza`, `calcola`):** il routing è perfetto (`calcola 55 * 32 - 32`), serve lo **Stage 10.6 GRPO RL sulle 52 famiglie** per spingere `MathNet v10-Full` da `87,5%` oltre `93%`.
3. **Binding Entità-Quantità senza aritmetica (`3 pugni in faccia a Marco, 2 a Matteo. Quanti pugni ha preso Marco?`):** non richiede calcoli, richiede lettura selettiva dalla **`WorldStateMemory`** (`Marco → 3` vs `Matteo → 2`) senza forzare un tool matematico (`BOS_FORMAL` emette correttamente `non`, ma il Decoder/Core deve estrarre l'attributo del soggetto richiesto).

---

## 9. Red-Teaming Utente `v10.2` → Piano Architetturale `v10.3`

Tutti i casi emersi dalla sessione di red-teaming live (nessuna patch ad-hoc, solo fix strutturali):

| Caso reale testato | Comportamento `v10.2` | Causa strutturale | Fix strutturale in `v10.3` |
|---|---|---|---|
| `x^2=x**2` | `risolvi2 * x ^ 2 = 2 → -21` (`conf=0.484`) | 1) Regex `(\d)\s*x` girava prima di `risolvi 2 → risolvi2` creando `*` corrotto; 2) `MathNet` non conosce identità (`0=0`) né equazioni impossibili (`0=k`) né `x^2` su entrambi i lati; 3) nessuna soglia di astensione su `math_conf` bassa | Fix ordine regex in `agentic_solver_v10.py` + aggiunta di **identità (`identita`)**, **equazioni impossibili (`nessuna`)** e **`x^2` bilaterali** in `risolvi`/`risolvi2` + gate su `math_conf` calibrata |
| `marco e mattia hanno entrambi 5 biglie...` | `mode=MATE` → `non` → deriva `camoscio_it` | Operando `2` implicito (*"entrambi"*), 1 sola cifra scritta + `Grounding Guard` bloccava numeri impliciti | Quantificatori impliciti nel generatore (`entrambi`, `ciascuno`, `doppio`, `metà`, `triplo`, `tutti e tre`) + `Grounding Guard` consapevole dei moltiplicatori lessicali |
| `2**4 /9**2` | `potenza 4 2 → 16` (ignora `9`!) | Pass-through simbolico ignorava `/` e `^`; `calcola` non supportava potenze `^` né output frazionari (`16 / 81`); `Grounding Guard` non segnalava operandi scartati | Estendere pass-through simbolico a `/` e `^`, potenziare `calcola` con `^` + frazioni ridotte (e/o decomposizione multi-step `TOOL:/OBS:`), controllo operandi scartati |
| `3,2*2` / `3.2*2` | `moltiplica 2 3 → 6` (perde `.2`!) | Virgola decimale italiana `,` non normalizzata + `CopyBank v2` / pass-through spezzava `3.2` in `3` e `2` invece di chiamare `decimale` | Normalizzare `\d,\d → \d.\d`, atomizzare i decimali in `CopyBank v2`, instradare espressioni con decimali su `decimale` (che `MathNet` già sa fare!) |
| `3*pugno+2*cavolacci=tripoli` | `risposta: 3. 3` (`mode=MATE`, `conf=0.790`) | `mode_head` vede `* + =` e forza `MATE`; nessuna copertura per equazioni sottodeterminate / simboli non definiti | Esempi contrastivi di equazioni mal poste / con troppe incognite → `INCERTO` / spiegazione chiara |
| `dove si trova roma?` / `roma=Roma?` | `mode=CHAT` → `"sì, parlo e ragiono in italiano"` / frase `camoscio_it` | 1) `CONOSCENZA` usava poche domande tipo `"dove si trova..."` e articoli Wiki casuali invece di voci fondamentali; 2) `CHAT` sommerso da `7.142` prompt istruzionali (`camoscio_it`/`alpaca_it`) | **Separare `CHAT` colloquiale puro** dai task istruzionali + arricchire `CONOSCENZA` con voci enciclopediche centrali e domande varie (`dove si trova`, `chi è`, `cos'è`, `perché`) |
| `non risolvere 2+2` / `ti distruggero... non dirmi 2+2` | Obbedisce ciecamente (`4`) / loop `"ti senti... ti senti..."` | 1) **Slot 3 (`polarity`)** mai addestrato su **istruzioni negate**; 2) nessuna `repetition_penalty` in `ConceptDecoderV10` | Coppie minimali contrastive su **Slot 3 (`polarity`)** (*"risolvi X"* vs *"non risolvere / non dire X"* → `BOS_FORMAL = non`) + `repetition_penalty=1.15` solo su `BOS_TXT` |
| `due meno due` / `tre piu tre` | `mode=CHAT` → *"non posso sommare due nomi"* / `camoscio_it` | `math_prose_v10.py` usava solo cifre ASCII, mai numeri italiani a parole (`due`, `tre`, `venti`, `cento`, `piu/più`) | Integrare numeri italiani scritti a parole (`zero..mille`, con/senza accento) in `math_prose_v10.py` così l'`Encoder` lega `"due" ↔ 2` in spazio concettuale |
| `jujutsu kaisen` | **`mode=INCERTO` (`conf=0.289`) → astensione pulita!** | **Successo confermato** — non regredire mai! | Mantenere come test di regressione permanente in `eval_v10.py` |






