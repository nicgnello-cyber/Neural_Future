# NEUROSLEEP
## Progetto di ricerca: evoluzione, sonno artificiale e plasticità in modelli linguistici piccoli

**Versione del documento:** 1.0 — 20 novembre 2026  
**Stato:** visione di ricerca + MVP funzionante su compiti sintetici; il modello linguistico da 100M non è ancora stato addestrato.

## 1. L'idea in una frase

Costruire un modello linguistico con **dimensione finale fissa, idealmente circa 100 milioni di parametri**, e verificare se una sequenza di apprendimento, consolidamento ("sonno"), riciclo dei neuroni poco utilizzati e selezione evolutiva possa aumentarne progressivamente le capacità **più efficacemente di un addestramento convenzionale con lo stesso budget computazionale**.

Il progetto non presume che il modello possa migliorare indefinitamente né che la rete abbia una vera esperienza biologica del sonno. Le analogie biologiche servono a progettare esperimenti misurabili.

## 2. Origine e obiettivo scientifico

Il punto di partenza è l'osservazione che modelli recenti e relativamente piccoli possono superare modelli assai più grandi di generazioni precedenti. Questo suggerisce che la qualità delle rappresentazioni, dei dati e dell'addestramento conta quanto la dimensione. **Non implica**, però, che i parametri siano semplicemente "vuoti", né che un benchmark misuri tutta l'intelligenza.

Il problema del *catastrophic forgetting* rende difficile insegnare nuove competenze in sequenza: aggiornare pesi utili per il nuovo compito può deteriorare competenze precedenti, anche quando il modello avrebbe capacità sufficiente per entrambe.

**Obiettivo primario:** misurare il guadagno di capacità per parametro sotto un vincolo dimensionale e computazionale esplicito.

**Domande di ricerca:**

1. Replay e distillazione durante il "sonno" riducono il forgetting rispetto al fine-tuning sequenziale?
2. Il riciclo **selettivo** di neuroni MLP realmente inattivi, verificato su input diversificati, migliora la plasticità o danneggia competenze rare?
3. La selezione di candidati con rollback migliora il risultato rispetto ad applicare una sola strategia di addestramento?
4. Le strategie di apprendimento (iperparametri, replay, soglie di riciclo) possono evolvere oltre ai pesi?
5. Espansione temporanea e successiva compressione nella dimensione iniziale offrono un beneficio ulteriore, a parità di risorse?
6. Quanto del guadagno sopravvive a test nuovi, indipendenti e non usati durante la selezione?

## 3. Il modello biologico: un'analogia operativa

| Metafora | Meccanismo sperimentale |
|---|---|
| Nascita | Inizializzazione da zero di un Transformer, con semi riproducibili |
| Veglia | Apprendimento su nuovi dati/compiti |
| Sonno | Replay di dati precedenti e distillazione delle risposte del modello predecessore |
| Plasticità | Identificazione e riciclo controllato di unità MLP poco attive |
| Mutazione | Modifica dei parametri dell'algoritmo di apprendimento |
| Ereditarietà | Ogni candidato eredita i pesi di un *champion* protetto |
| Selezione naturale | Accettazione soltanto dei candidati che superano test predefiniti |
| Estinzione / rollback | Rifiuto di un candidato che non migliora o dimentica troppo |
| Crescita e maturazione (futuro) | Espansione temporanea, distillazione e ritorno alla dimensione originale |

Un neurone poco attivo non è automaticamente inutile: potrebbe rappresentare una caratteristica rara. "Attivarlo" forzatamente non è un obiettivo sufficiente: deve **contribuire a un miglioramento misurabile**.

## 4. Ciclo evolutivo proposto

```text
Checkpoint CHAMPION (sempre salvato, max 100M parametri)
    |
    +---> Copia A (mutazione strategia A) --+
    |                                        |
    +---> Copia B (mutazione strategia B) --+---> apprendimento "wake"
    |                                        |     -> sonno (replay + distillazione)
    +---> Copia C (mutazione strategia C) --+     -> riciclo selettivo + recupero
                                                  -> valutazione
                                                        |
                                      +-----------------+-------------------+
                                      |                                     |
                                candidati validi                    nessun miglioramento
                                      |                                     |
                            promuovi il migliore                    rollback CHAMPION
                                      |                                     |
                                      +--------------- nuova generazione --+
```

Ordine esatto delle operazioni (quando riciclare, quando distillare, quanto allenare) **non è fissato dogmaticamente**: è una variabile da studiare con esperimenti controllati.

### 4.1 Sogni sintetici: estensione futura

In una versione successiva il modello potrebbe generare problemi, domande o esempi nuovi durante la fase di sonno ("dreaming"). Questi esempi dovrebbero essere **verificati** mediante regole, solver, dati affidabili o valutatori indipendenti prima di diventare materiale di training. Il dreaming non è ancora presente nell'MVP e non va confuso con un miglioramento automatico garantito.

### 4.2 I geni di un candidato

- Learning rate, scheduler e numero di aggiornamenti.
- Frazione di replay delle competenze precedenti.
- Forza della distillazione e temperatura.
- Soglia di inattività, frazione massima di neuroni riciclabili e modalità di reset.
- Percentuale di dati sintetici **verificati** rispetto a dati reali.
- In futuro: quantità di espansione, modalità di compressione e scelta dei moduli da espandere.

### 4.3 Criterio di selezione

Un candidato può essere promosso solo se:

1. migliora un punteggio aggregato **definito prima dell'esperimento**, oltre una soglia che tenga conto del rumore;
2. non perde più della tolleranza prefissata sulle competenze protette;
3. rispetta il vincolo finale di parametri e gli altri vincoli di risorse;
4. non sfrutta leakage dei dati di test.

Non è sufficiente migliorare un singolo benchmark. Conviene usare un set di sviluppo per esplorare, un set di selezione per scegliere i candidati e un **test finale indipendente** da usare soltanto per conclusioni scientifiche, non per scegliere ogni generazione. Il riuso adattivo di un validation set può causare overfitting.

### 4.4 Plasticità, non solo risultato immediato

Misurare anche quanto velocemente un candidato apprende un piccolo compito nuovo, e quanta conoscenza precedente perde. Può essere utile preservare più di un ramo evolutivo anziché scegliere sempre e soltanto la generazione con l'accuratezza immediata più alta.

## 5. Inizializzazione: da zero o preaddestrato?

**Scelta per la linea di ricerca principale: partire da zero**, perché permette di osservare la nascita e l'evoluzione della plasticità fin dai primi aggiornamenti e controllare i dati di apprendimento.

**Controllo indispensabile:** affiancare a questo percorso un modello preaddestrato di dimensione paragonabile; può mostrare se il metodo funziona anche quando la base possiede capacità linguistiche già mature.

Partire da zero **non è automaticamente più efficiente**. Preaddestrare bene un LM da 100M può richiedere un corpus molto ampio e molte ore/giorni di calcolo; una GPU RTX 3050 da 4 GB richiede micro-batch, sequenze corte, checkpointing o altri accorgimenti, e la memoria dei soli pesi non coincide con la memoria di addestramento.

### Piano a scale progressive

| Fase | Scala | Scopo | Regola di passaggio |
|---|---:|---|---|
| 0 — MVP | ~0,1M | Verificare codice, selezione, rollback, replay e riciclo | Test unitari e smoke test riproducibili |
| 1 — Proto-LM | 1–5M | Esperimenti da zero con un vero tokenizer/corpus limitato | Curve di apprendimento e benchmark stabili |
| 2 — Mini-LM | 10–30M | Verificare se gli effetti persistono su testo naturale | Vantaggi replicati con più semi |
| 3 — Target | ~100M | Test della capacità a dimensione fissa | Budget e infrastruttura verificati prima del training |
| 4 — Espansione | finale 100M | 100M -> modello temporaneamente più grande -> 100M | Confronto controllato con/senza espansione |

La dimensione di 100M è **un obiettivo**, non una caratteristica dell'MVP presente in archivio.

## 6. Cosa contiene DAVVERO l'MVP incluso

Il pacchetto software è un **prototipo funzionante e molto piccolo**, non un modello linguistico generale:

- Decoder-only Transformer con prompt su un vocabolario artificiale di 14 simboli.
- Task A: predire `min(a,b)`; task B: predire `max(a,b)` per coppie di cifre.
- Training iniziale su A e apprendimento sequenziale di B.
- "Sonno" con replay A/B e distillazione dei logits del champion sul vecchio task.
- Riciclo ispirato a ReDo: misura la media delle attivazioni GELU nei layer MLP; alcuni neuroni poco attivi vengono reinizializzati in ingresso e azzerati in uscita.
- Tre candidati per generazione per impostazione predefinita, selezione per accuratezza media di validazione e vincolo sul forgetting.
- Rollback del champion e salvataggio delle metriche in JSONL.
- Ablazioni: `finetune`, `replay`, `recycle`, `combined`.

**Limiti attuali:** i geni dei candidati seguono tabelle deterministiche, non una vera mutazione genetica adattiva; il modello non usa ancora un corpus linguistico reale; non sono implementate espansione, compressione, valutazione della plasticità su compiti multipli, misure causali dei neuroni, né gestione avanzata della memoria GPU.

### Risultati del primo smoke test (solo verifica tecnica)

Esecuzione di riferimento su CPU con seed 42, modello da **103.040 parametri**, 2 generazioni e 3 candidati: accuratezza media di validazione da ~46,7% a 100%, accuracy finale di test ~96,7% sui soli compiti min/max. La seconda generazione è stata rifiutata perché non migliorava. Un candidato aggressivo ha riciclato 24 unità MLP a bassa attività, **senza vincere** contro il candidato non riciclato.

Questi numeri **non dimostrano** un aumento di intelligenza generale o un beneficio del riciclo neurale. Sono soltanto uno smoke test su esercizi semplicissimi.

## 7. Protocolli sperimentali indispensabili

**Baseline da confrontare a parità di dati e calcolo**:

1. Training sequenziale senza sonno né riciclo.
2. Replay e distillazione senza riciclo.
3. Riciclo senza replay.
4. Replay + riciclo, senza selezione evolutiva.
5. Replay + riciclo + selezione evolutiva.
6. In una fase successiva: espansione/compressione sì/no.

**Metriche**:

- Loss e perplexity su testo naturale; accuratezza su task espliciti.
- Forgetting: differenza fra il massimo punteggio passato su un task e il suo punteggio attuale.
- Plasticità: guadagno su nuovi task dopo un budget fisso di aggiornamenti.
- Percentuale di unità quasi inattive su un ampio probe set, con sensibilità alle soglie.
- Impatto causale del riciclo e regressioni su esempi rari.
- Parametri finali, picco VRAM, token visti, FLOPs/tempo di training e semi indipendenti.
- Generalizzazione su benchmark mantenuti separati dalla selezione.

**Problemi attesi**: rumore statistico, overfitting ai benchmark, competenze rare danneggiate dal riciclo, degrado da dati sintetici ripetuti, costo dell'esplorazione di più candidati e plateau dovuti al metodo anziché a un limite teorico.

## 8. Roadmap concreta

**Milestone A — Pulizia del framework:** test aggiuntivi per determinismo, checkpoint, metriche, ogni ramo di ablation, logging completo e ripartenza da crash.

**Milestone B — Evoluzione reale:** generatore di mutazioni dei geni con vincoli, selezione di più linee evolutive, semina riproducibile e confronto con random search a parità di budget.

**Milestone C — Sonno validato:** molte attività successive, replay bilanciato, teacher cache a batch, metriche di forgetting e distillazione.

**Milestone D — Neuroplasticità:** probe rappresentativi, soglie robuste, test dell'importanza causale dei neuroni, riciclo graduale, prove alternative (nessun reset, reset casuale, reset mirato).

**Milestone E — Linguaggio da zero:** tokenizer, dataset testuale pulito con split preventivi, causal language modeling e learning curves; prima su 1–5M, poi su scale superiori.

**Milestone F — 100M:** budget e sistemi di efficienza GPU verificati, test indipendenti, misure su più semi; checkpoint riproducibili.

**Milestone G — Espansione + compressione:** solo dopo le ablazioni precedenti, con studente finale esattamente della stessa dimensione.

## 9. Esecuzione dell'MVP

Su Windows PowerShell, dentro la cartella `NeuroSleep`:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m unittest discover -s tests -v
python run.py --generations 2 --population 3
```

Ablazioni:

```powershell
python run.py --method finetune --output runs/finetune
python run.py --method replay --output runs/replay
python run.py --method recycle --output runs/recycle
python run.py --method combined --output runs/combined
```

Il codice corrente richiede PyTorch. Per CUDA installare la build corretta dal sito ufficiale PyTorch: <https://pytorch.org/get-started/locally/>. Il semplice profiling del numero di parametri **non** trasforma il toy model in un LM generalista da 100M.

## 10. Come riprendere il progetto in ChatGPT Work

1. Caricare l'intero ZIP nella nuova sessione Work.
2. Leggere **questo documento**, `README.md` e `WORK_HANDOFF.md`.
3. Ispezionare e testare il codice esistente; non assumere che i risultati toy valgano per testo naturale.
4. Prima di investire nel training da 100M, implementare un benchmark continuo solido e un vero esperimento from-scratch da 1–5M.
5. Conservare il codice in un repository Git **solo dopo aver stabilito dove** e con quale autorizzazione.

## 11. Riferimenti iniziali

- Sokar et al. (2023), *The Dormant Neuron Phenomenon in Deep Reinforcement Learning*: https://proceedings.mlr.press/v202/sokar23a.html
- Jaderberg et al. (2017), *Population Based Training of Neural Networks*: https://arxiv.org/abs/1711.09846
- Schwarz et al. (2018), *Progress & Compress*: https://proceedings.mlr.press/v80/schwarz18a.html
- Furlanello et al. (2018), *Born Again Neural Networks*: https://proceedings.mlr.press/v80/furlanello18a.html

**Criterio di successo:** risultati replicabili su test nuovi, con calcolo e dati controllati. Non proclamare raggiunto un "limite teorico" soltanto perché il metodo non migliora più.
