# NeuroSleep

NeuroSleep addestra da zero un Transformer causale e misura quanto riesce a imparare quando i domini cambiano in sequenza. In ogni generazione i candidati ereditano pesi e strategia, imparano il dominio corrente, possono riciclare unità MLP e consolidano l'apprendimento mediante replay e distillazione. Il checkpoint promosso conserva la dimensione iniziale. La visione di ricerca originale è in [PROGETTO_NEUROSLEEP.md](docs/PROGETTO_NEUROSLEEP.md).

## Avvio su Windows

Dalla cartella che contiene `run.py`, usa un ambiente Python con PyTorch. Per creare un ambiente nuovo:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Un primo addestramento linguistico breve usa i 48 testi italiani inclusi. Il comando seguente è quello del pilota evolutivo sulla RTX 3050 da 4 GB. Per la CPU usa `--device cpu` e togli `--amp`. Ogni esperimento nuovo richiede una cartella di output libera.

```powershell
python run.py --benchmark text --scale proto --device cuda --amp --checkpoint-blocks --batch 2 --accum 2 --generations 2 --population 2 --lineages 2 --initial-steps 12 --awake-steps 5 --sleep-steps 6 --output runs/mio-pilota
python generate.py runs/mio-pilota/champion.pt "Nel giardino" --bytes 80
```

Nel pacchetto puoi provare subito il checkpoint del seed 42:

```powershell
python generate.py runs/text-final/seed-42/combined-evolve/champion.pt "Nel giardino"
```

## Corpus e compiti

- Per usare i tuoi testi passa `--benchmark text --corpus PERCORSO`. Ogni sottocartella immediata è un dominio. I domini vengono introdotti nell'ordine alfabetico dei nomi, come `01_officina`, `02_giardino`, `03_viaggio`. Servono almeno due domini.
- Ogni file `.txt` UTF-8 contiene un documento per riga. Servono almeno otto documenti distinti per dominio. Raggruppa ogni documento originale su una riga prima dell'importazione. Il caricatore normalizza gli spazi e Unicode, rifiuta duplicati esatti normalizzati anche fra domini e conserva i documenti in RAM. Parafrasi e duplicati parziali richiedono pulizia a monte.
- Una permutazione deterministica per dominio assegna i documenti a sviluppo, selezione, test e training **prima** della suddivisione in finestre. Ciascuno dei tre split riservati riceve `max(1, n // 8)` documenti. `--split-seed` controlla questa operazione indipendentemente dal seed dei pesi.
- Il tokenizer usa i 256 byte UTF-8 e tre simboli speciali per inizio, fine e padding. Ogni posizione predice il byte successivo oppure la fine del documento. Il padding è escluso da loss, metriche e probe. La perplexity dipende da questa tokenizzazione.
- `python run.py --benchmark toy` usa minimo e massimo. `--extended` aggiunge somma modulo 10 e distanza assoluta. Nel benchmark esteso una coppia e la sua inversione restano nello stesso split per tutti i compiti.
- Il primo compito viene appreso durante la fase iniziale. Le generazioni successive introducono in ordine gli altri domini. Usa almeno tante generazioni quanti sono i domini successivi al primo. Con più generazioni ogni dominio riceve ulteriori cicli consecutivi.

## Esperimenti e misure

| Opzione | Effetto |
|---|---|
| `--method finetune / replay / recycle / combined` | Seleziona l'intervento. La seconda fase mantiene il proprio budget anche quando continua il training sul solo dominio corrente. Il replay include la distillazione del genitore. |
| `--strategy evolve` | Ogni candidato moltiplica i geni del genitore per fattori casuali limitati. I geni controllano learning rate, quota di replay, distillazione, temperatura e soglia di attività. |
| `--strategy random` | Campiona gli stessi geni entro gli stessi limiti indipendentemente dai geni dei genitori. Applica la stessa selezione sui pesi. |
| `--strategy fixed` | Segue una traiettoria continua con geni fissi. Applica tutti i blocchi di aggiornamento in serie senza selezione. |
| `--population N --lineages K` | Valuta N candidati per generazione e conserva fino a K rami. Ogni ramo disponibile genera figli a turno. I candidati vengono addestrati uno alla volta sulla GPU. |
| `--memory N --probe N` | Imposta il massimo di finestre per dominio nella memoria di replay e nei probe di attività. I logits del genitore sono calcolati a micro-batch, poi conservati sulla CPU. |
| `--reset none / random / targeted` | Confronta nessun reset, reset casuale a parità di numero di unità selezionabili e reset mirato sulle attivazioni GELU più basse. `--recycle-fraction` limita la quota per layer. |
| `--init-checkpoint FILE` | Consente un controllo con pesi NeuroSleep compatibili già addestrati. Per un confronto sul test usa un pretraining con documenti indipendenti. |
| `--growth 1.5` | Estensione sperimentale. Allarga temporaneamente gli MLP durante la veglia, conserva i logits del modello allargato sul dominio corrente, ripristina la larghezza iniziale e distilla durante il sonno. `--growth 1` è il controllo con la stessa distillazione a larghezza costante. |

**Promozione.** Il punteggio è la media per dominio dell'accuratezza sul toy o della log-verosimiglianza per token sul testo. Lo split di selezione include solo i domini introdotti. Un discendente deve migliorare il proprio genitore oltre `--min-gain`. Per sostituire il campione deve anche superare la soglia rispetto a quest'ultimo. Per ciascun compito precedente la perdita rispetto al massimo storico della linea e del campione deve restare entro `--max-forgetting`. Le soglie sono espresse in punti di accuratezza frazionaria sul toy e in nat per token sul testo. Se nessun candidato supera i criteri, il campione conserva i pesi precedenti.

**Plasticità e riciclo.** La plasticità è la differenza di punteggio sul dominio corrente prima e dopo il budget di veglia, misurata sullo sviluppo. Il log registra la variazione immediata per dominio dopo il reset, quando le colonne in uscita delle unità selezionate sono azzerate. Registra anche la variazione sui simboli meno frequenti secondo il training del dominio. È una sonda sui simboli rari. Per studiare competenze rare con significato linguistico occorre predisporre esempi etichettati.

**Budget.** Per ciascun braccio gli aggiornamenti previsti sono `initial_steps + generations × population × (awake_steps + sleep_steps)`. Il confronto verifica anche le posizioni di input elaborate dallo studente. Le strategie possono usare numeri diversi di target validi per il padding e quote di replay diverse. Il tempo effettivo include anche valutazioni, probe e inferenze del teacher. Nella strategia fissa tutto il budget aggiorna un solo modello, mentre nella selezione una parte addestra candidati poi scartati. Il confronto dell'espansione richiede anche di tenere conto del maggiore costo di ogni aggiornamento del modello allargato.

### Riprodurre i confronti inclusi

```powershell
python run.py --extended --compare --device cpu --seeds 42 43 44 --population 2 --generations 3 --width 32 --depth 1 --batch 12 --initial-steps 15 --awake-steps 5 --sleep-steps 8 --output runs/replica-toy
python run.py --benchmark text --compare --device cuda --amp --checkpoint-blocks --batch 2 --accum 2 --seeds 42 43 44 --generations 2 --population 2 --lineages 2 --initial-steps 12 --awake-steps 5 --sleep-steps 6 --output runs/replica-testo
```

Ogni confronto esegue sei strategie per seed e scrive `comparison.json`. Nel pacchetto sono inclusi i risultati degli esperimenti in `runs/toy-final` e `runs/text-final`. Il test finale viene valutato al termine di ciascuna traiettoria. Per ulteriori scelte basate su questi risultati, prepara nuovi test indipendenti.

### Risultati del pilota

Media del test finale sui tre semi 42, 43 e 44, a split costanti. Ogni dominio ha lo stesso peso nella media.

| Strategia | Accuratezza su quattro compiti ↑ | Loss sul testo, nat per token ↓ |
|---|---:|---:|
| Sequenziale | 14,4% | 2,682 |
| Replay e distillazione | 17,8% | 2,625 |
| Riciclo | 13,3% | 2,672 |
| Replay e riciclo, strategia fissa | 18,3% | 2,626 |
| Replay e riciclo, ricerca casuale | 17,2% | 2,735 |
| Replay e riciclo, evoluzione ereditaria | 16,1% | 2,707 |

Sul testo ogni prova ha completato 56 aggiornamenti, per 14.336 posizioni di input e fra 10.806 e 11.190 target validi. Il corpus dimostrativo comprende 30 documenti di training, 6 di sviluppo, 6 di selezione e 6 di test. In questo pilota il replay con distillazione a strategia fissa ha registrato la loss media più bassa. Lo scarto tra i due bracci fissi con replay è piccolo rispetto alla variabilità fra semi. La qualità linguistica del checkpoint è ancora rudimentale. I log per candidato e i risultati per seed consentono di verificare sia gli avanzamenti sia i rollback.

Sul codice originale, prima delle modifiche, sono stati riprodotti i tre test e lo smoke test CPU con il 96,7% medio su minimo e massimo. Il pilota a quattro compiti usa altri split, un modello più piccolo e un budget inferiore.

### Checkpoint e ripresa

Ogni generazione completata salva atomicamente `state.pt` con le linee, i geni, le metriche e il registro. `champion.pt` contiene il modello utilizzabile. `history.jsonl` include sviluppo, selezione, budget di ogni candidato, tempo e picco di memoria allocata. `result.json` contiene il test finale, l'identità degli split e il budget complessivo.

Per sospendere il lavoro usa `--stop-after N`. Per riprenderlo ripeti lo stesso comando con `--resume` e senza `--stop-after`. Ripartire dopo un'interruzione ricalcola al massimo la generazione in corso dopo l'ultimo checkpoint. Il programma verifica configurazione e fingerprint del corpus. Modificare il numero totale di generazioni cambia il calendario dei compiti, quindi richiede un nuovo esperimento. Il test di ripartenza verifica l'identità dei pesi su CPU. Le repliche CUDA possono variare con hardware, driver e kernel.

## Scala del modello

| Profilo linguistico | Larghezza | Blocchi | Parametri con contesto 64 |
|---|---:|---:|---:|
| `proto` | 192 | 4 | 1.841.856 |
| `mini` | 384 | 10 | 17.869.440 |
| `target` | 768 | 14 | 99.479.808 |

```powershell
python run.py --benchmark text --scale target --profile-only
python run.py --benchmark text --scale target --device cuda --amp --checkpoint-blocks --context 64 --batch 1 --profile-step --output runs/misura-target
```

Il primo comando conta i parametri senza allocare i pesi. Il secondo esegue un singolo aggiornamento AdamW da zero e registra in `profile.json` il tempo, gli aggiornamenti effettivi e la memoria PyTorch allocata e riservata. Contesto, batch, accumulo e uso di checkpointing sono parte della misura. Lo studio a scala piena richiede un corpus più ampio, un budget di token e un controllo preaddestrato indipendente. Il dreaming verificato rimane una possibile estensione del dossier.

La misura inclusa in `runs/target-profile/profile.json` è stata eseguita sulla RTX 3050 Laptop GPU da 4 GB con PyTorch 2.1.2+cu118. Con 99.479.808 parametri, micro-batch 1, contesto 64, AMP e checkpointing dei blocchi, AdamW ha completato un aggiornamento. Il picco PyTorch è stato di 1,87 GiB allocati e 2,08 GiB riservati. La misura copre quel singolo aggiornamento. Durata del pretraining, memoria dell'intero ciclo evolutivo e qualità del modello a questa scala restano da verificare.

## Organizzazione del codice

`neurosleep/data.py` gestisce corpus, tokenizer e split. `model.py` contiene Transformer, riciclo e ridimensionamento. `learning.py` implementa genetica, replay, distillazione e metriche. `engine.py` governa linee evolutive, esperimenti e checkpoint. `run.py` espone training, confronti e profiling. `generate.py` carica un champion linguistico e campiona testo.

```text
neurosleep/    libreria (dati, modello, apprendimento, motore evolutivo)
experiments/   studi singoli sui compiti aritmetici 0–99
run.py         training evolutivo e confronti (toy e testo)
generate.py    campionamento dal champion linguistico
tests/         test unitari
examples/      corpus italiano dimostrativo
docs/          visione di ricerca, dossier, passaggio di consegne originale
runs/          risultati (ignorati da git); runs/logs/ contiene i log stderr
```

### Esperimenti

Si lanciano dalla cartella del progetto con `python -m experiments.NOME`, perché importano `neurosleep` e si importano a vicenda. Ogni report è nella cartella dei risultati.

| Studio | Script | Risultati |
|---|---|---|
| Ripasso puro su minimo/massimo | `replay_minmax` | `runs/minmax-replay` |
| Ripasso con distillazione | `distill_minmax` (dopo `replay_minmax`) | `runs/minmax-distillation` |
| Minimo e massimo da 0 a 99 | `minmax100` | `runs/minmax100` |
| Batteria di plasticità e riciclo | `plasticity100`, poi `plasticity_probe`, `plasticity_single`, `plasticity_report`, `plasticity_plot` (dopo `minmax100`) | `runs/plasticity100` |
| Sogni verificati | `dream100`, `dream100_controls`, `dream100_reward` | `runs/dream100` |
| Sogni: budget, training lungo, cinque abilità, ibridi | `dream100_budget`, `dream100_long`, `dream100_sequence`, `dream100_hybrid` | `runs/dream100/{budget,long,sequence}` |
| Report dei sogni | `dream100_report` | `runs/dream100/NeuroSleep_Sogni_Verificati.md` |
| Aritmetica continua a scala mini (17,9M): 9 varianti, sogni alla "Language Models Need Sleep" | `math_mini` (`--curve` per le curve di apprendimento, `--report` per la tabella) | `runs/math-mini/REPORT.md` |

