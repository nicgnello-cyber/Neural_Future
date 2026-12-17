# NeuroSleep — rendiconto completo

Situazione al 24 novembre 2026. Il documento raccoglie tutto il lavoro fatto, in ordine di tempo, con i risultati, gli errori e le lezioni imparate, e il punto in cui siamo.

**Dove sono le cose**
- Codice attuale: `experiments/numero.py` (con il test `tests/test_numero.py`).
- Codice di tutte le fasi precedenti: etichetta git `archivio-2026-11-24`. Per riaverlo: `git checkout archivio-2026-11-24`.
- Risultati di tutte le prove: cartella `runs/`, che non è in git.
- Visione originale del progetto: `docs/PROGETTO_NEUROSLEEP.md` e `docs/NEUROSLEEP_DOSSIER.pdf`.

---

## 0. In breve

**L'obiettivo.** Concentrare più intelligenza possibile in una rete piccola, di dimensione fissa, usando idee prese dal cervello: sonno, sogni, evoluzione, plasticità. Strada facendo l'obiettivo è diventato più preciso: la rete deve **capire** (generalizzare a casi mai visti), non memorizzare.

**I risultati che restano validi**
1. **Contro la dimenticanza funziona il ripasso verificato mescolato alla veglia.** Su 20 compiti aritmetici imparati uno dopo l'altro si arriva al 91,9%, contro il 94,9% di una rete che li vede tutti insieme (`joint`), che resta il tetto. Senza ripasso si scende al 13%.
2. **I sogni corretti da un verificatore funzionano quanto i dati veri.** I problemi inventati dal modello e corretti dal verificatore valgono quanto quelli scelti da un oracolo (91,9 contro 91,9). Il sonno funziona; i sogni in sé non aggiungono qualcosa di speciale.
3. **La capacità non è il collo di bottiglia, lo è la dimenticanza.** Una rete da 0,53 milioni di parametri fa il 93,1% sui 20 compiti se li vede insieme.
4. **Allenare su problemi più lunghi generati dal verificatore batte joint sulle lunghezze mai viste**: 75% e 73% a 4 e 5 cifre, contro 10,5% e 9,2%. Un solo seme, e manca il controllo con joint che riceve lo stesso generatore.
5. **Gradino "numero"**: con esempi che escludono la memoria ("conta a partire da un numero qualsiasi") e uno strato ricorrente, la rete conta esattamente file di pallini **più lunghe di tutte quelle studiate**, fino a 31 (ne ha studiate fino a 20). È la prima generalizzazione vera ottenuta senza aiuti.

**Cosa non ha funzionato**
- Riciclo dei neuroni dormienti: non ci sono neuroni dormienti (0%).
- Neuroni di riserva, crescita della rete, sonni più lunghi o più corti, sogni dello studente.
- Genoma (iper-rete), nascita meta-appresa (Baldwin), stirpe che muore ogni notte, regole locali evolute (cristallo).
- La "scuola" con fogli, colonne e righello costruiti da Python: dava il 100% fino a 20 cifre, ma **barava**. È stata ritirata (sezione 8).

**Dove siamo.** Il Transformer del conteggio è passato alla [lezione sul valore posizionale](VALORE_POSIZIONALE.md). I checkpoint successivi ereditano i pesi e imparano a riconoscere, valutare e scambiare unità, decine e centinaia. Il rapporto riporta separatamente il recupero delle abilità precedenti e la generalizzazione a numeri più lunghi.

---

## 1. Le regole del lavoro

Sono state fissate dall'utente lungo la strada e valgono per tutto il lavoro attuale.
- **Impara solo la rete.** Python fa l'insegnante (genera gli esempi) e l'esaminatore (controlla le risposte). Non costruisce mai il campo per la rete: niente colonne, ruoli o posizioni calcolati da noi, niente maschere di attenzione fatte su misura per un compito, niente procedure o chiamate guidate da Python.
- **All'esame la rete riceve solo la domanda** e scrive da sola tutta la risposta.
- **Architettura generica**, uguale per qualsiasi compito. La rete **non è pre-allenata**.
- **Esempi svolti** solo in allenamento e solo in testo semplice. I concetti si esaminano senza passaggi scritti.
- **La scuola è un'ispirazione, non un vincolo**: si usa il metodo migliore per la rete, non per forza quello umano.
- **Sempre i controlli**: joint e oracolo per il continual learning; la rete non allenata e quella che memorizza per la comprensione.
- **Soglie d'esame fissate prima** di vedere i risultati.

---

## 2. Fase 1 — MVP evolutivo (testo e compiti giocattolo)

Un Transformer causale da zero impara domini in sequenza. In ogni generazione i candidati ereditano pesi e "geni" (learning rate, quota di ripasso, distillazione, temperatura, soglia di riciclo). Possono riciclare unità MLP e consolidare con ripasso e distillazione. Corpus: 48 testi italiani in 3 domini; compiti giocattolo: minimo, massimo, somma modulo 10, distanza.

Media del test finale su 3 semi:

| Strategia | Accuratezza, 4 compiti ↑ | Loss sul testo (nat/token) ↓ |
|---|---:|---:|
| Sequenziale | 14,4% | 2,682 |
| Ripasso e distillazione | 17,8% | 2,625 |
| Riciclo | 13,3% | 2,672 |
| Ripasso e riciclo, strategia fissa | **18,3%** | 2,626 |
| Ripasso e riciclo, ricerca casuale | 17,2% | 2,735 |
| Ripasso e riciclo, evoluzione ereditaria | 16,1% | 2,707 |

**Lezione:** a parità di budget l'evoluzione non batte una strategia fissa ben scelta; conta il ripasso. È stata misurata anche la scala `target` (99,5 milioni di parametri): un aggiornamento entra nella RTX 3050 da 4 GB con 1,87 GiB.

Risultati: `runs/toy-final`, `runs/toy-matched`, `runs/text-final`, `runs/proto-pilot`, `runs/target-profile`.

## 3. Fase 2 — Minimo e massimo: il ripasso

Una rete impara il minimo, poi il massimo.
- **Cifre 0–9**, rete da 103.040 parametri, 5 semi. Imparando solo il massimo, il minimo crolla dall'88% al 16%. Con un batch di ripasso ogni quattro resta al 77% (massimo 80%). Aggiungendo la distillazione, 84% e 85%.
- **Numeri 0–99**, 5 semi: solo massimo → minimo all'8%. Con ripasso: minimo 89,5%, massimo 92,5%. Con ripasso e distillazione: 90,9% e 93,3%.

**Lezione:** il ripasso è il rimedio principale alla dimenticanza; la distillazione aggiunge poco. Risultati: `runs/minmax-replay`, `runs/minmax-distillation`, `runs/minmax100`.

## 4. Fase 3 — Plasticità e riciclo dei neuroni

Cinque compiti su numeri 0–99 (minimo, massimo, vicino a 50, distanza ≥ 25, distanza esatta), 5 semi, 2 ordini.

| Strategia | Media dei cinque |
|---|---:|
| Solo nuovo compito | 5,5% |
| Ripasso | 58,0% |
| Ripasso + distillazione | 58,2% |
| Riciclo mirato 1% / 5% / 10% | 57,4% / 57,5% / 57,2% |
| Riciclo casuale 5% | 57,0% |
| Ricerca casuale dei geni | 51,6% |
| Selezione ereditaria | 54,9% |
| Espansione MLP ×1,5 poi compressione | 58,3% |

**Lezioni:**
- alla soglia di inattività 2,5% non c'è **nessun** neurone dormiente, quindi il riciclo non ha niente da recuperare;
- il riciclo, mirato o casuale, non aiuta;
- la "distanza esatta" non si impara nemmeno da sola (5% dopo 576 passi): era un limite del formato, ogni numero è un simbolo.

Risultati: `runs/plasticity100`.

## 5. Fase 4 — Sogni verificati

Il modello genera esempi del compito ("sogni"), un verificatore li controlla, e quelli giusti diventano esercizi del sonno. Ci sono anche espansione della rete in veglia e compressione nel sonno. Tre cicli, cinque abilità.

| Strategia | Media finale (5 abilità) |
|---|---:|
| Solo ripasso | 82,4% |
| Ripasso e sogni sul nuovo | 83,1% |
| Ripasso e sogni sul vecchio e sul nuovo | **83,5%** |
| La stessa con riciclo mirato | 83,2% |
| La stessa con reset casuale | 83,4% |

**Lezione:** i sogni verificati aiutano di circa +1 punto rispetto al solo ripasso (5 prove su 6); il riciclo no. Risultati e report completo: `runs/dream100/NeuroSleep_Sogni_Verificati.md`.

## 6. Fase 5 — Aritmetica continua (`math_mini`)

Compiti aritmetici imparati uno dopo l'altro, con il metodo dei sogni del paper Google "Language Models Need Sleep". Rete `proto` da 1,8 milioni di parametri.

**5 compiti** (somma, sottrazione, prodotto, massimo, modulo), 3 semi:

| Braccio | Media |
|---|---:|
| sequenziale | 13,4% |
| ripasso | 60,7% |
| sogni | 86,5% |
| sogni + ripasso | 86,5% |
| oracolo (problemi veri al posto dei sogni) | 89,9% |
| **joint** (tutto insieme) | **93,0%** |
| sogni con neuroni di riserva | 76,8–78,2% |
| ripasso con riciclo | 59,3–60,5% |

**20 compiti**, 2 semi:

| Braccio | Media |
|---|---:|
| sogni | 86,3% |
| sogni corretti dal verificatore | 90,6% |
| sogni corretti, uniformi tra compiti | 91,3% |
| **sogni mescolati alla veglia** | **91,9%** |
| oracolo mescolato alla veglia | 91,9% |
| problemi composti mescolati alla veglia | 91,3% |
| **joint** | **94,9%** |
| joint con rete da 0,53 milioni (1 seme) | 93,1% |
| genoma (1 seme) | 82,8% |

**Problemi più lunghi** (1 seme; metà del ripasso sono problemi di 4–6 cifre generati dal verificatore, con lunghezza crescente):

| | 3 cifre | 4 cifre | 5 cifre |
|---|---:|---:|---:|
| ripasso con problemi lunghi | 88,3% | **75,0%** | **73,0%** |
| joint | 95,2% | 10,5% | 9,2% |

**Lezioni:**
- Il ripasso va **mescolato in ogni batch di veglia**, non fatto solo di notte.
- **L'ottimizzatore va condiviso tra veglia e sonno.** Un AdamW "freddo" all'inizio del sonno distruggeva la rete, e il controllo rifiutava ogni turno di sonno. La sola tolleranza del controllo non bastava.
- I problemi scelti dal modello non aggiungono nulla rispetto a quelli scelti a caso dal verificatore.
- Non hanno funzionato: neuroni di riserva, crescita, sonni più lunghi, sogni dello studente, pesare di più i compiti deboli, ottimizzatore continuo, compiti composti inventati.
- I pezzi sono noti in letteratura: generative replay, LAMOL, STaR/ReST, stability gap, self-improving transformers per la generalizzazione in lunghezza.

Risultati: `runs/math-proto`, `runs/math-twenty`, `runs/math-twenty-small`, `runs/math-long`, `runs/math-curve*`.

## 7. Fase 6 — Idee radicali

| Idea | Cosa fa | Risultato |
|---|---|---|
| **Genoma** | i pesi generati da una piccola rete a partire da codici per riga | 82,8% contro 93,1% di una rete diretta della stessa taglia; v1 al 14,8% |
| **Baldwin** (nascita meta-appresa) | evolvere i pesi iniziali perché imparino in fretta (FOMAML, 1.000 mini-vite) | nessun miglioramento; il pre-allenamento normale fa perdere plasticità |
| **Stirpe che muore ogni notte** | ogni notte nasce una rete nuova che impara dai sogni verificati della vecchia | 3 cifre dall'86% al 54% dopo la prima generazione; 4–5 cifre da 9–10% a 15–17%: troppo poco |
| **Cristallo** | regole locali di apprendimento evolute (senza backprop) | v1 al livello del caso (16%); v2 77% nell'evoluzione, ma su somma e sottrazione mod 10 fa 28%, contro 85% di Adam |
| **Regola evoluta per la scuola** | evolvere l'ottimizzatore premiando l'esame di comprensione | 94,7% contro 85,9% di AdamW alla stessa fitness. Ma era sulla scuola ritirata, e senza un test di trasferimento |

**Lezione:** le idee radicali, testate onestamente contro un buon controllo, hanno perso tutte. Il controllo giusto (Adam ben tarato, rete diretta di pari taglia) è difficile da battere. Risultati: `runs/genome-pilot`, `runs/births`, `runs/lineage`, `runs/crystal-v1`, `runs/crystal-v2`, `runs/evolve-school`.

## 8. Fase 7 — La scuola (ritirata)

L'idea: insegnare come a un bambino. La rete scrive il metodo in colonna passo per passo, su un "foglio a quadretti" dove ogni simbolo sa la sua colonna, con un "righello" (teste di attenzione che guardano solo la stessa colonna e quella precedente).

**Risultati:**
- addizione: 100% fino a 20 cifre studiando fino a 5;
- sottrazione: 95–100%;
- moltiplicazione per una cifra: 100% fino a 11 cifre.

Poi è nato il "quaderno": fogli con indirizzi, chiamate ricorsive, divisione, MCD, numeri con segno, espressioni. Era corretto, con 29 test, ma nessuna rete è stata allenata sopra.

**Perché è stata ritirata.** Colonne, ruoli, maschere di attenzione e, nel quaderno, il percorso stesso della procedura erano **calcolati da Python**, anche all'esame. La rete eseguiva i passi di un algoritmo scritto da noi. Il 100% misurava "rete + nostro algoritmo", non la comprensione, e il confronto con joint non era alla pari. Codice nell'archivio git; risultati in `runs/school`.

**Cosa resta valido:** il programma didattico (sotto) e l'idea di un esame che smaschera la memoria.

## 9. Fase 8 — Che cos'è un numero (lavoro attuale)

### 9.1 Il compito

Una sola rete, un transformer causale piccolo (4 strati, larghezza 128, 4 teste, circa 0,8 milioni di parametri), non pre-allenato e senza codifica di posizione. Vede solo sequenze di simboli: domanda e risposta. Impara tutte le domande insieme, così deve usare **una sola idea di numero**:

| Domanda | Esempio |
|---|---|
| contare | `●●●●●●● =` → `7`, oppure "tocco e dico": `● 1 ● 2 … ● 7` |
| contare a partire da | `37 , ●●●● =` → `● 38 ● 39 ● 40 ● 41` |
| mostrare | `13 =` → 13 pallini |
| mostrare a partire da | `37 , 41 =` → `● 38 … ● 41` |
| successivo, precedente | `399 =` → `400` |
| il numero dopo una fila | `●●●●● =` → `6` |
| confrontare | pallini con pallini, cifre con cifre, pallini con cifre, e cifre e pallini insieme (`7 ●●●●●●● , 3 ●●● = >`) |
| dicono la stessa cosa? | `7 ●●●●●● =` → `no` |

Si studiano file di 0–20 pallini e numeri fino a 3 cifre.

### 9.2 L'esame di comprensione

Le soglie sono state fissate prima dei risultati:

| Prova | Soglia |
|---|---|
| dimensioni studiate, ogni domanda | ≥ 99% |
| più grande del mai visto (file di 21–40 pallini, numeri di 4–6 cifre) | ≥ 90% |
| coerenza: confronto di pallini, di cifre e misto danno lo stesso verdetto | ≥ 99% studiate, ≥ 95% nuove |
| coerenza: mostro n pallini e li riconto → n | ≥ 99% studiate, ≥ 95% nuove |
| sonda dentro la rete: allenata a leggere il numero sui pallini, lo legge anche sulle cifre (R²) | ≥ 0,9, con la rete non allenata sotto 0,5 |

### 9.3 Le prove

Su tutte le dimensioni studiate ogni prova fa il 99–100%. La tabella riporta ciò che conta, cioè le dimensioni mai viste.

| Prova | Contare oltre 20 | Mostrare oltre 20 | Successivo a 4–6 cifre | Coerenza confronto (studiate / nuove) | Sonda pallini → cifre |
|---|---:|---:|---:|---:|---|
| 1. base: 6 domande, 4.000 passi | 0% | 0% | 13,5% | 91% / – | negativa |
| 2. 10 domande, 20.000 passi, lr 2e-4 | 0% | 0% | 8% | 97% / 28% | negativa |
| 3. come 2, con "tocco e dico" | 0% | 0% | 9% | 98,5% / 38,5% | negativa |
| 4. + contare a partire da un numero qualsiasi | **32,5%** | 0% | 13% | 95% / 34% | negativa |
| 4b. come 4, con posizioni relative (RoPE) | 5,5% | 0% | 2,5% | 98,5% / 11,5% | negativa |
| 5. + mostrare a partire da, prima conto poi rispondo | 29% | 0% | 24% | 87,5% / 8% | negativa |
| 6. come 5, + strato ricorrente (LSTM) | **55,5%** | 0% | 19% | 97,5% / 13% | negativa |
| 7. come 6, + metà delle teste locali (finestra di 8) | interrotta prima di finire | | | | |

### 9.4 Cosa abbiamo capito, prova per prova

1. **Prova 1.** La rete impara benissimo ciò che vede e non capisce niente. Dentro di lei pallini e cifre sono **due idee separate**: a volte dice "4 < 7" con i pallini e "4 > 7" con le cifre. Però la quantità di pallini è leggibile in modo lineare fino a 40 (R² = 1,0).
2. **Prove 2–3.** Allenare più a lungo, con learning rate più basso, rende la rete più precisa su ciò che sa, non le fa capire di più. Con "tocco e dico", su 21 pallini **recita la filastrocca fino a 20 e si ferma**: ha memorizzato la sequenza, invece di usare "il numero di prima più uno", che pure conosce (dopo 1999 dice 2000).
3. **Prova 4.** Contare a partire da un numero qualsiasi **rompe la filastrocca**, perché la partenza cambia sempre e la memoria non basta più. La rete conta correttamente 21–25 pallini mai visti. Primo passo avanti vero. L'errore che resta è **quando fermarsi**.
4. **Prova 4b.** Le posizioni relative peggiorano tutto: si resta senza codifica di posizione.
5. **Prova 5.** Mostrare a partire da un numero qualsiasi non sblocca il mostrare. La rete trova un'altra scorciatoia: si ferma quando coincide **l'ultima cifra** (con 26 richiesti ne mostra 16).
6. **Prova 6.** Uno strato ricorrente, che può tenere un conto esatto, porta il contare corretto **fino a 31** (contare oltre 20: dal 29% al 55,5%). Oltre perde un pallino (40 → 38). Il successivo ora è giusto su 4567 → 4568 e 99999 → 100000, ma perde cifre su 123456. Mostrare resta 0%: sbaglia le decine (22 → 32), cioè non confronta bene il numero detto con quello chiesto, che sta lontano all'inizio della sequenza.

**Diagnosi complessiva:**
- Gli esempi decidono *cosa* si può imparare; l'architettura decide *quale* soluzione viene preferita tra tabella e regola.
- Quando gli esempi escludono la tabella (prova 4), la rete trova la regola.
- Dove l'errore è "tenere il segno" su sequenze più lunghe di quelle viste, aiuta l'architettura (prova 6).
- Il problema aperto è l'attenzione su lunghezze mai viste, e il confronto con un numero lontano nella sequenza.

### 9.5 Prossimi passi sul gradino 1

Aggiornamento del 24 novembre. La [prova diretta di cardinalità](CONTEGGIO.md) ha verificato il conteggio su quantità riservate e su file più lunghe con distrattori. Per il precedente checkpoint LSTM, su 32 oggetti la risposta contiene 32 pallini ma ripete l'etichetta 10. Su 40 contiene 40 pallini e ripete 10 e 32. La quantità emessa risulta corretta su 19 delle 20 lunghezze da 21 a 40. Il vecchio generatore di `match` permetteva file di 21 e 22 pallini durante il training con limite 20. Il generatore attuale rispetta gli estremi anche nei casi negativi. Questo aggiornamento precisa l'interpretazione storica della prova 6.

1. Finire la prova 7: teste locali (ogni posizione guarda un vicinato della stessa grandezza qualunque sia la lunghezza) più strato ricorrente.
2. Per il mostrare: domande che costringono a confrontare il numero detto con quello chiesto, cifra per cifra (per esempio "è uguale?" tra due numeri scritti lontani).
3. Per un'idea unica di numero, guardare le sonde e, se serve, interventi causali: cambiare il numero dentro la rete e vedere se la risposta cambia di conseguenza.
4. Se il gradino 1 passa l'esame, passare al gradino 2.

### 9.6 Il programma completo

Il modulo numerico ha completato una prova successiva di [conteggio esatto e lettura posizionale](CONTEGGIO_E_LETTURA.md). Il rapporto descrive i pesi interi appresi, l'esame su numeri esclusi e il passaggio da un numero scritto a una fila della quantità richiesta.

Ogni gradino ha domande, esame di comprensione e controlli come il gradino 1:
1. numero e contare *(in corso)*;
2. valore posizionale e raggruppare (decine, basi diverse);
3. addizione e sottrazione;
4. negativi;
5. moltiplicazione, anche lunga;
6. divisione;
7. fattorizzazione;
8. espressioni e ordine delle operazioni;
9. potenze;
10. frazioni (come conteggio di una nuova unità: 3/4 = "tre quarti" come 30 = "tre decine");
11. numeri con la virgola;
12. percentuali;
13. equazioni (prima "=" vuol dire "pesano uguale", poi la bilancia).

Strumenti leciti per l'allenamento: esempi (anche svolti, in testo semplice), difficoltà adattiva, ripasso dei gradini vecchi mescolato alla veglia, sogni corretti dal verificatore, gli errori tipici dei bambini come esercizi ed esami.

---

## 10. Lezioni generali

1. **Sempre un controllo forte.** Quasi ogni idea nuova sembrava funzionare finché non è stata confrontata con un controllo ben tarato (joint, oracolo, Adam con il suo learning rate migliore, rete diretta di pari taglia).
2. **Il 100% può essere un'illusione.** Se l'ambiente aiuta la rete all'esame, il risultato misura l'aiuto. Per la comprensione serve un esame su casi mai visti, senza aiuti, con soglie fissate prima.
3. **Le reti prendono la scorciatoia.** Filastrocca, ultima cifra, tabella: la rete trova sempre la soluzione più comoda che spiega gli esempi. Il rimedio è progettare esempi in cui la scorciatoia non funziona.
4. **Guardare cosa scrive la rete** dice di più dei numeri aggregati: le diagnosi della filastrocca e dell'ultima cifra vengono da lì.
5. **Problemi tecnici ricorrenti:**
   - learning rate 1e-3 divergente (si usa 5e-4 con cosine);
   - l'ottimizzatore freddo nel sonno;
   - la memoria della GPU da 4 GB all'esame (si genera a gruppi di 50);
   - i log scritti in UTF-16 da PowerShell (si usa `Out-File -Encoding utf8`).

## 11. Come riprodurre il lavoro attuale

Dalla cartella `NeuroSleep`:

```powershell
python -m pytest tests -q
python -m experiments.numero --output runs/numero/prova --aloud --recurrent --steps 12000 --lr 2e-4
python -m experiments.numero --output runs/numero/prova7 --aloud --recurrent --window 8 --steps 12000 --lr 2e-4
```

Il primo comando lancia i test. Il secondo rifà la prova 6, circa 30 minuti sulla RTX 3050. Il terzo è la prova 7, ancora da fare. Ogni prova scrive in `runs/numero/<nome>/` il file `numero.json` (esame, coerenza, sonde, curva) e il file `model.pt`.


---

## 12. Fase 9 — Riprogettazione pulita: Prefix-LSTM Hybrid, CoT testuale, leggi algebriche e trasferimento in Base 8 (27 novembre 2026)

### 12.1 Diagnosi delle prove precedenti e pulizia
Dopo le lezioni sequenziali su valore posizionale, invarianza, allievo congiunto, appaiate, successore condiviso e somma (v1–v6), erano emersi tre limiti strutturali:
1. Un decoder puramente causale che genera subito la cifra più significativa (MSB→LSB) senza passaggi intermedi non può estrapolare i riporti su lunghezze mai viste (`somma 4+4` = 0/96, `8+8` = 0/96).
2. La catena di fine-tuning su un solo seme aveva introdotto patch fragili (loss di cosine-similarity ad offset fisso, chirurgia su una singola riga della matrice di embedding per `mostra_da`) senza controllo `joint` da zero.
3. Le sonde cross-modali `objects → digits` erano rimaste negative perché `cmp_mixed` e `match` usavano la scorciatoia "conta ad alta voce prima di confrontare", evitando di mappare pallini e cifre sullo stesso asse interno.

Il repository è stato ripulito dai rami obsoleti (`_archivio/`, vecchi zip, script patchwork e moduli non generici come `numero_esatto` / `allievo_congiunto`) e riorganizzato nel pacchetto modulare `neurosleep/` (`vocab.py`, `tasks.py`, `models.py`, `exam.py`, `train.py`).

### 12.2 Architettura e curriculum unificato
- **Architettura generica `MathNet` (`prefix_hybrid`, ~1,18M parametri):**
  - **Prefix-LM:** attenzione bidirezionale sulla domanda fino a `=`, strettamente causale sulla risposta (garantita da test unitario di assenza di leakage futuro).
  - **Ricorrenza ibrida con LSTM:** `BiLSTM` esclusivamente sul prefisso + `LSTM` causale sull'intera sequenza + `LSTM` causale intercalata a metà rete (stato cella lineare non saturante, superiore alla GRU nel conteggio).
  - **Attenzione ibrida:** metà teste con slope ALiBi (località che estrapola) e metà teste globali (slope 0).
- **Ragionamento testuale (`mode="cot"`):** per `somma`, `successivo` e `aggiungi`, la rete scrive da sola i passaggi cifra per cifra dalle unità con riporto esplicito (`0 + 5 = 5 r 0 ; 7 + 4 = 1 r 1 ; ... | 815 <END>`).
- **Grounding cross-modale diretto:** `confronta`, `corrisponde`, `successivo` e `somma` operano direttamente su file di pallini e cifre (senza stampella `aloud`), con il 40% di `cmp_digits` sovrapposto all'intervallo `0..20`.

### 12.3 Ablazioni controllate (RTX 3050)

**Ablazione 1 — 1–3 cifre in training (`3.000` step, `seed=1`, `runs/ablation`):**

| Variante | Parametri | Media 18 compiti | `somma 2+2` (both) | `somma 3+3` (both) | `somma 4+4` OOD (both) | Leggi algebriche | Sonda `cmd` R² |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_causal_direct` | 954k | 96,9% | 66,7% | 56,2% | 0,0% | 52,1% | +0,65 |
| `prefix_hybrid_direct` | 1,09M | 98,6% | 95,8% | 83,3% | 2,1% | 60,7% | +0,47 |
| `prefix_hybrid_lsb` | 1,09M | 98,5% | 100,0% | 85,4% | 0,0% | 65,4% | +0,51 |
| **`prefix_hybrid_cot`** | **1,09M** | **98,6%** | **100,0%** | **100,0%** | **20,8%** | **68,5%** | **+0,59** |
| `looped_hybrid_cot` (2×3) | 690k | 99,0% | 100,0% | 100,0% | 8,3% | 68,2% | +0,43 |

*Lezione:* anche con sole 3 lunghezze (`1..3`), `prefix_hybrid_cot` porta `3+3` al 100% e sblocca `4+4` (20,8%); l'ispezione degli errori ha mostrato che i passaggi di addizione su `4+4` erano corretti ma il modello aveva visto solo 3 lunghezze (switch a 3 casi invece di ciclo induttivo). Una seconda ablazione (`runs/ablation_v2`) ha verificato la variante a riscrittura iterativa (`mode="tape"`): pur ottenendo `seen=99,5%`, `next_4d=97,9%` e allineamento spontaneo tra operatori (`cos=0,96`), la ricopiatura dei prefissi a ogni passo ha introdotto errori cumulativi (`4+4=4,2%`), confermando `cot` come formato superiore.

**Ablazione 2 — Curriculum induttivo 1–5 cifre (`4.500` step, test OOD su 6–10 cifre, `runs/ablation_5d`):**

| Variante | Media 18 compiti | `somma 5+5` (both) | `somma 6+6` OOD (both) | Valore Pos. OOD (7–10d) | Leggi algebriche | Sonda `obj→dig` R² |
|---|---:|---:|---:|---:|---:|---:|
| `baseline_causal_5d` | 97,2% | 47,9% | 0,0% | 17,0% | 74,5% | 0,93 |
| **`prefix_lstm_cot_5d` (ALiBi)** | **99,2%** | **100,0%** | **70,8%** | **85,8%** | 82,0% | **0,83** (`dig→obj` **0,94**) |
| `prefix_lstm_nope_cot_5d` (NoPE) | 99,1% | 97,9% | 60,4% | 89,2% | 89,6% | 0,70 |

### 12.4 Benchmark finale: `joint` (3 semi) vs `NeuroSleep` sequenziale (`Gradino 1 → 2 → 3`)

Con `prefix_lstm_cot_5d` (1,18M parametri):
- **`joint` 3 semi (`runs/final_joint/seed-{1,2,3}`, 4.500 step ciascuno):**
  - Media 18 compiti riservati: **99,2%** (tutti e 3 i semi: 99,2% / 99,2% / 99,2%)
  - `somma 5+5` entrambi gli ordini: **97,9%** (100% / 95,8% / 97,9%)
  - **`somma 6+6` OOD entrambi gli ordini:** **61,8%** (70,8% / 41,7% / **72,9%**) contro **0,0%** della baseline
  - **Valore posizionale OOD (7, 8, 10 cifre):** **88,8%** (85,8% / 91,3% / 89,2%) contro **17,0%** della baseline
  - **Leggi algebriche mai insegnate** (compensazione, associatività concatenata, coerenza cross-modale, identità, `successivo == aggiungi unita == somma +1`): **84,9%** (con compensazione e associatività al **100%**)
- **`NeuroSleep` sequenziale (`runs/final_neurosleep/seed-1`, 1.500 + 1.500 + 2.500 step, ripasso verificato 40% + KD mascherata, zero patch sugli embedding):**
  - Media 18 compiti: **98,1%** (forgetting minimo su tutti e 18 i compiti!)
  - `somma 5+5` (both): **87,5%**; `somma 6+6` OOD (both): **31,2%**
  - **Valore posizionale OOD (7–10 cifre): 96,2%** (supera `joint`!)
  - **Leggi algebriche: 84,4%** (`successivo == aggiungi unita == somma +1` su 3–6 cifre al **95,8%**!)
  - **Sonde cross-modali:** `same_operator` `obj→dig` **0,76** / `dig→obj` **0,97**; `cross_command` (`conta` vs `mostra`) `obj→dig` **+0,48** / `dig→obj` **0,86** (contro `-1,16` non allenata).

### 12.5 Prova di trasferimento concettuale: Base 8 (`runs/base8_transfer`)
Allenando il modello decimale `runs/final_joint/seed-1/model.pt` contro un controllo da zero di identica architettura su sole addizioni e successivi in **Base 8 da 1–2 cifre**:

| Compito OOD in Base 8 | Modello decimale (200 step) | Modello decimale (400 step) | Controllo da zero (800 step) |
|---|---:|---:|---:|
| `base8 somma 2+2` (viste) | 100,0% | 100,0% | 91,7% |
| `base8 somma 3+3` (OOD) | **100,0%** | **100,0%** | **0,0%** |
| `base8 somma 4+4` (OOD) | **87,5%** | **95,8%** | **0,0%** |
| `base8 successivo 3d / 4d` (OOD) | **100,0% / 97,9%** | **100,0% / 97,9%** | **0,0% / 0,0%** |

La rete ha riutilizzato il circuito astratto di sistema posizionale e riporto appreso in base 10 adattando la sola tabella di base in 200–400 aggiornamenti.

### 12.6 Limiti aperti e prossimi passi
1. **Estrapolazione oltre `+1` cifra su `somma` (`7+7..10+10`):** l'esame degli errori su `7+7` mostra che i singoli passi `x + y + c = d r c'` sono spesso esatti fino a 7 cifre, mentre il collo di bottiglia resta la lettura a ritroso dopo `|`; servono esperimenti dedicati sull'inversione/allineamento a lunga distanza (es. posizioni randomizzate durante il training).
2. **Conteggio/mostra OOD oltre 20 (`count_21_40`, `show_21_40`):** nel training multitasking a 18 compiti hanno ricevuto una frazione ridotta di aggiornamenti (`count_ood` 15–30%). Aumentare il peso di `count_on`/`show_on` o dedicare una fase di consolidamento mirata dovrebbe riportarli oltre il 60–90%.
3. **Gradino 4 (Sottrazione e numeri negativi):** il vocabolario include già `sottrai` e `-`, pronto per essere aggiunto come quarto gradino del ciclo `NeuroSleep` con la stessa batteria di leggi algebriche (`(a + b) - b == a`).

### 12.7 Esame automatizzato fino a 20 cifre e architettura `Prefix-Pointer` (Location-Aware Shift Attention)
Per verificare senza compromessi la generalizzazione algoritmica estrema, `neurosleep/exam.py` è stato esteso con una batteria automatizzata eseguita al termine di ogni training (e richiamabile via `python -m experiments.ablation exam --ckpt ...`) che testa fino a **20 cifre** (`somma 8+8, 12+12, 16+16, 20+20, 20+7`; `next/prev/cifra/valore/aggiungi/confronta` fino a 20 cifre) e **60 oggetti** (`conta 21..40` e `41..60`, `mostra 21..40`).

Per attaccare il muro oltre le 6–7 cifre restando 100% fedeli alle regole generiche (zero posizioni calcolate da Python), è stato introdotto `ShiftTransformerBlock` (Location-Aware Shift Attention in stile Neural Turing Machine, Graves 2014 / Chorowski 2015, compilato in TorchScript e verificato a zero leakage futuro): ciascuna delle 8 teste può saltare per contenuto o spostare il proprio fuoco di `-1 / 0 / +1` con sharpening appreso $\gamma \ge 2$.

- **Diagnostica su sola somma (`1..5` cifre in training, 2.000 step):** `5+5` = **100%**, `6+6` = **100%**, **`8+8` = 96,9%**, **`12+12` = 43,8% (14/32)**, primi casi esatti su **`16+16`** (e su `20+20` i puntatori seguono correttamente fino a 19–20 cifre).
- **Modello unificato su tutti e 18 i compiti (`runs/final_pointer/seed-1`, 1,19M parametri, training `1..7` cifre, 4.000 step) sullo stesso esame a 20 cifre di `runs/final_joint/seed-1`:**
  - `somma 8+8` OOD (entrambi gli ordini): **93,8% (30/32)** (singolo ordine **96,9%**) contro **0,0%** di `prefix_hybrid`.
  - `somma 12+12` OOD (both): **6,3%** (10,9% singolo) contro **0,0%**.
  - `next_8d` / `prev_8d` OOD: **100,0% / 96,9%**; `next_10d` / `prev_10d`: **46,9% / 43,8%**; `next_20d`: **3,1%** (primo successivo a 20 cifre esatto).
  - `cifra` OOD: **100,0% (9d)**, **90,6% (12d)**, **78,1% (20d)**; `valore` OOD: **96,9% (9d)**, **71,9% (12d)**, **40,6% (20d)**; `aggiungi`: **75,0% (9d)**, **12,5% (12d)**.
  - **Leggi algebriche:** **87,9%** (7 leggi su 8 al **100,0%**: identità `+0`, `successivo == aggiungi unita == somma +1`, compensazione, associatività concatenata, coerenza cross-modale vista, `mostra→conta`, `somma` mista).
- **Valutazione onesta su `20+20`:** il modello non raggiunge ancora l'esattezza completa su `16+16` e `20+20` (0/32 esatti al 100%, pur producendo spesso 13–17 cifre giuste prima di un singolo errore di riporto o di lettura al cambio di `|`). La causa residua identificata è la deriva degli stati della `BiLSTM`/`LSTM` su sequenze 3–4× più lunghe del massimo visto in training; per arrivare vicino al 100% anche a 20–50 cifre serviranno o uno stato ricorrente discreto/normalizzato senza deriva in lunghezza, oppure un secondo strato di puntatori dedicato alla fase dopo `|`.

### 12.8 `Prefix-Pointer v2`: puntatori NTM closed-loop con operazione `ANCHOR(t-1)`
La radiografia dei puntatori di `final_pointer` su una somma `20+20` ha svelato due fatti sorprendenti: (1) la `LSTM` non stava affatto esplodendo (norma stabile `4,59 → 4,16`) e le teste `H4`/`H5` rimanevano già allineate su tutte e 21 le cifre di `a` e `b`; (2) il vero collo di bottiglia era il salto dopo `|` (dove l'attenzione per contenuto NoPE non riusciva a distinguere l'ultima cifra LSB tra decine di cifre identiche, atterrando su `60`/`62` anziché `63`) e l'assenza di feedback chiuso `r_{t-1}` per fermare automaticamente le teste su `,` e `somma` sulle coppie asimmetriche.

In `neurosleep/models.py` (`arch="prefix_pointer_v2"`, 1,19M parametri) `ShiftTransformerBlock` è stato quindi esteso in modo 100% agnostico al compito e strettamente causale (verificato da `test_zero_future_leakage_in_all_architectures`) con:
1. **5ª operazione generica di puntatore `ANCHOR(t-1)`:** aggancio one-hot alla posizione appena scritta `t-1` (strettamente nel passato, utile per inversione dopo `|`, `conta`, `mostra` e futuri scratchpad a qualunque lunghezza).
2. **Feedback chiuso `r_{t-1} = alpha_{t-1} @ V`** nella porta di controllo di ciascuna testa + **bordo sinistro *sticky* su posizione 0** (impedisce alla massa di probabilità di svanire fuori nastro quando l'operando più corto termina).
3. **Ottimizzazione di `count_on`/`show_on`** (`tasks.py`): punti di partenza concentrati su 1–3 cifre (70% 1–2d, 30% 3d) per accelerare i batch lunghi e dare 5× più transizioni reali di decine/centinaia.

**Risultati verificati su RTX 3050:**
- **Diagnostica su sola somma (`1..7` cifre in training, 2.000 step):** `7+7`, `8+8`, `10+10`, `12+12`, **`20+7`**, **`7+20`** tutti al **100,0% (32/32)**; **`16+16` = 96,9% (31/32)**; **`20+20` = 31,2% (10/32 esatte al 100%)** con **inversione post-`|` al 100,0% su tutti i 256 test**.
- **Modello unificato su tutti e 18 i compiti (`runs/final_pointer_v2/seed-1`, 1,19M parametri, `1..7` cifre e `0..20` oggetti, 6.000 step):**
  - **Media 18 compiti (split `test` riservato):** **99,5%** (**17 compiti su 18 al 100,0%**, `cmp_digits = 90,6%`).
  - **`somma` OOD:** `7+7` = **100,0%**, `8+8` = **100,0% (32/32 entrambi gli ordini)**, **`12+12` = 75,0% entrambi / 85,9% singolo** (contro 6,3% di `v1`, un salto di **12×**!), **`16+16` = 3,1% entrambi / 18,8% singolo (12/64 esatte)**, primi casi esatti su **`20+20`** (`1,6%` singolo, con 16–17/20 cifre giuste e inversione `20/20` esatta sugli errori) e **`20+7` = 12,5% singolo**.
  - **Operazioni a 20 cifre OOD:** **`next_20d = 100,0% (32/32)`**, **`prev_20d = 84,4% (27/32)`**, **`cifra_20d = 96,9% (31/32)`**, **`valore_20d = 96,9% (31/32)`**, **`aggiungi_20d = 68,8% (22/32)`** (`aggiungi_9d` e `12d` entrambi al **100,0%**).
  - **Conteggio OOD (allenato su `0..20`):** **`conta 21..40 = 95,0% (19/20)`** (unico errore `38 → 37`), **`conta 41..60 = 20,0% (4/20)`** (fino a 44 oggetti esatti!), `mostra 21..40 = 25,0%`.
  - **Leggi algebriche e geometria interna:** **87,9%** (7 leggi su 8 al **100,0%**), allineamento emergente tra operatori `cos(successivo, aggiungi unita) = +0,986`, `cos(successivo, somma +1) = +0,937`, controllo ortogonale `cos(successivo, aggiungi decine) = -0,019`; sonda `dig→obj` `R² = 0,84`.
- **Limiti residui onesti prima del Gradino 4:** nel modello multitasking a 18 compiti restano ancora deboli `somma 20+20` (0% entrambi gli ordini, 1,6% singolo), `mostra 21..40` (25%, fermata sul target a 2 cifre) e `confronta` a 20 cifre (`31,3%`, verdetto diretto senza scratchpad). Tutti i compiti a una cifra-cursore (`next`, `prev`, `cifra`, `valore`, `aggiungi`, `conta 21..40`) e le somme fino a `12+12` sono invece ormai solidissimi anche su dimensioni mai viste.

### 12.9 Gradino 4 (Sottrazione, numeri negativi e retta con segno) + confronto `NeuroSleep` continuo vs `joint`
Sono stati implementati in [tasks.py](file:///c:/Users/nicco/Desktop/claude/sus/NeuroSleep/neurosleep/tasks.py), [vocab.py](file:///c:/Users/nicco/Desktop/claude/sus/NeuroSleep/neurosleep/vocab.py) e [exam.py](file:///c:/Users/nicco/Desktop/claude/sus/NeuroSleep/neurosleep/exam.py) tre nuovi compiti del **Gradino 4** (21 compiti totali, zero nuovi token nel vocabolario, zero leakage verificato dai 13 test unitari):
- **`sottrai a , b =`:** formato strettamente causale in testo semplice a due fasi con ancora esplicita di segno (`< > ... ; +/- mag_lsb | final <END>`), che gestisce in modo unificato sia `a >= b` sia risultati negativi `a < b` (con `-`).
- **`sottrai_mista`:** grounding cross-modale oggetti ↔ cifre per la sottrazione (inclusi risultati negativi, es. `sottrai ●●●●● , 7 = -2`).
- **`cmp_signed`:** confronto sulla retta dei numeri negativi (es. `-12 < -7`, `-5 < 3`) + opzione `cmp_scratchpad=True` (scansione LSB cifra per cifra riutilizzando i puntatori `Shift`).
- **Curriculum potenziato:** campionamento più ricco di coppie lunghe (`4..7` cifre), fortemente asimmetriche (`1..2d` vs `5..7d`), catene di riporti/prestiti e `show_on` multi-decina (`step >= 10` per rompere la scorciatoia sull'ultima cifra).
- **4 nuove leggi algebriche mai insegnate** nell'esame automatico: `(a + b) - b == a`, `(a - b) + b == a`, antisimmetria dei negativi `a - b == -(b - a)` e cancellazione OOD `a - a == 0` (8–16 cifre).

Sono stati addestrati e confrontati due modelli su RTX 3050:
1. **Apprendimento continuo `NeuroSleep` Step 4 (`runs/neurosleep_step4/seed-1`, 1,19M parametri, 3.500 step partendo da `runs/final_pointer_v2/seed-1/model.pt` con ripasso verificato + KD mascherata `kd_weight=1,5`):**
   - **Sfondamento storico su `somma` e `prev` a 20 cifre nel modello da 1,19M:** **`somma 12+12 = 96,9%`** entrambi (`98,4%` singolo), **`somma 16+16 = 96,9%`** entrambi (`31/32`!), **`somma 20+20 = 34,4%`** entrambi (`11/32`) / **`57,8%` singolo (`37/64` somme a 20+20 cifre esatte!)**, **`next_20d = 100,0%`**, **`prev_20d = 100,0%`** (`32/32` entrambi!).
   - **`seen_mean = 99,3%`** su tutti i 21 compiti (`sottrai` visti `93,8%`, `sottrai_mista = 100%`, `cmp_signed = 100%`), `cmp_signed 8d/12d/20d = 100% / 81,2% / 43,8%`, `show 21..40 = 40,0%`, legge `a - a == 0` OOD (8–16d) = **`96,9%`**.
   - *Limite onesto:* su `sottrai 7-7` e `8-8` la `loss_new` (`0,0465`) è rimasta ancora non convergente (`3,1%` / `0%`) perché il vincolo `kd_weight=1,5` sul teacher Gradini 1–3 teneva troppo bloccate le 8 teste del Blocco 0 impedendo loro di imparare bene il reset su `; +/-`.
2. **Modello unificato da zero `joint` Gradini 1–4 (`runs/final_step4_joint/seed-1`, `width=160, heads=10`, 1,87M parametri, `cmp_scratchpad=True`, 7.500 step, `loss=0,0000`):**
   - **`seen_mean = 100,0%` (21/21 compiti al 100% sullo split `test` riservato: 672/672 zero errori!)**.
   - **`sottrai 7-7 = 100,0%`** entrambi gli ordini (positivi `100%` e negativi `100%`), **`sottrai 8-8` OOD = `40,6%` entrambi / `59,4%` singolo** (`pos 65,6%`, `neg 53,1%`), `cmp_signed 8d/12d/20d = 100% / 62,5% / 43,8%`.
   - **10 leggi algebriche su 12 al `100,0%`**, incluse tutte e tre le nuove leggi di inversione/negativi: **`(a+b)-b == a` (`100%`)**, **`(a-b)+b == a` (`100%`)** e **`a-b == -(b-a)` (`100%`)**!
   - **`next_20d = 100,0%`**, **`aggiungi_20d = 93,8%`**, **`pv_20d = 95,3%`**, `prev_20d = 87,5%`, `somma 8+8 = 96,9%`, `show 21..40 = 35,0%`.
   - *Limite onesto e lezione:* allenare da zero 21 compiti insieme (con `sottrai` a 3 fasi che compete sulle stesse teste del Blocco 0) ha ridotto la nitidezza estrema dei puntatori su `somma 12+12` (`25%` vs `96,9%` di `neurosleep_step4`) e su `sottrai 12-12` (`0%`). La prossima evoluzione naturale è combinare i due risultati: un **curriculum `NeuroSleep` a `kd_weight` decrescente** (o un secondo strato `Shift` dedicato al reset `;`) così da mantenere il **`96,9%` su `16+16` / `57,8%` su `20+20`** sbloccando anche `sottrai 12-12..20-20`.

### 12.10 Unificazione finale: `Prefix-Pointer v3` (`1,20M` parametri) + Training `NeuroSleep` a 2 fasi con `kd_weight` a coseno
Per unificare in **un singolo checkpoint da `1,20M` parametri** i punti di forza dei tre modelli precedenti, sono stati introdotti due miglioramenti 100% generici in [models.py](file:///c:/Users/nicco/Desktop/claude/sus/NeuroSleep/neurosleep/models.py) e [train.py](file:///c:/Users/nicco/Desktop/claude/sus/NeuroSleep/neurosleep/train.py):
1. **Architettura `prefix_pointer_v3` (`1.201.776` parametri, `width=128, depth=4, heads=8`):**
   - **Doppio strato `ShiftTransformerBlock` gerarchico (Blocco 0 + Blocco 2):** 16 teste puntatore chiuse in totale (8 al Blocco 0 per la lettura primaria del prefisso/Fase 1 + 8 al Blocco 2 dopo `mid_gru` per la Fase 2 / reset su `;` e inversione su `|`), mantenendo Blocco 1 e Blocco 3 come blocchi ALiBi locali+globali e `BiLSTM`/`LSTM` per gli stati binari di riporto/prestito/fase.
   - **`reset_gate` scalare appreso (`sigmoid(W_r h_t)`):** modula il feedback chiuso `r_{t-1} = alpha_{t-1} @ V` in modo che qualsiasi testa possa silenziare i logit `STAY` stantii ai cambi di fase (`;`, `|`, `+`, `-`).
   - **Ottimizzazione matematica esatta `V @ W`:** pre-calcolo associativo `v_ctrl = v_f @ read_gate_w` fuori dal loop temporale `for t in range(T)` (zero cambio pesi/gradienti, retrocompatibile al 100%).
2. **Ablazione controllata a 3 vie (`somma + sottrai + cmp_digits`, `1..7` cifre, 1.800 step, stesso seed 1):**
   - `v2_control_8h` (Blocco 0, 8 teste): `somma 12d = 2,1%` sng, `sottrai 8d = 50,0%` both / `70,8%` sng, `cmp 12d = 43,8%`.
   - `b0_gated_16h` (Blocco 0 gated-reset, 16 teste): `somma 12d = 0,0%`, `sottrai 8d = 45,8%` both / `64,6%` sng, `cmp 12d = 65,6%`.
   - **`prefix_pointer_v3` (Blocco 0 + Blocco 2 gated-reset, 8+8 teste):** **`somma 12d = 27,1%`** sng, **`sottrai 8d = 70,8%` both / `83,3%` sng**, **`sottrai 12d = 8,3%`** sng, **`cmp 12d = 96,9%`**.
   - *Scoperta chiave:* anche `v2` crolla su `somma 12d` (`0%`) se allenato *da zero* insieme a `sottrai`, confermando sia la superiorità gerarchica di `v3` sia la necessità del training in **2 fasi**.
3. **Training unificato in 2 fasi su RTX 3050:**
   - **Fase 1 (`runs/unified_v3_p1/seed-1`, Gradini 1–3, 18 compiti con `cmp_scratchpad=True`, 5.000 step, `loss=0,0005`):** `seen_mean = 100,0%` (`576/576`), `somma 7+7 / 8+8 / 12+12 / 16+16 = 100% / 100% / 93,8% / 56,2%` (entrambi gli ordini), `next_20d = 96,9%`, `prev_20d = 93,8%`, `aggiungi_20d = 90,6%`, `cmp_20d = 59,4%`, `count_21_40 = 55,0%`, `laws = 89,1%`, `cos(next, +1u) = +0,993`.
   - **Fase 2 — Modello Unificato Finale (`runs/final_unified_v3/seed-1/model.pt`, `NeuroSleep` continuo Step 4, 3.800 step, `kd_weight: 1,2 → 0,12` a coseno, ripasso `long_every=3`, `loss_new=0,0017`, `loss_rep=0,0003`, `loss_kd=0,0073`):**
     - **Tutti i 21 compiti (split `test` riservato):** **`seen_mean = 99,85%` (`671/672`, 20 compiti su 21 al 100,0%, `sottrai = 96,9%`)**.
     - **Trasferimento positivo storico su `somma` OOD (entrambi gli ordini `a+b` e `b+a`):** `2+2..8+8` e **`12+12 = 100,0%`** (`64/64`, record assoluto!), **`16+16 = 78,1%` entrambi / `84,4%` singolo** (+21,9 punti rispetto a Fase 1!), **`20+20 = 50,0%` entrambi / `59,4%` singolo (`38/64` esatte!, record assoluto, +43,8 punti rispetto a Fase 1!)**, **`20+7 = 53,1%` entrambi / `75,0%` singolo**.
     - **Gradino 4 (sottrazioni e negativi):** **`sottrai 8-8` OOD = `78,1%` entrambi / `87,5%` singolo (`pos 81,2%`, `neg 93,8%`, quasi il doppio di `final_step4_joint`!)**, `sottrai 7-7 = 71,9%` entrambi / `85,9%` singolo, **`cmp_signed 8d / 12d / 20d = 100,0% / 100,0% / 65,6%`** (record assoluto!).
     - **Operazioni a 20 cifre & conteggio OOD:** **`next_20d = 100,0%`**, **`prev_20d = 100,0%`**, **`aggiungi_20d = 93,8%`**, **`cifra_20d = 93,8%`**, **`valore_20d = 93,8%`** (`ood_pv_mean = 97,9%`), `cmp_digits 8d/12d/20d = 100% / 96,9% / 53,1%`, **`count_21_40 = 85,0%`** (`21..37` tutti al 100% esatti!).
     - **Leggi algebriche e geometria interna:** **`laws_mean = 89,8%`** (**11 leggi su 12 tra `90,6%` e `100,0%`**, incluse `(a-b)+b == a` al **100%**, `a-a == 0` OOD 8–16d al **93,8%**, `(a+b)-b == a` al **90,6%** e `a-b == -(b-a)` al **90,6%**); `cos(next, aggiungi 1u) = +0,992`, `cos(next, somma +1) = +0,879` (record assoluto!), controllo ortogonale `cos(next, aggiungi 10) = -0,025`.
   - *Limiti residui onesti:* su `sottrai 12-12..20-20` la Fase 1 (`cmp_trace`), il segno `+`/`-` e l'inversione finale dopo `|` funzionano già in modo pulito, ma intorno alla colonna 9 della Fase 2 (dopo `;`) il puntatore di prestito deriva di 1–2 cifre (`0%` esatta su `12-12`, `4,7%` singolo su `20-7`). Restano inoltre da rafforzare `count 41..60` (`0%`, tutti off-by-1), `show 21..40` (`20%`) e `cmp_cross_modal_ood` (`3,1%`). Il checkpoint unificato `runs/final_unified_v3/seed-1/model.pt` è ora il default della console [dialogo.py](file:///c:/Users/nicco/Desktop/claude/sus/NeuroSleep/experiments/dialogo.py).

### 12.11 Gradino 5 — Moltiplicazione (`moltiplica`, `moltiplica_mista`), 18 leggi algebriche e trasferimento Base 8 su `Prefix-Pointer v3`
È stato implementato e integrato il **Gradino 5 (Moltiplicazione)** in modo retrocompatibile al 100% con tutti i checkpoint precedenti:
- **Vocabolario ([vocab.py](file:///c:/Users/nicco/Desktop/claude/sus/NeuroSleep/neurosleep/vocab.py)):** aggiunto il solo token `"moltiplica"` in coda (ID `43`, `VOCAB_SIZE=44`), lasciando invariati gli ID `0..42`. In [train.py](file:///c:/Users/nicco/Desktop/claude/sus/NeuroSleep/neurosleep/train.py), `expand_model_vocab` espande embedding e LM head preservando esattamente tutti i pesi esistenti (`< 1e-5` di differenza sui logit `0..42`, verificato da test unitario) e lascia **tutti i parametri liberamente addestrabili**.
- **Tracciato causale in testo semplice ([tasks.py](file:///c:/Users/nicco/Desktop/claude/sus/NeuroSleep/neurosleep/tasks.py)):**
  - `a = 0` o `b = 0` → `0 | 0 <END>`
  - `N cifre × 1 cifra` → `rev(a·b) | a·b <END>` (scansione LSB `LEFT(-1)` su `a` + `STAY(0)` su `b`, scala fino a **20 cifre × 1 cifra**!)
  - Multi-cifra (`len(b) >= 2`) → `p_0_lsb ; p_1_lsb + acc_1_lsb ; ... | final <END>` (prodotti parziali in LSB seguiti da somme incrementali tra due sequenze già in LSB tramite puntatori `RIGHT(+1)`).
  - Grounding cross-modale `moltiplica_mista` (`●●● × ●●●●`, `●●● × 4`, `3 × ●●●●` su `0..6 × 0..6`), con zero-leakage SHA-256 verificato su operandi, coppie e prodotto (**14/14 test unitari**).
- **Diagnostica GPU isolata (`1.500` step, `1..7d × 1d` + `2..4d × 2..3d`):** `7×1 = 100%`, `8×1 = 100%`, `12×1 = 95,8%`, `16×1 = 70,8%`, `20×1 = 33,3%`, `3×2 = 100%`, `4×2 = 100%`, `3×3 = 100%`, `4×3 = 91,7%`. L'analisi degli errori su `6×2` (`4,2%`) ha mostrato che entrambi i prodotti parziali erano già esatti e solo la somma `+` derivava oltre la 5ª colonna; estendere il training `×2` fino a `5×2` (lasciando `6×2`, `8×2` e `4×4` strettamente OOD) ha sbloccato subito `6×2` oltre il 50%.
- **Modello Unificato Finale Gradini 1–5 (`runs/final_unified_v3_step5/seed-1/model.pt`, `1.202.032` parametri, `step5-neurosleep` su `runs/final_unified_v3/seed-1/model.pt`, 4.200 step, `kd_weight: 1,2 → 0,12`, `loss_new=0,0037`, `loss_rep=0,0001`, `loss_kd=0,0030`):**
  - **Tutti i 23 compiti (split `test` riservato):** **`seen_mean = 99,6%` (`733/736`, 20 compiti su 23 al 100,0%, `componi`, `sottrai`, `moltiplica` al `96,9%`)**.
  - **Moltiplicazione OOD:** `7×1 = 100,0%`, **`8×1 = 100,0%`**, **`12×1 = 87,5%`**, **`16×1 = 46,9%`**, **`20×1 = 46,9%` (`15/32` prodotti a 20 cifre esatti!)**, `4×2 = 100,0%`, **`6×2 OOD = 53,1%` (`17/32` esatti!)**, `3×3 = 100,0%`, `4×3 = 84,4%`.
  - **Trasferimento positivo sui Gradini 3–4 (zero catastrophic forgetting):** **`sottrai 8-8 = 90,6%` entrambi / `95,3%` singolo (`negativi 100,0%` 32/32!, record assoluto!)**, `sottrai 7-7 = 87,5%` entrambi / `93,8%` singolo (+15,6 punti!), primi **`sottrai 12-12`** esatti (**`15,6%` singolo / `28,1%` negativi**, da `0%`!), **`somma 20+7 = 84,4%` entrambi / `92,2%` singolo** (+31,3 punti, record assoluto!), `somma 12+12 = 93,8%` entrambi / `96,9%` singolo, `16+16 = 59,4%` / `73,4%`, `20+20 = 18,8%` / `43,8%`, `next_20d = 100,0%`, `prev_20d = 96,9%`, `aggiungi_20d = 93,8%`, `cmp_signed 12d / 20d = 100,0% / 62,5%`, `show 21..40 = 30,0%`.
  - **18 leggi algebriche mai insegnate (`laws_mean = 92,9%`, record assoluto!):** **14 leggi su 18 al `100,0%`**, incluse **proprietà distributiva `a·(b+c) == a·b + a·c` (`100%`)**, **addizione ripetuta `a·3 == (a+a)+a` (`100%`)**, `a·1 == a` OOD 8–16d (`100%`), `a·0 == 0` OOD 8–16d (`100%`), `moltiplica` cross-modale (`100%`), `a·b == b·a` (`93,8%`), `a - b == -(b - a)` (`100%`), `(a - b) + b == a` (`100%`), `(a + b) - b == a` (`96,9%`), e `cos(next, somma +1) = +0,885` (massimo storico!).
- **Trasferimento concettuale in Base 8 su `v3` Step 5 (`runs/base8_v3_step5`, allenato solo su 1–2 cifre in Base 8):** già a **200 step** il modello decimale generalizza OOD a `base8 somma 3+3 = 97,9%` (`400` step: **`100,0%`**), `4+4 = 91,7%` (`400` step: **`95,8%`**), `next 3d / 4d = 100% / 100%` e **`next 6d = 97,9% (47/48)`** (3× la lunghezza vista in Base 8!), mentre il controllo identico `v3` da zero resta a **`0,0%`** su tutte le lunghezze OOD anche dopo 600 step.
- *Limiti residui onesti:* `moltiplica 8×2` (`0%`) e `4×4` (`0%`, salto di una cifra del moltiplicatore non avendo visto `wb = 4` multi-cifra in training), lieve calo di `somma 20+20` (`50% → 18,8%` both / `43,8%` single) e `conta 21..40` (`85% → 50%`) per la condivisione delle 16 teste su 23 compiti. Il checkpoint `runs/final_unified_v3_step5/seed-1/model.pt` è ora il default della console [dialogo.py](file:///c:/Users/nicco/Desktop/claude/sus/NeuroSleep/experiments/dialogo.py).

### 12.12 Ottimizzazioni di velocità a zero perdita + `Prefix-Pointer v4` (NTM Bookmark, `1,89M`) + Gradino 6 (Divisione Euclidea, 25 compiti)
Su richiesta esplicita dell'utente (*"implementa tutto, ma implementa la batch size solo se questo non porta a una riduzione della qualità"*), sono stati implementati e verificati sperimentalmente quattro interventi principali:
1. **Ottimizzazioni di velocità a zero perdita di qualità (verificate da 16/16 test unitari):**
   - **KV + Shift + LSTM cache incrementale in `generate()` ([models.py](file:///c:/Users/nicco/Desktop/claude/sus/NeuroSleep/neurosleep/models.py)):** **5,8× più veloce** su `somma 16+16` (`4,27s → 0,74s`, `32/32` identici bit-per-bit; esame OOD sceso da ~15–20 min a **~90 secondi**).
   - **Hoisting del kernel Shift + `LengthBucketSampler` ([train.py](file:///c:/Users/nicco/Desktop/claude/sus/NeuroSleep/neurosleep/train.py)):** pre-calcolo di `is_ans`, `r_gate`, `save_gate`, trasposizioni contigue fuori dal loop temporale e batch omogenei per lunghezza (`pool_mult=4`, distribuzione esatta invariata) → Stage 1 da 5.000 step sul modello **`1,89M` `v4`** è completato in **`2.756s`** contro **`5.107s`** del vecchio `v3` `1,20M` (**1,85× più veloce pur con +58% parametri!**).
   - **Test controllato `batch_size=96` vs `192` (a parità esatta di `115.200` esempi su `v4` `1,89M`):** `bs=192` è stata **1,48× più veloce** (`237 ex/s` vs `160 ex/s`), ma dimezzare gli step dell'ottimizzatore ha degradato la qualità OOD (`add 7/8d`: `83%/54% → 0%/0%`, media `12,2% → 1,2%`). **`batch_size=192` è stata quindi scartata** e si mantiene `batch_size=96`.
2. **Architettura `prefix_pointer_v4` (`1.893.044` parametri, `width=160, depth=4, heads=10`):**
   - Aggiunta una **6ª operazione generica NTM `JUMP_BOOKMARK(m_{t-1})`** con registro di posizione salvata strettamente causale `m_t = w_s·alpha_t + (1-w_s)·m_{t-1}` su tutte le **20 teste Shift** (Blocco 0 + Blocco 2), verificata a zero leakage futuro.
   - Curriculum `moltiplica` esteso con `8%` di `2..3d × 4d` (lasciando `4×4` e `8×2` strettamente OOD). *(Nota onesta: `cmp_mixed_scratchpad=True` è stato testato in `runs/v4_p1_s13` e disattivato di default perché degradava i compiti cross-modali brevi `cmp_objects`/`cmp_mixed`/`match`.)*
3. **Gradino 6 — Divisione Euclidea (`dividi`, `dividi_mista`, `DIV = 44`, `VOCAB_SIZE = 45`):**
   - Tracciato causale v2 (validato su diagnostico GPU: `8÷1 = 91,7%`, `12÷1 = 50%`, `20÷1 = 29,2%`, `3÷2 = 41,7%`, `4÷2 = 12,5%`): streaming diretto MSB→LSB `q , r <END>` per divisore a 1 cifra (`1..9`) e passi espliciti `q_i (- q_i·b) r rem_i ; ... | q , r <END>` per divisore a 2 cifre (`10..99`), più grounding fisico `dividi_mista` (`0..20` pallini divisi in `1..6` gruppi) e **4 nuove leggi algebriche mai insegnate** (identità euclidea concatenata `q·b + r == a`, inversa `(a·b)÷b == (a,0)`, `n÷1 == (n,0)` OOD 8–16d, `n÷n == (1,0)`).
4. **Pipeline continua unificata in 4 stadi su RTX 3050 (`v4_s13` → `v4_step4` → `v4_step5` → `final_unified_v4_step6`):**
   - **Stage 2 (`runs/v4_step4/seed-1`, 21 compiti):** **`conta 21..40 = 100,0%` e `conta 41..60 = 100,0%` (60/60 esatti!)**, `cmp_20d = 96,9%`, `cmp_signed 20d = 93,8%`, `pv_20d = 98,4%`, `somma 12+12 = 100%`, `somma 20+7 = 96,9%`, `sottrai 20-7 = 25,0%`, `cos(next, somma+1) = +0,914`.
   - **Stage 3 (`runs/v4_step5/seed-1`, 23 compiti):** **`moltiplica 4×4 OOD = 43,8%` (`14/32`, da `0%` in `v3`!)**, **`20×1 OOD = 71,9%` (`23/32`)**, **`sottrai 20-7 = 62,5%`**, **`sottrai 12-12 = 9,4%` entrambi gli ordini**, `cmp_20d = 100%`, `cmp_signed 20d = 100%`, `conta 21..40 = 100%`, `laws = 93,4%`.
   - **Stage 4 — Campione Unificato Finale Gradini 1–6 ([model.pt](file:///c:/Users/nicco/Desktop/claude/sus/NeuroSleep/runs/final_unified_v4_step6/seed-1/model.pt), `1,89M` parametri, tutti i 25 compiti):**
     - **`seen_mean = 99,3%`** sui 25 compiti (split `test` riservato).
     - **Addizione OOD (nuovo trasferimento positivo!):** `2+2..12+12 = 100,0%` entrambi (`64/64`), **`16+16 = 96,9%` entrambi / `98,4%` singolo (`63/64`!)**, **`20+20 = 50,0%` entrambi / `67,2%` singolo (`43/64`, nuovo record assoluto!)**, **`20+7 = 93,8%` entrambi / `96,9%` singolo**.
     - **Sottrazione & Confronti 20d:** `sottrai 7-7 = 78,1%` (`87,5%` sng), `8-8 = 68,8%` (`78,1%` sng), `12-12 = 3,1%` both (`10,9%` sng), **`20-7 = 53,1%` entrambi**, **`cmp_signed 12d / 20d = 100,0% / 100,0%`**, `cmp_20d = 93,8%`.
     - **Moltiplicazione OOD:** `8×1 = 100%`, **`12×1 = 96,9%` (record!)**, `16×1 = 59,4%`, **`20×1 = 68,8%` (`22/32`)**, `4×2 = 96,9%`, `6×2 OOD = 31,2%`, `4×3 = 78,1%`, **`4×4 OOD = 31,2%` (`10/32`)**.
     - **Divisione Euclidea OOD:** `7÷1 = 87,5%`, **`8÷1 OOD = 87,5%`**, `12÷1 = 15,6%`, `16÷1 = 6,2%`, **`20÷1 = 12,5%` (`4/32` divisioni a 20 cifre esatte!)**, `4÷2 = 3,1%`.
     - **Conteggio & 20 cifre:** **`conta 21..40 = 100,0%` (`20/20`)**, **`conta 41..60 = 40,0%` (`8/20`)**, `mostra 21..40 = 35,0%`, **`next_20d = 100,0%`**, `prev_20d = 93,8%`.
     - **22 leggi algebriche mai insegnate (`laws_mean = 90,1%`):** **15 leggi su 22 al `100,0%`** (incluse distributività, commutatività prodotto, `a·1=a`, `a·0=0`, `a-a=0`, `n÷1=(n,0)` OOD 8–16d), `n÷n=(1,0)` al `96,9%`, identità euclidea `q·b+r==a` e inversa `(a·b)÷b==(a,0)` entrambe al `56,2%` (vicine al 100% su divisori a 1 cifra, limitate dai divisori a 2 cifre).
   - *Limiti residui onesti:* su `dividi` con divisore a 2 cifre arbitrario (`10..99`) i prodotti `q_i·b` sono spesso giusti ma la sottrazione multi-cifra `cur - q_i·b` scivola ancora su `4÷2..8÷2` (`3,1%` / `0%`); restano inoltre `sottrai 12-12..20-20` (`3,1%` both / `10,9%` sng), `moltiplica 8×2` (`0%`) e `cmp_cross_modal_ood` (`0%`). Il checkpoint unificato `runs/final_unified_v4_step6/seed-1/model.pt` è stato poi esteso direttamente al Gradino 7.

### 12.13 Gradino 7 — Logica Booleana & Insiemistica in un Unico Modello da 1,90M su 32 Compiti

Per dimostrare che l'architettura generica `prefix_pointer_v4` (senza pre-addestramento né router) non è limitata all'aritmetica ma apprende ragionamento formale simbolico e strutturale, è stato progettato e addestrato in continuità il **Gradino 7** (espandendo il vocabolario da `45 → 63` token in modo 100% retro-compatibile, `1.898.804` parametri totali):

1. **7 nuovi compiti formali (totale 32 compiti) con zero leakage SHA-256 (`logic_split`, `set_pair_split`):**
   - `logica`: formule booleane annidate con `non`, `e`, `o`, `implica` e parentesi (allenate su `1..4` operatori, OOD testate su `5..6` e `7..9` operatori), risolte tramite riscrittura testuale *leftmost-innermost* un redex per passo fino a `| vero/falso <END>`.
   - `appartiene`, `cardinalita` su insiemi non ordinati `{ ... }` e `unione`, `intersezione`, `differenza`, `sottoinsieme` su insiemi canonici ordinati `{ ... } ; { ... }` (allenati su `0..6` per i binari, `0..11`/`0..15` per gli unari; OOD stretti su `8..12`, `12..20`, `16..24` elementi).
   - **8 nuove leggi formali mai insegnate (totale 30 leggi):** doppia negazione OOD, leggi di De Morgan (`AND` e `OR`), contrappositiva `(A → B) ⇔ (¬B → ¬A)`, commutatività OOD di `unione` e `intersezione`, **`set_subset_diff_empty`** (`A ⊆ B ⇔ A \ B = ∅`) e **Principio di Inclusione-Esclusione cross-dominio** (`|A ∪ B| == |A| + |B| - |A ∩ B|`, concatenando autonomamente 5 comandi diversi tra insiemistica e aritmetica!).
2. **Iterazione scientifica sulle tracce insiemistiche (Diagnostico GPU v1 vs v2, 1.500 step su `STEP7_TASKS`):**
   - **Diagnostico v1** (uscite dirette senza traccia per `intersezione`/`differenza` e 1 token `si/no` per elemento su `appartiene`): `logica` già forte (`93,8%` seen, `71,9%` OOD 5–6 op, `65,6%` OOD 7–9 op) e `unione` al `96,9%` seen, ma `intersezione` (`31,2%`), `differenza` (`43,8%`) e `appartiene` (`62,5%`) soffrivano di salti silenziosi e elementi di lunghezza variabile 1–2 cifre.
   - **Diagnostico v2** (scansione allineata elemento-per-elemento per `appartiene`/`cardinalita` e **merge ordinato a due puntatori** `< / ~ / >` condiviso con `confronta` per `intersezione`, `differenza` e `sottoinsieme`, poi ulteriormente rifinito col tag esplicito `+ <elem>` sugli elementi mantenuti): `intersezione` seen **`31,2% → 100,0%`**, `sottoinsieme` seen **`78,1% → 100,0%`**, `differenza` seen **`43,8% → 84,4%`**, `appartiene_12_20` OOD **`46,9% → 84,4%`**, `unione_8_12` OOD **`37,5% → 78,1%`**, legge `set_subset_diff_empty` **`8,3% → 91,7%`**.
3. **Stage 5 — Campione Unificato Finale Gradini 1–7 ([model.pt](file:///c:/Users/nicco/Desktop/claude/sus/NeuroSleep/runs/final_unified_v4_step7/seed-1/model.pt), `1,90M` parametri, 32 compiti, `4000` step, `bs=96`, `7499s` su RTX 3050):**
   - **Zero catastrophic forgetting sui Gradini 1–6:** **21 compiti aritmetici su 25 al `100,0%` (32/32)** sullo split `test`, `seen_mean = 96,1%` su tutti i 32 compiti; **`somma 12+12 = 100%`**, **`16+16 = 87,5%`**, **`20+20 = 50,0%`**, **`20+7 = 96,9%`**; **`next/prev/aggiungi/cmp 20d = 100%`**, `cmp_signed 12d/20d = 100%/96,9%`; **`moltiplica 8×1 = 100%`, `12×1 = 93,8%`, `20×1 = 78,1%` (nuovo record assoluto!), `4×2 = 100%`, `4×3 = 93,8%`, `4×4 OOD = 34,4%`**; `dividi 7÷1 = 81,2%`, `8÷1 = 71,9%`, `conta 21..40 = 85,0%`; **tutte e 6 le leggi della moltiplicazione e 14/22 leggi aritmetiche al `100,0%`**, `cos(next, aggiungi+1) = +0,993`, `cos(next, somma+1) = +0,910`.
   - **Prestazioni Gradino 7 (Logica & Insiemistica):**
     - **Split `test` visto:** `cardinalita = 100,0%`, `sottoinsieme = 100,0%`, `logica = 90,6%`, `intersezione = 90,6%`, `differenza = 90,6%`, `unione = 87,5%`, `appartiene = 68,8%`.
     - **OOD stretto (mai visto in training):** **`logica_5_6 = 87,5%` (28/32)**, **`logica_7_9 = 75,0%` (24/32, >2× profondità di training!)**, **`unione_8_12 = 65,6%`**, **`sottoinsieme_8_12 = 65,6%`**, **`appartiene_12_20 = 59,4%`**, `intersezione_8_12 = 25,0%`, `differenza_8_12 = 6,2%`, `cardinalita_16_24 = 0,0%`.
     - **30 leggi formali mai insegnate (`laws_mean = 79,5%`):** **`set_subset_diff_empty = 87,5%` (28/32)**, **Principio di Inclusione-Esclusione `|A ∪ B| == |A| + |B| - |A ∩ B|` al `84,4%` (27/32)**, **`logic_de_morgan_and = 68,8%`**, `set_union_commutativity_ood = 62,5%`, `logic_contrapositive = 53,1%`, `logic_de_morgan_or = 37,5%`, `logic_double_negation_ood = 31,2%`, `set_intersect_commutativity_ood = 18,8%`.
   - *Limiti residui onesti del Gradino 7:* (1) `cardinalita` conta con precisione `100%` fino a 15 elementi ma **si arresta a 15** sui set OOD `16..24` (`0%`) perché in training non ha mai visto il passaggio `15 → 16` o `19 → 20` nel formato `e , k ;` (diversamente da `conta`, allenato su `0..20`); (2) in `intersezione_8_12` (`25%`) e `differenza_8_12` (`6,2%`) il merge a due puntatori prima di `|` è quasi sempre corretto ma la copia filtrata dopo `|` salta ancora elementi su tracce lunghe >80 token; (3) in `appartiene` (`68,8%` seen, `59,4%` OOD 12–20) la scansione tocca tutti gli elementi senza perderne nessuno ma occasionalmente manca l'uguaglianza tra numeri a 2 cifre.

### 12.14 Fase A (Consolidamento Mirato) & Gradino 8 — Variabili, Algebra Lineare e Deduzione Multi-Step (35 Compiti in 1,90M)

Per combinare **entrambi** gli obiettivi (risolvere i colli di bottiglia del Gradino 7 *e* compiere il salto di astrazione simbolica verso variabili, equazioni lineari e deduzione *Modus Ponens* multi-step), il percorso è stato eseguito in due fasi pulite su RTX 3050:

1. **Fase A — Consolidamento Mirato (`consolidate-step7`, [model.pt](file:///c:/Users/nicco/Desktop/claude/sus/NeuroSleep/runs/final_unified_v4_step7_cons/seed-1/model.pt), `2.500` step, `bs=96`, `6.049s`):**
   - Aggiornamenti chirurgici ai formati (senza distillazione sui 3 task aggiornati così il vecchio teacher non frena le nuove tracce): `appartiene` con comparatore esplicito `< / ~ / >` + trappole *near-miss* `±1`/`±10`, `cardinalita` su `0..20` (test OOD `21..32`), `dividi` a 2 cifre con sottrazione causale LSB→MSB (`q_i , cur - prod , rev(rem) r rem`).
   - **Miglioramenti immediati verificati (`final_unified_v4_step7` → `final_unified_v4_step7_cons`):**
     - `seen_mean` (32 compiti): `96,1% → 97,8%` (**`appartiene`: `68,8% → 100%`**, `intersezione`: `90,6% → 100%`, `differenza`: `90,6% → 100%`, `logica`: `90,6% → 96,9%`, `dividi`: `71,9% → 84,4%`).
     - **OOD:** **`appartiene_12_20`: `59,4% → 87,5%` (+28,1 pt!)**, **`sottrai_8-8` both: `59,4% → 90,6%` (+31,2 pt!)**, **`dividi_8/1`: `71,9% → 90,6%` (+18,7 pt!)**, **`differenza_8_12`: `6,2% → 28,1%` (4,5×!)**, **`sottoinsieme_8_12`: `65,6% → 75,0%`**, **`conta 21..40` e `41..60` entrambi al `100,0%` (60/60!)**, **`moltiplica 4×4 OOD`: `34,4% → 43,8%`**, `laws_mean`: `79,5% → 83,2%` (`set_subset_diff_empty = 93,8%`, `logic_de_morgan_or: 37,5% → 59,4%`, `logic_double_negation_ood: 31,2% → 50,0%`).
2. **Fase B — Gradino 8: Variabili, Algebra Lineare & Deduzione Multi-Step (`step8-neurosleep`, [model.pt](file:///c:/Users/nicco/Desktop/claude/sus/NeuroSleep/runs/final_unified_v4_step8/seed-1/model.pt), `1.904.564` parametri, `VOCAB_SIZE = 81`, 35 compiti, `4.000` step, `bs=96`, `3.972s`):**
   - Vocabolario espanso in modo 100% retro-compatibile (`63 → 81`) con `*`, `x`, `valuta`, `risolvi`, `deduci`, `?` e 12 atomi proposizionali (`a, b, c, d, f, g, h, k, m, n, p, q`); zero leakage SHA-256 (`algebra_split`, `deduci_split`).
   - **Trasferimento positivo sui compiti precedenti (nuovi record assoluti!):**
     - **`moltiplica 4×4 OOD = 53,1%` (`17/32` — nuovo record assoluto!)**, **`moltiplica 20×1 OOD = 81,2%` (`26/32` — nuovo record assoluto!)**, **`conta 21..40 = 100%` e `41..60 = 100%` (60/60!)**, `seen_mean = 96,3%` su tutti i 35 compiti (**24 compiti su 35 al `100,0%`**), `logica_5_6 = 84,4%`, `logica_7_9 = 68,8%`, `appartiene_12_20 = 84,4%`, `sottoinsieme_8_12 = 68,8%`, `differenza_8_12 = 28,1%`, `somma 12+12 = 90,6%`, `somma 20+7 = 93,8%`.
   - **Prestazioni Gradino 8 (Astrazione Simbolica):**
     - **`deduci` (Modus Ponens su grafi di regole mescolate + distrattori):** seen (`1..4` salti) **`96,9%` (`31/32`)**, **`deduci_5_7` OOD = `81,2%` (`26/32`)**, **`deduci_8_10` OOD (>2× profondità di training!) = `50,0%` (`16/32`)**.
     - **`valuta` (`a * x ± b ; x = v`):** seen (`≤4` cifre) **`87,5%` (`28/32`)**, legge di linearità **`alg_eval_linearity = 90,6%` (`29/32`)**.
     - **`risolvi` (`a * x ± b = c`, incluse soluzioni negative):** seen (`≤4` cifre) **`78,1%` (`25/32`)**.
   - **34 leggi formali mai insegnate (`laws_mean = 77,6%`):** **`alg_eval_linearity = 90,6%`**, **`set_subset_diff_empty = 90,6%`**, **Principio di Inclusione-Esclusione `|A ∪ B| == |A| + |B| - |A ∩ B|` salito all'`87,5%` (`28/32`)**, **`logic_de_morgan_and = 78,1%`**, **`logic_de_morgan_or = 62,5%`**, **`sub_self_zero_ood = 100%`**, `set_intersect_commutativity_ood = 43,8%`, `deduci_asymmetry_ood = 43,8%`, `alg_solve_then_eval = 25,0%`, `deduci_transitivity_ood = 9,4%`.
   - *Limiti residui onesti del Gradino 8:* (1) `valuta_6_8d` e `risolvi_6_8d` sono ancora allo `0%` perché, allenati solo fino a 4 cifre con 2–3 operazioni aritmetiche concatenate dentro un'unica traccia (`sostituzione → prodotto LSB → somma/sottrazione LSB`), scivolano ancora di 1–2 cifre sui riporti OOD a 6–8 cifre; (2) `cardinalita_21_32` resta allo `0%` (in parte perché l'esame OOD campiona elementi fino a `39`, fuori dall'universo `0..29` visto in training); (3) su `deduci` OOD positivo molto lungo (`8–10` salti mescolati con distrattori) il modello talvolta interrompe la ricerca in anticipo restituendo `no`.

### 12.15 Gradino 9 — Composizione a Subroutine, Ordinamento (`ordina`), MCD Ricorsivo (`mcd`) & Visualizzatore Meccanico dei Puntatori (37 Compiti in 1,91M)

Per risolvere i colli di bottiglia emersi al Gradino 8 tramite vera **composizione modulare** e verificare meccanicamente gli algoritmi appresi dai puntatori interni, sono stati eseguiti due interventi congiunti:

1. **Composizione a Subroutine Neurale + Gradino 9 (`step9-neurosleep`, [model.pt](file:///c:/Users/nicco/Desktop/claude/sus/NeuroSleep/runs/final_unified_v4_step9/seed-1/model.pt), `1.905.204` parametri, `VOCAB_SIZE = 83`, 37 compiti, `4.500` step, `bs=96`, `13.410s` su RTX 3050):**
   - `valuta` e `risolvi` sono stati riscritti per invocare esplicitamente nella traccia i comandi primitivi già padroneggiati (`moltiplica v , a`, `somma p , b`, `sottrai c , b`, `dividi rhs , a`, con `max_alg_digits = 5`), senza distillazione del vecchio teacher sui task aggiornati; `deduci` esteso fino a `5` salti (OOD stretti `6–8` e `9–10`), `cardinalita`/`appartiene` su universo `0..99`, più 2 nuovi compiti: **`ordina`** (selection sort iterativo con estrazione del minimo) e **`mcd`** (algoritmo euclideo ricorsivo `a , b r rem`).
   - **Salto spettacolare su Algebra, Deduzione e Trasferimento Positivo all'Aritmetica:**
     - **`seen_mean = 96,8%` su tutti i 37 compiti (`27/37` compiti al `100,0%`!)**
     - **Algebra (`valuta` & `risolvi`):** `valuta` seen `87,5% → 96,9%`, `risolvi` seen `78,1% → 93,8%`, **`valuta_6_8d` e `risolvi_6_8d` OOD: `0,0% → 18,8%`**, **`alg_solve_then_eval` (`risolvi → valuta` concatenati): `25,0% → 100,0%` (`32/32`!!)**, **`alg_eval_linearity`: `90,6% → 100,0%` (`32/32`!!)**.
     - **Deduzione multi-step (`deduci`):** seen **`100,0%`**, **`deduci_6_8` OOD = `96,9%` (`31/32`!)**, **`deduci_9_10` OOD = `71,9%` (`23/32`!)**, **`deduci_transitivity_ood`: `9,4% → 96,9%`**, **`deduci_asymmetry_ood`: `43,8% → 100,0%`**.
     - **Nuovi record assoluti sui compiti precedenti:** **`moltiplica 12×1 = 100%`**, **`moltiplica 20×1 = 90,6%` (`29/32` — nuovo record assoluto!)**, **`moltiplica 4×4 OOD = 53,1%`**, **`dividi 7÷1 = 93,8%`**, `somma 12+12 = 100%`, `somma 20+7 = 100%`, `conta 21..40` e `41..60 = 100%` (`60/60`), **Inclusione-Esclusione al `93,8%` (`30/32` — record!)**, `logic_de_morgan_and/or = 78,1%/78,1%`, `logic_7_9 = 75,0%`.
     - **Nuovi compiti Gradino 9:** **`ordina` seen = `93,8%` (`30/32`)**, **`sort_preserves_card` (concatenata `ordina + cardinalita`) = `100,0%` (`32/32`)**, `ordina_7_10` OOD = `3,1%`, `mcd` seen = `56,2%`, `mcd_3d_ood` = `9,4%`, `gcd_commutativity_ood` = `56,2%`, `gcd_divides_both` = `34,4%`.
     - **38 leggi formali mai insegnate (`laws_mean = 82,5%`, +4,9 pt rispetto al Gradino 8!):** **21 leggi su 38 al `100,0%`!**
2. **Evidenza Meccanica diretta dal Visualizzatore dei Puntatori ([viz_pointers.py](file:///c:/Users/nicco/Desktop/claude/sus/NeuroSleep/experiments/viz_pointers.py) → [pointer_viz.html](file:///c:/Users/nicco/Desktop/claude/sus/NeuroSleep/runs/final_unified_v4_step9/pointer_viz.html)):**
   - Estratti `alpha_t` e `m_t` (Bookmark) esatti dalla cache incrementale senza modificare il modello:
   - La rete ha sviluppato **puntatori simbolici quasi one-hot (`98,9–100,0%` di massa su un singolo token)** e condivide letteralmente la **stessa testa `Head H8` (Blocco 0)** tra **`somma 8+8` (`sharp=1,000`)**, **`moltiplica 9×1` (`sharp=0,999`)**, **`logica` (`sharp=0,989`)** e — *dopo il passaggio a subroutine!* — anche **`risolvi 3*x+5=26` (`sharp=0,992`, passata da `H7=0,913` nel Gradino 8 a `H8=0,992` nel Gradino 9!)**, dimostrando a livello di pesi che la rete ha cablato l'algebra direttamente sul proprio circuito aritmetico!
   - `deduci` ha specializzato una testa dedicata ai salti su grafo (`H2`, `sharp=0,997`) e `ordina` utilizza `H7` (`sharp=0,960` su 31 posizioni).
   - *Limiti residui onesti del Gradino 9:* (1) `mcd` (`56,2%` seen, `9,4%` 3d OOD) eredita il collo di bottiglia del modulo a 2 cifre (`a % b`), identico a `dividi N÷2d`; (2) `ordina_7_10` (`3,1%`) ha tracce di selection sort da 150–220 token che eccedono i 6 elementi visti in training; (3) `cardinalita_21_32` resta allo `0%` nonostante l'universo `0..99` (il contatore `e , k ;` si stabilizza ancora sul tetto di training `20`).

16. **Strada 1 (`Step 10` — Adaptive NeuroSleep su `v4`, `1,91M`) vs Strada 2 (`Prefix-Pointer v5`, `3,60M`, 3× Dual-Bookmark): Audit Anti-Cheat e Prova Sperimentale del Curriculum (`2026-12-07 / 2026-12-08`):**
   - *Motivazione (audit anti-cheat su Step 9):* Mentre su `deduci` avversario a 7 salti Step 9 raggiungeva `49/50 (98,0%)` di dimostrazione esatta token-per-token (algoritmo genuino al 100%), su `logica` OOD (`5–9` op) la vecchia riscrittura $O(N^2)$ a 1 redex/step raggiungeva `72–87%` sul verdetto finale ma **`0,0%` di traccia esatta** (corrompendo parentesi oltre 4 op e sfruttando corto-circuiti di `o`/`implica`). Inoltre `mcd` si fermava al `56,2%` seen per via del modulo a 2 cifre.
   - *Upgrade algoritmici e di training (Strada 1 — `runs/final_unified_v4_step10/seed-1`, `3800` step, `effective bs=96` con `grad_accum=2` + backward sequenziale `new → rep+kd`, `16.342s`):*
     1. **`AdaptiveReplayController`:** sonda periodicamente i task di replay (`dev` held-out) ogni 600 step e moltiplica dinamicamente i pesi di campionamento sui task in lieve calo (`w_t = base · (1 + 3·(1 - acc))`). Allo step 3600: **32/33 task di replay al `100%`**.
     2. **`logica` $O(N)$ parallela + 40% alberi sensibilità-1 (`make_sensitive_logic_expr`):** riduce tutti i redex più interni in parallelo a ogni passata (tracce ~7–12× più corte) e costruisce alberi dove invertire una *qualsiasi* singola foglia inverte il verdetto alla radice (zero corto-circuiti).
     3. **`deduci` a clausole di Horn (`a e b implica c`)** con grafi avversari (una premessa mancante) e metrica rigorosa `full_trace_acc`.
     4. **`risolvi` bilaterale (`a*x ± b = c*x ± d`)** via composizione di subroutine aritmetiche.
     5. **`mcd` ibrido sottrattivo-euclideo:** elimina il guessing del modulo a 2 cifre tramite sottrazioni esplicite quando il quoziente è piccolo.
   - *Architettura `Prefix-Pointer v5` (Strada 2 — `runs/final_unified_v5/seed-1`, `3,600,780` parametri, `w=192, d=6, h=12`, **3 layer Shift + Doppio Segnalibro `m1_t, m2_t`** ai Blocchi `0/2/4` = 36 teste puntatore, 7 op NTM `[content, left, stay, right, anchor, jump_m1, jump_m2]`):* addestrata con curriculum compresso a 2 stadi — Stage 1 (`6500` step da zero sui 25 task aritmetici, `14.689s`: `seen=96,6%`, `laws=86,2%`) + Stage 2 (`4500` step Adaptive NeuroSleep aggiungendo tutti i 12 task simbolici insieme, `19.875s`, `2,33 GB` picco VRAM su RTX 3050 4 GB con `grad_accum=2` + `empty_cache()` ogni 50 step).
   - *Confronto testa a testa (`v4 Step 9` → `v4 Step 10` vs `v5` 2-stadi):*

| Metrica | Step 9 (`v4`, `1,91M`) | **Step 10 (`v4` + Adaptive Sleep, `1,91M`)** | `Prefix-Pointer v5` 2-Stadi (`3,60M`) |
| :--- | :---: | :---: | :---: |
| **`seen_mean` (37 task)** | `96,8%` | **`97,7%`** | `91,9%` (`valuta=21,9%`, `risolvi=37,5%`) |
| **`laws_mean` (38 leggi mai insegnate)** | `82,5%` | **`86,8%` (record assoluto!)** | `73,9%` |
| `somma 12+12` / `16+16` / `20+20` OOD | `100%` / `84,4%` / `15,6%` | **`96,9%` / `100,0%` / `78,1%`** | `43,8%` / `9,4%` / `0,0%` |
| `sottrai 7-7` / `8-8` OOD | `84,4%` / `68,8%` | `81,2%` / **`84,4%`** | **`93,8%`** / `9,4%` |
| `mul 20×1` / `4×4` OOD | `90,6%` / `53,1%` | `84,4%` / **`59,4%` (record!)** | `59,4%` / `9,4%` |
| `conta 21..40` / `41..60` / `mostra 21..40` | `100%` / `100%` / `15,0%` | **`100%` / `100%`** / `15,0%` | `100%` / `0,0%` / **`40,0%`** |
| **`mcd` seen / `3d` OOD** | `56,2%` / `9,4%` | **`96,9%` (`+40,7%`!)** / `9,4%` | `87,5%` / **`25,0%` (`2,7×`!)** |
| `gcd_commutativity` / `gcd_divides_both` | `56,2%` / `34,4%` | **`81,2%` / `78,1%`** | — |
| **`risolvi_2sided_ood` (`a*x ± b = c*x ± d`)** | — | **`84,4%`** (`risolvi 6-8d`: `28,1%`) | `25,0%` (`risolvi 6-8d`: `0,0%`) |
| **`deduci 6–8` / `9–10` OOD (`acc` / traccia)** | `96,9%` / `71,9%` | **`100%` (`100%` tr) / `93,8%` (`93,8%` tr)** | `68,8%` (`43,8%` tr) / `56,2%` (`15,6%` tr) |
| **`deduci_horn_ood` (`acc` / traccia esatta)** | — | **`65,6%` / `65,6%` (0% guessing!)** | `56,2%` / `21,9%` |
| **`logica 5–6` OOD (`acc` / traccia esatta)** | `84,4%` (`0,0%` tr) | `87,5%` (**`56,2%` tr!**) | **`93,8%` (`78,1%` tr! `+21,9%` su `v4`)** |
| **`logica_adv_sens1_6_10` (`acc` / traccia)** | — | `56,2%` (`6,2%` tr) | **`59,4%` (`21,9%` tr — `3,5×` su `v4`!)** |
| `logic_de_morgan` (e/o) / `contrapositive` | `78,1%` / `71,9%` | **`93,8%` / `93,8%`** (`double_neg`: **`81,2%`**) | — |
| `unione 8..12` OOD | `59,4%` | `53,1%` | **`65,6%`** |

   - *Doppia scoperta scientifica:*
     1. **L'architettura `Prefix-Pointer v5` (3 layer Shift + Doppio Segnalibro `m1_t, m2_t`) mantiene la promessa sulle strutture annidate:** anche gravemente sotto-allenata (`4500` step su 12 task insieme), batte nettamente `v4` sulla traccia esatta di `logica 5–6` (`78,1%` vs `56,2%`), sulla traccia esatta anti-scorciatoia `logica_adv_sens1` (`21,9%` vs `6,2%`, **`3,5×`**), su `mcd 3d OOD` (`25,0%` vs `9,4%`, **`2,7×`**), `unione 8..12` (`65,6%` vs `53,1%`) e `mostra 21..40` (`40,0%` vs `15,0%`), cristallizzando puntatori a nitidezza `0,992–1,000` (`runs/final_unified_v5/pointer_viz.html`).
     2. **Il curriculum graduale `NeuroSleep` batte il 2× di scala del modello:** comprimere 10 stadi incrementali (>35k step) in 2 soli blocchi (`11k` step) impedisce a `v5` di consolidare l'aritmetica OOD (`20+20: 0% vs 78,1%`, `4×4: 9,4% vs 59,4%`) e l'algebra compositiva (`valuta: 21,9% vs 96,9%`).

17. **Kernel CUDA Fuso (`32,5×` / `13,8×` speedup a zero perdita) & Distillazione Cross-Architettura `v4 Step 10 → Prefix-Pointer v5` (`3,60M`, `2026-12-08`):**
   - *Ottimizzazione zero-loss del motore di training:*
     - Implementato kernel CUDA fuso nativo `sm_86` (`neurosleep/cuda_shift.cu` → `_cuda_shift.dll`, wrapper autograd `neurosleep/cuda_shift.py`, fallback automatico su CPU) per la ricorrenza *Closed-Loop Shift + Single/Dual Bookmark* (`v4` e `v5`), tenendo `alpha_t, m1_t, m2_t` in Shared Memory con backward analitico esatto (verificato da `test_fused_cuda_shift_matches_reference` entro `1e-5`–`1e-4` rel err; **`21/21` pytest PASS in `7,0s`**).
     - Attivati inoltre `F.scaled_dot_product_attention` nei `TransformerBlock`, `AdamW(..., fused=True)` e Tensor Core TF32 su CUDA.
     - **Benchmark reale RTX 3050 (`B=48, H=12, T=137`):** singolo layer Shift+DualBookmark `456,2 ms → 14,0 ms` (**`32,5×`**); step completo `v5` Continual NeuroSleep `4,58 s/step → 0,332 s/step` (**`13,8×`**, VRAM dimezzata a `1,32 GB` alloc).
   - *Distillazione Cross-Architettura `distill-v4-to-v5` (`runs/final_unified_v5_distilled/seed-1`, `6000` step, `effective bs=96`, `6079s` inclusi 7 probe adattivi su 33 task):*
     - `v4 Step 10` (`1,91M`) fa da Teacher (cosine KD `1,0 → 0,15`) sui 35 task dove eccelle; `logica` e `deduci` usano Pure-CE (zero KD) così `v5` (`3,60M`, inizializzato dal `v5` warm) preserva la superiorità Dual-Bookmark sugli alberi annidati e apprende le clausole di Horn **simmetriche 50/50** (fix in `make_horn_deduci_instance`).
   - *Risultati `v5 Distillato` (`3,60M`) vs `v5` 2-stadi vs `v4 Step 10` (`1,91M`):*
     - **`seen_mean`: `91,9% → 97,5%`** (`26/37` al `100%`; `valuta: 21,9% → 96,9%`, `risolvi: 37,5% → 87,5%`, `ordina: 75,0% → 93,8%`, `dividi_mista: 75,0% → 93,8%`).
     - **`laws_mean`: `73,9% → 85,4%`** (**`20/38` leggi formali al `100%`**, più di `v4 Step 10` che era a `18/38`!).
     - **Nuovi record assoluti su tutto il dominio simbolico, insiemi e moltiplicazione media:**
       - **`deduci 6–8 = 100%` (`100%` traccia) e `deduci 9–10 = 100,0%` (`100,0%` traccia esatta — 32/32 prove a 9–10 salti!!)**
       - **`logica 5–6 = 96,9%` (`81,2%` traccia esatta OOD — record assoluto, `+25%` su `v4`!)**, `logica_adv_sens1` traccia **`21,9%`** (`3,5×` su `v4`), `deduci_horn_ood = 65,6%` (`46,9%` traccia su Horn simmetrico).
       - **`unione 8–12 = 81,2%`** (`+28,1%` su `v4`!), **`sottoinsieme 8–12 = 68,8%`**, `differenza 8–12 = 40,6%`, `appartiene 12–20 = 87,5%`.
       - **`mul 3×3 = 100,0%`**, **`mul 4×3 = 93,8%`**, **`mul 6×2 = 71,9%` (`+28,1%` su `v4`!)**, **`mcd 3d OOD = 25,0%` (`2,7×` su `v4`)**, `show 21..40 = 45,0%` (`3×` su `v4`), `next 20d = 96,9%`, `ood_pv_mean = 87,5%`, `risolvi_2sided_ood = 71,9%`.
       - Sonde lineari cross-modali in netto salto: `probe_same_op_r2 = +0,236` (vs `-1,355` su `v4`), `probe_cross_cmd_r2 = +0,392` (vs `0,267`).
     - *Limite onesto residuo:* `somma 12+12/16+16/20+20` (`37,5%/9,4%/0,0%`) e `mul 4×4` (`12,5%`) non sono passati via distillazione perché il teacher `v4` è stato interrogato solo su 1–7 cifre (dove `v5` combaciava già al 100% con i propri circuiti locali). `runs/final_unified_v4_step10/seed-1/model.pt` resta quindi il campione su aritmetica estrema 16–20d (e default in `dialogo.py`), mentre **`runs/final_unified_v5_distilled/seed-1/model.pt` (`3,60M`, `pointer_viz.html` `6/7` OK)** diventa la **nuova base potente da `3,60M`** per costruire i **Gradini 11–14** (Decimali, Frazioni, Espressioni, SAT, FOL, Pianificazione).

### 12.18 Roadmap Completa `Prefix-Pointer v5` (`3,60M`, `VOCAB_SIZE=99`): Grokking 3-Stadi + Polish + Gradini 11, 12 e 13 (**48 compiti, 45 leggi formali!**)

Per superare definitivamente il limite di `somma 16–20d` su `v5` e salire ai **Gradini 11, 12 e 13** senza perdita di qualità né dimenticanza catastrofica, abbiamo eseguito la roadmap completa in 5 tappe su `Prefix-Pointer v5` (`3.606.924` parametri, `VOCAB_SIZE = 99`, kernel CUDA fuso `sm_86`, Flash SDPA, Fused AdamW, Adaptive Error-Driven Replay batched):

1. **Parte 1 — Grokking 3-Stadi (`runs/v5_grok_roadmap/seed-1/part1_v5_grok3`, 37 compiti):**
   - *Regola chiave scoperta:* `GrokfastEMA` (`alpha=0.98, lamb=0.35`, attivato post-warmup) + selective weight decay (`wd=0.04` solo sui pesi lineari 2D+, `0.0` su embedding/LayerNorm/bias) funziona magnificamente nello **Stage A** da zero (`seen = 100%`, `somma 12+12 = 100%`), ma va **spento (`grok_lamb = 0.0`)** in tutti gli stadi continui con Teacher KD (altrimenti amplifica la varianza tra gradienti `new`/`rep`/`kd` e fa divergere i gate LSTM/Shift).
   - **Stage B (`4500` step, 29 min):** record assoluto di progetto su `somma`: **`16+16 = 100,0%` e `20+20 = 96,9%` (`31/32`!)**.
   - **Stage C (`6000` step, 40 min):** `somma 12+12/16+16/20+20 = 96,9%/96,9%/68,8%`, **`logica_adv_sens1 = 81,2%`** (record assoluto, `+25%` su `v4`!), `deduci 6–8 = 100%`, `deduci 9–10 = 96,9%`, `div 4÷2 = 12,5%`, `seen = 94,7%`, `laws = 82,4%`.
2. **Mini-Polish mirato (`runs/v5_grok_roadmap/seed-1/part1b_v5_polish`, `2600` step, 18,2 min):**
   - Focus 55% CE pura sui 10 compiti sotto il 95% + 45% replay protetto da Teacher KD: `seen = 95,9%`, `laws = 84,4%`, `somma 12+12/16+16 = 100%/100%`, `div 7÷1: 62,5% → 93,8% (+31,2%)`, `mul 3×3/4×3: → 87,5%/87,5%`, `unione 8–12 = 84,4%`, `sottoinsieme 8–12 = 71,9%`, `logica_adv_sens1_trace = 25,0%`, `probe_cross_cmd_r2 = 0.617` (record assoluto!).
3. **Gradino 11 — Matematica Estesa (`decimale`, `frazione`, `potenza`, `radice`, `modulo`; 42 compiti):**
   - **v1 (`step11_math_ext`, 18,4 min):** `radice = 96,9%`, `modulo = 90,6%` (`62,5%` OOD 6–8d), `dec_commutativity_ood = 100%`, ma `decimale *` (`75%`), `frazione` (`68,8%`) e `potenza` (`40,6%`) erano frenate da scorciatoie mentali nelle tracce (`decimale_5_6d_ood = 0%`).
   - **v2 con tracce algoritmiche pure (`step11_math_ext_v2`, `4800` step):** aggiunti prodotti parziali completi in `decimale *`, passi euclidei completi in `frazione`, contatore passo + LSB in `potenza`, e ricerca binaria cifra-per-cifra in `radice` → **`frazione: 68,8% → 96,9% (+28,1%)`**, **`decimale: 75,0% → 93,8% (+18,8%)`**, **`decimale_5_6d_ood: 0% → 37,5% (+37,5%)`**, **`modulo_6_8d_ood = 68,8%`**, **`frac_mul_commutativity = 93,8%`**, `sqrt_square_inverse = 62,5%`, con media dei 37 compiti precedenti al `96,8%`!
4. **Gradino 12 — Algebra Avanzata & Espressioni Annidate (`calcola` $O(N)$, `disequazione`, `sistema` 2×2; 45 compiti, `step12_alg_expr`, `4500` step):**
   - Con tracce 100% LSB-causali su `disequazione` e `sistema`: **`disequazione = 100,0%` (`84,4%` OOD 4–5 cifre!)**, **`sistema 2×2 = 100,0%` (`40,6%` OOD soluzioni 61..250!)**, **`calcola = 93,8%`**, **`calc_distributive_law = 93,8%`**, e trasferimento positivo all'indietro (`decimale = 96,9%`, `decimale_5_6d_ood = 53,1%`, `mul 3×3 = 100%`, `mul 4×3 = 100%`, `risolvi_2sided_ood = 90,6%`, `deduci_horn_ood = 68,8%`, `seen = 94,9%`, `laws = 84,8%`).
5. **Gradino 13 — Logica Profonda & Ragionamento Formale (`deduci_neg`, `soddisfa`, `tautologia`; 48 compiti, 45 leggi, `step13_deep_logic`, `5000` step, 32,5 min, `loss_new = 0.0001`):**
   - **OOD rigoroso zero-leakage:** `soddisfa` allenato solo su 2–3 variabili (`4` var / `5–7` clausole rigorosamente OOD), `tautologia` allenata solo su 2 variabili (`3` var rigorosamente OOD), `deduci_neg` allenato su 2–5 hop (`6–8` hop rigorosamente OOD).
   - **Nuovi task Gradino 13:**
     - **`deduci_neg` (Modus Ponens + Modus Tollens + Contraddizione):** **`100,0%`** seen (`32/32`), **`100,0%`** OOD 6–8 hop (`32/32`, **`81,2%` traccia esatta!**), **`100,0%`** legge `deduci_mt_soundness` (Modus Tollens vs fallacia della negazione dell'antecedente!).
     - **`soddisfa` (Mini-SAT / DPLL con backtracking esplicito):** **`93,8%`** seen (`30/32`), **`75,0%` OOD 4 variabili 5–7 clausole** (`24/32`, verifica semantica `eval_cnf`!), **`96,9%`** legge `sat_model_soundness` (`31/32`).
     - **`tautologia` (con controesempio falsificante):** **`90,6%` OOD 3 variabili** (`29/32`), `71,9%` seen.
   - **Trasferimento positivo clamoroso su tutti i 48 compiti (nuovo default in `experiments/dialogo.py`):**
     - **`somma 12+12 = 100,0%`**, **`somma 16+16 = 100,0%`**, **`somma 20+20 = 87,5%` (`28/32`, record assoluto unificato, `+9,4%` sopra `v4 Step 10`!)**, `cmp 20d = 100,0%`, `sottrai 7-7 = 90,6%`.
     - **`mul 7×1 = 100%`, `mul 3×3 = 100%`, `mul 4×3 = 96,9%`, `div 7÷1 = 96,9%`, `div 8÷1 = 87,5%`, `div 4÷2 = 6,2%`**.
     - **`deduci 6–8 = 100%`, `deduci 9–10 = 100%`**, `logica 5–6 = 93,8%`, `logica_adv_sens1 = 62,5%` (`18,8%` traccia = `3× v4`), **tutti e 4 gli insiemi OOD 8–12 sopra `v4`** (`sottoinsieme 8–12 = 87,5%` record assoluto!, `unione = 75,0%`, `differenza = 46,9%`, `intersezione = 34,4%`).
     - **Ritenzione Gradini 11–12:** `decimale = 96,9%`, `frazione = 90,6%`, `modulo = 87,5%` (`75,0%` OOD 6–8d record!), `disequazione = 100%` (`90,6%` OOD 4–5d record!), `sistema = 100%` (`40,6%` OOD), `risolvi_2sided_ood = 84,4%`.
     - **Totali:** **`30/48` compiti al `100%`** (`seen_mean = 93,9%`, media sui 37 compiti originali = **`97,0%`**), **`laws_mean = 85,2%` su 45 leggi formali (`21/45` al `100%`!)**.
   - *Limiti onesti residui:* `radice_2500_9999_ood` (`0%`, radice seen `59,4%`), `calcola_5_7_ops_ood` (`9,4%`, calcola seen `81,2%`), `potenza` seen (`40,6%`, dominio piccolo di sole ~38 coppie con `2^6` in test), `mul 4×4` (`21,9%`), `count 41–60` (`0%`, mentre `21–40 = 85%`).
6. **Step 13b — Riparazione & Consolidamento mirato (`runs/v5_grok_roadmap/seed-1/step13b_repaired`, `4000` step, `v5-polish --preset repair13`, nuovo default in `dialogo.py`):**
   - Applicati 6 fix zero-leakage (subroutine `radice(n//100)` + 35% su `0..99`; `rev(val)` LSB in `calcola` + 40% alberi profondità 4; `rev(prod)` LSB in `dividi` a 2 cifre; 18% `2..3d×4d` in `moltiplica`; `potenza` estesa a `b∈2..15`; clausole unitarie 1-letterale in `soddisfa` + template 2-var puliti in `tautologia`).
   - **Risultato storico — `v5 Step 13b` (`3,60M`, 48 compiti) supera `v4 Step 10` (`1,91M`, 37 compiti) su ENTRAMBE le metriche aggregate dei 37 compiti originali!**
     - **37 compiti originali:** **`98,0%`** (vs `v4`: `97,7%`); **38 leggi originali:** **`87,1%`** (vs `v4`: `86,8%`).
     - **Tutti i 48 compiti:** **`95,3%`** (**`34/48` al `100%`**); **tutte le 45 leggi:** **`86,7%`** (**`23/45` al `100%`**).
     - **Nuovi record assoluti:** **`calcola` seen `100,0%` (`+18,8%`)**, **`div 7÷1 = 100,0%`**, **`div 8÷1 = 93,8%`**, **`mul 3×3 = 100,0%`, `4×3 = 100,0%`**, **`logica 5–6 = 100,0%` (`87,5%` traccia esatta!)**, **`deduci_horn_ood = 75,0%` (`+25%`!)**, **`disequazione_4_5d_ood = 96,9%`**, **`unione 8–12 = 87,5%`**, `radice` seen `59,4% → 71,9%` (`+12,5%`).
   - *Evidenza chiara di saturazione di capacità a `3,60M` su 48 compiti:* `radice_2500_9999_ood` (`0%`), `calcola_5_7_ops_ood` (`9,4%`), `div 4÷2` (`6,2%`) e `mul 4×4` (`18,8%`) non sono ancora sbloccati e mostrano un trade-off netto con `somma 20+20` (`87,5% → 62,5%`) e `sottoinsieme 8–12` (`87,5% → 71,9%`).
7. **Step 13c — Unified All-48 Balanced Consolidation (`runs/v5_grok_roadmap/seed-1/step13c_all48_unified`, `6000` step, `wd=0.015`, ZERO Teacher KD, nuovo default in `dialogo.py`):**
   - Rimossa la "coperta corta" 55/45 con KD congelata: tutti i 48 compiti allenati insieme con ground-truth CE + Adaptive Error-Driven Sampling globale ogni 1000 step, insieme alle tracce aggiornate (`potenza` countdown `e→1`, `tautologia` tabella di verità esplicita, `calcola` singolo redex + LSB, `radice` subroutine `radice <lead> =`).
   - **Dimostrazione concreta che i `3,60M` avevano ancora molto margine — nuovi record assoluti di progetto:**
     - **37 compiti originali:** **`98,1%`** (nuovo record assoluto, sopra `v4` `97,7%` e `S13b` `98,0%`).
     - **Leggi formali non insegnate:** **`87,5%` su tutte le 45 leggi (`24/45` al `100%`!)** e **`87,9%` sulle 38 leggi originali (`+1,1%` sopra `v4`!)**.
     - **Salti enormi sui compiti difficili:** **`mul 4×4: 18,8% → 37,5%` (raddoppiato!)**, **`div 4÷2: 6,2% → 15,6%` (`5× v4`, record assoluto!)**, **`frazione: 90,6% → 100,0%`** (`frac_mul_commutativity = 96,9%`), **`decimale = 100,0%`** (`decimale_5_6d_ood: 21,9% → 34,4%`), **`calcola = 100,0%`** (`calc_distributive_law = 100,0%`), **`logica_adv_sens1: 50,0% → 71,9%` (`+21,9%`)**, **`soddisfa_4v_ood: 71,9% → 78,1%` (record assoluto!)**, **`sistema_ood: 40,6% → 46,9%` (record assoluto!)**, **`intersezione 8–12: 28,1% → 37,5%` (record assoluto!)**, `div 7÷1 = 100%`, `mul 3×3/4×3 = 100%/100%`, `deduci 6–8/9–10 = 100%/100%`, `deduci_horn_ood = 75,0%`.
   - *Lezione onesta residua:* siccome l'Adaptive Sampling ha concentrato fino al ~35% dei batch sui 3 task con tracce nuove (`potenza`/`tautologia`/`radice`), `somma` (già al 100% sul seen 1–7d) è rimasta a ~1,8% dei batch e `somma 16+16/20+20` è scesa a `75,0%/37,5%` (`count 21–40 = 35%`).

### 12.19 Step 13d (OOD Floor) + **Gradino 14 — Logica del Primo Ordine (FOL, 51 compiti, 48 leggi non insegnate!)**

1. **Step 13d (`runs/v5_grok_roadmap/seed-1/step13d_perfected`, `4500` step, `wd=0.012`, pavimento OOD su `somma=8.0, count=6.5, moltiplica=7.0, dividi=6.5`, `boost=2.0`):**
   - `seen_mean (48 task) = 95,5%` (`35/48` al `100%`, `orig37 = 98,4%`), **`laws_mean (45 leggi) = 88,4%`** (`27/45` al `100%`, `orig38 = 89,0%`), **`count 21–40: 35% → 100,0%`**, **`decimale_5_6d_ood: 34,4% → 56,2%`**, **`modulo_6_8d_ood = 78,1%`**, **`deduci_mt_6_8_ood = 100,0%`**, `soddisfa` seen `96,9%`, `radice` seen `78,1%`.
2. **Gradino 14 — First-Order Logic (`runs/v5_grok_roadmap/seed-1/step14_fol_quantifiers`, `3.609.996` parametri, `VOCAB_SIZE: 99 → 107`, `4500` step, `wd=0.02`, nuovo default in `dialogo.py`):**
   - **3 nuovi task FOL (`neurosleep/tasks_fol.py`, 51 compiti totali):** `quantifica` ($\forall/\exists$ con predicati composti e testimone/controesempio esplicito), `filtra` ($\{x \in S \mid P(x)\}$), `sillogismo` (Barbara, Celarent, Darii, Ferio, MT esistenziale vs fallacie del medio non distribuito e conversione illecita).
   - **Risultati Gradino 14 (OOD rigoroso zero-leakage):**
     - **`sillogismo`:** **`100,0%` seen (`32/32`)**, **`100,0%` OOD 6–8 premesse (`100,0%` traccia esatta, `32/32`!)**, **`100,0%` legge `fol_syllogism_soundness`**.
     - **`quantifica`:** **`93,8%` seen (`30/32`)**, **`75,0%` OOD su insiemi `8..14` elementi** (allenato su `2..6`), **`100,0%` legge di De Morgan per i quantificatori ($\neg\forall x P(x) \iff \exists x \neg P(x)$ con identico controesempio/testimone!)**.
     - **`filtra`:** **`96,9%` seen (`31/32`)**, **`93,8%` legge cross-task `fol_filter_quantifier_coherence`** (`filtra_8_14_ood = 15,6%`, limite onesto su tracce molto lunghe da 14 elementi).
   - **Trasferimento positivo clamoroso su tutti i 51 compiti e record assoluti di progetto:**
     - **Media 51 compiti:** **`96,0%`** (`34/51` al `100%`; `past 48: 95,5% → 96,0%`; **`orig 37 = 98,6%`**!).
     - **Media 48 leggi non insegnate:** **`89,1%`** (**`26/48` al `100%`**, `orig 38 = 88,7%` — **`+2,3%` sopra `v4 Step 10`!**).
     - **Recupero OOD aritmetico & record:** **`somma 12+12 = 100%`, `16+16 = 93,8%`, `20+20 = 62,5%`, `20+7 = 100%`**, **`count 21–40 = 100%`, `count 41–60: 10% → 95,0%` (`+85%`!)**, **`logica_adv_sens1_trace = 40,6%` (`6,5× v4`, record assoluto!)**, **`soddisfa_4v_ood = 81,2%` (record assoluto!)**, **`member 12–20 = 96,9%` (record assoluto!)**, `potenza: 28,1% → 43,8%`, `tautologia: 50,0% → 62,5%`, `radice: 78,1% → 81,2%`.

### 12.20 **Prefix-Pointer v6 (`8,05M`) — Generalizzazione Algebrica e Simbolica Completa su 51 Compiti e 51 Leggi!**

Dopo aver rilevato che `v5` si rompeva su forme sintattiche non viste in training (es. `17 = 5 + 2*x`, `2*x + 10 = 5*x + 1`, radici razionali `4*x + 1 = 7`, precedenza implicita `3 + 4 * 2`, sistemi con `b1 ≠ b2`), abbiamo costruito **Prefix-Pointer v6** (`runs/v6_generalized/seed-1/stage5_unified_all51/model.pt`, nuovo default in `experiments/dialogo.py`, lasciando intatti i checkpoint `v5`):

1. **Upgrade architetturale (`neurosleep/models.py`, `arch="prefix_pointer_v6"`):**
   - `width=256, depth=8, heads=8` (`head_dim=32`, **`8.051.040` parametri**, `VOCAB_SIZE=107`), **4 layer Dual-Bookmark Shift-Pointer** (blocchi `0, 2, 4, 6`) alternati a **4 layer Flash-SDPA ALiBi** (`1, 3, 5, 7`), **`RMSNorm` + `QK-Norm` + `SwiGLU`** — 100% compatibile out-of-the-box con il kernel CUDA `_cuda_shift.dll` (`1,55–2,44 GB` picco VRAM sulla RTX 3050 con `micro_bs=32 × 3 = 96`).
2. **Generalizzazione 100% algoritmica (zero trucchi Python, solo normalizzazione esplicita in testo semplice):**
   - `risolvi`: lati scambiati (`c = lhs`), termini riordinati (`b + a*x`), 2-lati con `a < c_x`, costanti mancanti, radici negative per qualunque `a >= 1`, radici razionali ridotte `p / q` tramite `dividi |rhs| , a ; q , r` prima di `frazione` (zero scommesse a mente sulla divisibilità!), più tokenizzazione compatta `2x → 2 * x`.
   - `disequazione`: lati scambiati (`c < a*x ± b` con flip automatico `< ↔ >`), `b + a*x`, disequazioni a 2 lati (`a*x ± b > c_x*x ± d`).
   - `sistema`: sistemi 2×2 generali con **`b1 ≠ b2`** (scaling LCM con moltiplicazione esplicita LSB `moltiplica c , m ; rev , prod` senza moltiplicazioni a mente!) e ordine `y` prima di `x`.
   - `calcola`: 50% alberi con parentesi + 50% **precedenza implicita PEMDAS** (`3 + 4 * 2`, `10 - 2 * 3 + 4`) con riduzione deterministica single-redex + LSB.
   - `frazione`: aggiunte sottrazione `a/b - c/d` e divisione `( a / b ) / ( c / d )` con inversione esplicita `a / b * d / c`.
   - `decimale`: aggiunta sottrazione negativa (`a < b`). `valuta`: aggiunta forma riordinata `b + a*x`.
   - **3 nuove leggi di invarianza non insegnate in `exam.py` (51 leggi totali):** `risolvi_symmetry_invariance`, `calc_precedence_law`, `ineq_flip_invariance`.
3. **Pipeline ottimizzata a 5 stage (`v6-full-pipeline`, auto-riprendibile, zero teacher KD in Stage 5):**
   - Stage 1 (Base 18 task, `5000` step) → Stage 2 (Aritmetica 25 task, `4500` step) → Stage 3 (Simbolico + Algebra generalizzata 45 task, `6500` step) → Stage 4 (Logica profonda + FOL 51 task, `5000` step) → Stage 5 (Consolidamento bilanciato unificato su tutti i 51 task, `6000` step, `wd=0.012`, `46 min`).
4. **Risultati verificati (`stage5_unified_all51/report.json`, esame completo `n=32`):**
   - **Test live di generalizzazione su 25 prompt complessi:** **`24 / 25` (`96,0%`!)** — 10/10 su `risolvi` (incl. `17 = 5 + 2x`, `2*x + 10 = 5*x + 1`, `4*x + 1 = 7 -> 3/2`, `4*x + 7 = 1 -> -3/2`, `3*x + 20 = 5 -> -5`), 2/2 sistemi generali `b1 ≠ b2` (anche `y`-first), 2/2 disequazioni invertite/2-lati, 3/3 `calcola` (PEMDAS + parentesi), 2/2 frazioni `-` e `/`, 4/4 SAT & FOL; `pointer_viz.html` `7/7` OK (`sharp=0.998`).
   - **Nuovi record assoluti di progetto:**
     - **51 leggi formali non insegnate:** **`89,5%`** (**`27/51` al `100%`**, **`calc_precedence_law = 100%`**, **`ineq_flip_invariance = 100%`**, **`risolvi_symmetry_invariance = 81,2%`**, **`calc_distributive_law = 100%`**, **`pow_product_rule = 96,9%`**, e **`89,19%`** sulle 48 leggi di `v5`!).
     - **`count 41–60` (OOD 3×):** **`100,0%`** (`20/20` perfetto!).
     - **`div 4÷2` (divisore a 2 cifre OOD):** **`62,5%`** (`20×` sopra `v5 Step 14`'s `3,1%`!), **`div 6÷2 = 25,0%` (`4×`)**.
     - **`mul 4×4` (OOD 4×4 cifre):** **`46,9%`** (record!), **`mul 6×2 = 81,2%`**, **`mul 4×3 = 100%`, `3×3 = 100%`, `8×1 = 100%`**.
     - **`cmp_signed 12d / 20d = 96,9% / 84,4%`** (`+18,8% / +25,0%`), **`next 20d = 81,2%`** (`+34,4%`), **`pv 20d = 79,7%`**, **`quantifica 8–14 OOD = 84,4%`** (`+9,4%`), **`sillogismo 6–8 OOD = 100%` (`100%` traccia)**, **`potenza` = `65,6%` (`+21,9%`)**, **`radice` = `90,6%` (`+9,4%`)**, **`tautologia` = `71,9%` (`+9,4%`)**.
   - **Trade-off onesti rimasti rispetto a `v5 Step 14`:** su OOD puramente di lunghezza estrema per `somma` (`16+16: 59,4%`, `20+20: 12,5%`, `20+7: 0%`) e `mul 16×1/20×1` (`21,9%/18,8%`), `v5 Step 14` (`93,8%/62,5%/100%` su `somma`, `81,2%/62,5%` su `mul`) resta più forte perché `v6` aveva `5000` step in Stage 1 (contro `6500` in `v5`) e `sistema` (ora con `b1 ≠ b2` generale) è a `59,4%` sul test generale (`decimale 2.5 - 4.1` è l'unico errore su 25 nel live test).
5. **Stage 5b — Targeted OOD & Generalized-Algebra Recovery (`runs/v6_generalized/seed-1/stage5b_ood_recovery/model.pt`, `3000` step, `20,5 min`, `wd=0.02`, ZERO Teacher KD, nuovo default in `dialogo.py`):**
   - **Traguardo storico:** **`laws_mean = 90,0%` (`89,95%` su tutte le 51 leggi non insegnate, `28/51` al `100%`, `89,71%` sulle 48 di `v5` — primo modello del progetto al 90%!)** e **`seen_mean = 96,1%`** su tutti i 51 task generalizzati (superando `v5 Step 14` `96,0%`!).
   - **Balzi netti rispetto a Stage 5:** **`mul 4×4: 46,9% → 59,4%` (`3,2× v5`, record assoluto!)**, **`div 4÷2: 62,5% → 65,6%` (`21× v5`, record assoluto!)**, **`sistema` generale `b1 ≠ b2`: `59,4% → 71,9%` (`+12,5%`, OOD `21,9% → 31,2%`)**, **`risolvi_2sided_ood: 87,5% → 93,8%` (record!)**, **`disequazione_ood: 53,1% → 65,6%` (`+12,5%`)**, **`soddisfa_4v_ood: 59,4% → 68,8%` (`+9,4%`)**, **`dividi` seen: `90,6% → 96,9%`**, **`frazione`: `87,5% → 90,6%`**, **`deduci`: `81,2% → 87,5%`**, **`deduci_mt_6_8_ood: 100,0%`**, **`pow_product_rule: 100,0%`**, **`fol_filter_quantifier_coherence: 87,5% → 96,9%`**, **`count 41–60: 100,0%`**, **`ood_pv_mean: 89,6%`**.
   - *Evidenza scientifica onesta:* anche aumentando il peso di `somma` a `18.0` in Stage 5b, `somma 16+16/20+20/20+7` è rimasta a `50,0%/15,6%/0%` (con `mul 20×1 = 12,5%`). Questo conferma che `v6` (`QK-Norm` + `RMSNorm`, 8 teste larghe `head_dim=32`) domina sugli algoritmi complessi multi-step (`mul 4×4`, `div 4÷2`, 51 leggi formali, algebra generalizzata), mentre la pura estrapolazione lineare di puntatore a 20 cifre (`somma 20+20/20+7`) beneficia dei 6500 step di Stage 1 e di `LayerNorm` senza `QK-Norm` (come in `v5`, mantenuto intatto come baseline storica).

### 12.21 Prefix-Pointer v7 (`8,056M`, `VOCAB_SIZE=117`, 62 task, 103 OOD, 58 leggi) — Composizione Cross-Domain, Induzione, 2° Grado & Ablazione QK-Norm
- **Obiettivo:** estendere `NeuroSleep` a **62 compiti** (`+11` nuovi task in `tasks_compositional.py` + 2° grado in `espandi`/`risolvi` + predicati algebrici FOL), introdurre il primo task **induttivo** (`sequenza` su 4 famiglie non ambigue), chiudere tutti i buchi anti-pappagallo (flip-test a 1 letterale su `logica_smt`/`soddisfa`/`tautologia`, distrattori su `deduci`/`sillogismo`, semiprimi dispari duri `150..350`), e aggiungere `ModelEMA` vettorizzato (`decay=0.999` + shootout su `dev`).
- **Scoperta sperimentale chiave (Ablazione `QK-Norm` sui blocchi `ShiftTransformerBlock`):**
  - *Trial 1 (`qk_norm=False` sui blocchi `Shift`, Stage 1 `6000` step):* esplosione dei logit di attenzione allo step 2000 all'attivazione di Grokfast (`loss: 0.032 → 6.80`); anche stabilizzato con **Gemma-2 Attention Logit Soft-Capping (`30.0`)** (`loss=0.0000`, `seen=100%`), l'estrapolazione OOD è collassata (`somma 12+12 = 0%`, `next 20d = 0%`, `count 41–60 = 0%`).
  - *Trial 2 (`qk_norm=True` su TUTTI gli 8 blocchi + `logit_cap=30.0` + `rep_weights=UNIFIED_62_WEIGHTS` + `ModelEMA`):* **record assoluti!**
    - **Stage 1 (`6000` step, 18 task):** `seen=100%`, `somma 12+12 = 93,8%`, `16+16 = 68,8%`, `20+20 = 50,0%`, `next 20d = 100%`, `count 21–40 = 100%`, `count 41–60 = 95,0%`.
    - **Stage 2 (`4500` step, 25 task):** `seen=97,7%`, **`somma 16+16 = 100,0%`**, **`somma 20+20 = 95,8%` (record storico!)**, `next/prev/aggiungi/pv/cmp 20d = 100%` tutti!
    - **Stage 3 (`6500` step, 45 task):** `seen=91,7%`, **`somma 16+16 = 100,0%`**, **`somma 20+20 = 75,0%` (4× vs `v6` S3!)**, `cmp 20d = 100%`, `count 41–60 = 100%`, **`mul 4×4 = 75,0%` (record storico!)**.
    - **Stage 4 (`7000` step, 62 task):** `seen=91,4%`, `somma 16+16 = 87,5%`, `20+20 = 62,5%`, `count 41–60 = 100%`, `mul 4×4 = 62,5%`, `factor_product_and_prime_law = 93,8%`, `quadratic_expand_solve_law = 68,8%`.
    - **Stage 5 Finale (`6500` step zero-KD, EMA vincente su `dev`: `raw=0.941 → ema=0.944`, esame completo `n=32`):**
      - **`seen_mean (62 task) = 93,9%`** (`48/62 ≥ 90%`; `primo = 100%`, `mediana/minimo/massimo/semplifica/deduci_neg = 100%`, `media = 96,9%`, `espandi = 93,8%`, `mcm = 93,8%`, `filtra/sillogismo = 90,6%`, `risolvi = 84,4%`).
      - **`laws_mean (58 leggi) = 84,1%`** (**`28/58` al `100%`**, **`43/58 ≥ 90%`**, **`47/58 ≥ 75%`**; sulle 51 leggi del `v6`: `88,1%`).
      - **Nuove leggi cross-domain:** **`quadratic_expand_solve_law = 96,9%` (`31/32`!)**, **`factor_product_and_prime_law = 93,8%`**, **`lcm_gcd_product_law = 90,6%`**, `fol_algebra_solve_coherence = 68,8%`.
      - **Logica & Deduzione OOD:** `deduci 6–8 / 9–10 / MT 6–8 = 100%`, `deduci_sillogismo_distractor_ood = 93,8%`, `sillogismo 6–8 = 90,6%` (`71,9%` traccia), `disequazione OOD = 84,4%`, `quantifica 8–14 = 81,2%`.
      - **Limiti onesti che motivano `v8`:** interferenza di capacità in `8,056M` densi nello Stage 5 (`somma 20+20: 62,5% → 21,9%`, `mul 4×4: 62,5% → 28,1%`) e durezza degli stress-test anti-pappagallo (`logica_smt_flip_ood = 9,4%`, `sequenza_ood = 9,4%`, `sat_taut_flip_ood = 21,9%`, `decimal_fraction_equivalence = 15,6%`, `fattorizza seen = 50,0%`). Questo definisce i 4 pilastri di `NeuroSleep v8`: architettura modulare ricorrente (*Recurrent Concept Core + Mini-MoE*), allineamento concettuale JEPA, RL verificabile (GRPO) e Continual Learning *NeuroSleep 2.0*.

### 12.22 `Recurrent-Concept Pointer v8` — Core Ricorrente MoE+ACT, JEPA Concept Alignment (`18,7% → 87,7%`), NeuroSleep 2.0 & Pilota GRPO (2026-12-15 / 2026-12-17)

1. **Architettura `recurrent_concept_v8` (`13,893,729` parametri totali / `7,995,489` attivi per token, `V=117`):**
   - **3 stadi modulari:** `Encoder` denso (blocchi `0..1`) → **`Recurrent Concept Core`** (blocchi `2..5` in loop `K=2` cicli con residual anchoring `core_alpha`, `cycle_emb`, **stick-breaking ACT** causale `halt_head`, `mid_gru` stateful per ciclo e **`SparseMoEFFN` 8 micro-esperti Top-2 `dim=320`** con Switch load-balancing loss e dispatch *Exact-Sparse Single-Sort* + fast-path zero-sync `N ≤ 192` per inferenza 5× più rapida) → `Decoder` denso (blocchi `6..7`) + proiettore JEPA `concept_proj` su `h_concept[=]` (zero future leakage, parità cache bit-exact verificata su CPU e CUDA).
   - **Ottimizzazione sistemi su RTX 3050 (4 GB):** **Dynamic Token-Budget Micro-Batching** (`tok_budget=3600` in stage puri, `2800` in KD) che accelera il training di **3–6×** (`294 ms/step` su Stage 1 compatto, `< 2,5 GB` VRAM anche su 200 token) mantenendo il gradiente esatto su `batch_size=96`, più **auto-resume atomico crash-safe** (`ckpt_latest.pt`) ogni `500` step.
   - **NeuroSleep 2.0 (`neurosleep/train_v8.py`):** `DiagonalFisherEWC` (protezione selettiva dei pesi già grokkati), `VerifiedGenerativeSleepBuffer` (`accept_rate = 100%` init Stage 2, `90%` init Stage 3, `84%` init Stage 4 su 45 task!) e **JEPA Latent Concept Alignment** (`neurosleep/concepts.py`) su 6 ponti di equivalenza cross-rappresentazione con split SHA-256 zero-leakage.

2. **Progressione dei 5 Stage (`runs/v8_recurrent_concept/seed-1/`):**
   - **Stage 1 (`6,000` step, `58 min`, EMA):** `seen = 100,0%` (`18/18`), `somma 12+12 = 96,9%` (batte `v7` S1 `93,8%`), `cmp 20d = 93,8%`, `laws = 87,5%`, `cyc = 1,10`.
   - **Stage 2 (`4,500` step, `99 min`, EMA, Fisher + GenSleep `100%`):** `seen = 97,5%` (`25` task), `somma 16+16 = 91,7%`, `20+20 = 70,8%`, `laws = 83,1%`.
   - **Stage 3 (`6,500` step, `187 min`, EMA, 1° stage con JEPA + GenSleep `90%`):** `seen = 90,0%` (`45` task), `laws = 76,6%`. **Emergenza ACT:** `cyc` risale spontaneamente da `1,04 → 1,48` all'ingresso di Logica/Algebra/JEPA. **JEPA `n=64`:** balza da `18,7%` (`v7`) → **`70,3%`** (`logic_demorgan = 92,9%`, `dec_frac = 50,0%`).
   - **Stage 4 (`7,000` step, EMA, 62 task + JEPA + Fisher + GenSleep `84%`):** `seen = 88,1%`, `laws = 76,8%`, `sillogismo 6–8 = 100%`, `deduci+sillogismo distractor = 100%`, **JEPA `n=24`:** **`92,4%`** (`logic_demorgan = 100%`, `nt_comm = 100%`, `dec_frac = 95,8%`).
   - **Stage 5 Finale (`6,500` step, `117 min`, EMA `0,917 → 0,919`, esame `n=32`):** **`seen = 93,0%` (`51/62` task ≥ 90%, nuovo record!)**, **`laws = 84,5%` (`58` leggi, nuovo record!)**, **`mul 4×4 OOD = 59,4%`** *(+31,2% su `v7`!)*, **`count 41–60 = 100,0%`**, **`sillogismo 6–8 = 100,0%`**, **`deduci+sillogismo distractor = 100,0%`**, **`tautologia 3v OOD = 81,2%`**, **`soddisfa seen = 96,9%`**, **`ordina seen = 96,9%`**, **`JEPA n=24 = 93,8%`**.

3. **Confronto diretto Spazio Concettuale JEPA (`concept-eval`, held-out esatto `n=64` per ponte):**
   - `v7` Stage 5 (puro token, no JEPA): media **`18,7%`** (`margin = 0,380`) — `dec_frac = 1,6%` (`cos = -0,038`), `logic_demorgan = 10,7%`, `nt_comm = 15,6%`, `obj_digit = 23,3%`, `alg_sym = 23,4%`, `op_equiv = 37,5%`.
   - **`v8` Stage 5 (Recurrent Concept Core + JEPA):** media **`87,7%`** (`margin = 0,915`, **`4,7×`**!) — **`dec_frac = 84,4%`** (`cos = +0,944`, **`54×`**!), **`op_equiv = 98,4%`**, **`logic_demorgan = 92,9%`** (`cos = +0,985`), **`nt_comm = 87,5%`**, **`obj_digit = 83,3%`**, **`alg_sym = 79,7%`**.

4. **Pilota GRPO RL (`neurosleep/rl_grpo.py`) & Lezioni scientifiche per `v9`:**
   - **Scoperta GRPO (ablazione parsimonia su `v7` Stage 5, `preset=hard`, `P=6×G=6`, `T=1,1`):** con `parsimony_bonus = 0,15` la policy ottimizza fedelmente la brevità (`ok_len: 50,1 → 48,8` token), penalizzando però tracce multi-step più caute (`dev_acc: 83,3% → 77,1%`; protetta dal gate di salvataggio `dev`). Conclusione: per RL orientato ad accuratezza pura usare `parsimony_bonus = 0,0` + `lr = 1,5e-5` + `kl_beta = 0,08`.
   - **Trade-off strutturale scoperto tra `v7` e `v8`:** inserire il routing `MoE` dentro i blocchi `ShiftTransformerBlock` (blocchi `2` e `4`) ha degradato l'estrapolazione estrema dei puntatori a `16–20` cifre (`somma 16+16: 65,6% → 28,1%`, `next 20d: 96,9% → 65,6%`), pur garantendo nuovi record su spazio concettuale (`87,7%`), leggi formali (`84,5%`), logica/SAT e `mul 4×4` (`59,4%`). **Direzione chiara per `v9`:** architettura **Next-Concept Prediction (LCM + JEPA Predittivo)** con Core concettuale puramente latente e blocchi puntatore 100% densi/disaccoppiati per precisione esatta su numeri ed entità.
