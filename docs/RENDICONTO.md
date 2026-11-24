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

**Dove siamo.** Gradino 1, "che cos'è un numero". La rete conta oltre il già visto fino a 31, ma non sa ancora mostrare più di 20 pallini, non tiene un'idea unica di numero tra pallini e cifre, e la coerenza sulle dimensioni nuove è bassa.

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

1. Finire la prova 7: teste locali (ogni posizione guarda un vicinato della stessa grandezza qualunque sia la lunghezza) più strato ricorrente.
2. Per il mostrare: domande che costringono a confrontare il numero detto con quello chiesto, cifra per cifra (per esempio "è uguale?" tra due numeri scritti lontani).
3. Per un'idea unica di numero, guardare le sonde e, se serve, interventi causali: cambiare il numero dentro la rete e vedere se la risposta cambia di conseguenza.
4. Se il gradino 1 passa l'esame, passare al gradino 2.

### 9.6 Il programma completo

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
