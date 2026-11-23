# La scuola di NeuroSleep: il programma

**Obiettivo.** Insegnare a una rete piccola l'aritmetica come la si insegna a un bambino, in modo che la **capisca** invece di memorizzarla. "Capire" è definito da esami che la memoria non può superare: numeri più grandi di quelli studiati, basi mai viste, operazioni inverse mai insegnate, e la velocità con cui si impara il gradino successivo.

**Da dove nasce.** Nell'addizione (`experiments/school.py`) la rete che vedeva solo domanda e risposta faceva l'11% a 3 cifre; la stessa rete con metodo scritto, foglio a quadretti e righello rigido, studiando fino a 5 cifre, fa il 100% fino a 20 cifre, anche con lunghezze miste e catene di riporti. Sottrazione e moltiplicazione per una cifra seguono (vedi la sezione "Stato").

---

## 1. I principi

1. **Concreto → rappresentazione → simbolo.** Ogni concetto entra prima con gli oggetti (file di pallini, mazzette, rettangoli, passi sulla retta), poi con una rappresentazione intermedia (decine e unità, colonne), solo alla fine con i simboli.
2. **Procedure a piccoli passi scritti.** La rete scrive ogni passaggio sul foglio; ogni passaggio è piccolo e sempre uguale; ogni casella è corretta.
3. **Ogni procedura nuova è fatta di procedure già capite.** I sotto-calcoli si scrivono a margine del foglio, come fa un bambino.
4. **La prova.** Ogni risultato si verifica con l'operazione inversa; la rete impara l'abitudine di controllarsi e di rifare se la prova non torna.
5. **Generalità per costruzione.** La base del sistema di numerazione è un parametro dell'esercizio: la rete non può memorizzare "dopo 9 viene 10", deve capire "quando un gruppo è pieno diventa un'unità del gruppo più grande".
6. **Non si passa al gradino dopo finché il precedente non è capito** (soglia d'esame, sezione 5).
7. **Ripasso.** Ogni lezione contiene una quota di esercizi dei gradini precedenti (il ripasso mescolato alla veglia, che è ciò che ha funzionato contro la dimenticanza in tutto il progetto). Si misura quanto si dimentica di ogni gradino.
8. **La scuola è un'ispirazione, non un vincolo.** Dove un metodo umano è una scorciatoia che per la rete è difficile (stimare la cifra del quoziente, riscrivere tutta l'espressione a ogni passo), si usa il metodo migliore per la rete: più passi, ma facili e verificabili (sottrazioni ripetute, ricorsione).

## 2. Il quaderno: il formato comune a tutti i gradini

### 2.1 La casella

Il quaderno è una sequenza di **caselle**. Ogni casella ha:

| campo | cosa dice | esempio |
|---|---|---|
| simbolo | cosa c'è scritto | `7`, `+`, `●`, `[`, `NO` |
| ruolo | che casella è nel modulo prestampato | cifra di a, riporto, quoziente, azione |
| colonna | il valore posizionale | unità = 1, decine = 2, decimi = −1 |
| riga | in quale riga del foglio si trova | 1, 2, 3, … |
| indirizzo | da quale casella legge (riga, colonna) | il riporto legge la colonna precedente |

Più, come oggi, ruolo e colonna della casella **successiva** (il modulo prestampato). Le colonne si spostano a caso durante le lezioni; le righe si contano **relative** (riga sopra, due righe sopra), così che più righe di quelle allenate non siano un problema.

### 2.2 Le tre regole

1. **Il quaderno non suggerisce.** Ruolo, colonna, riga e indirizzo della casella successiva si calcolano **solo da ciò che è già scritto**, come fa un bambino che sa dove scrivere. Oggi questo vale perché la forma del foglio dipende solo dagli operandi; nei fogli nuovi, che dipendono da risultati intermedi, va garantito per costruzione. Conseguenza: l'esame "ogni casella giusta" equivale esattamente alla risposta generata dalla rete da sola, e il modulo non tradisce mai la risposta (per esempio la sua lunghezza).
2. **Ogni passo è locale.** Tutto ciò che serve a una casella sta al suo **indirizzo** o vicino (colonna accanto, riga sopra). Se serve qualcosa di lontano, il metodo scritto lo **ricopia** vicino (come il bambino ricopia il numero sulla riga nuova). Il **dito** (le teste del righello rigido) vede solo l'indirizzo e i suoi vicini: |Δcolonna| ≤ 1, riga uguale o fino a due sopra. È la generalizzazione di "stessa colonna e colonna precedente", che ha dato il 100% fino a 20 cifre.
3. **Il nuovo si scrive col vecchio.** Ogni foglio nuovo è fatto di righe dei fogli precedenti: non esistono "caselle magiche" che fanno in un colpo un calcolo mai insegnato.

L'indirizzo risolve anche il difetto noto della moltiplicazione per una cifra: oggi il moltiplicatore sta lontano dalle colonne alte e il righello non lo vede (crollo oltre 11 cifre). Con l'indirizzo, ogni colonna legge il moltiplicatore dall'intestazione della riga.

### 2.3 I tre fogli

**Foglio A: in colonna** (gradini 1–4, moltiplicazione per una cifra, confronto). Quello che esiste già: per ogni colonna, cifra di a, cifra di b, riporto entrante, cifra scritta, riporto uscente. Si scorre da destra; il **confronto** scorre da sinistra (per ogni colonna: cifra di a, cifra di b, verdetto finora `= < >`). Ci sono due operazioni di servizio:
- **×10**: ricopia il numero spostato di una colonna e scrive 0 nelle unità. È il valore posizionale del gradino 2.
- **ricopia**: riscrive un numero su una riga nuova.

**Foglio B: a righe** (moltiplicazione lunga, divisione, MCD, fattorizzazione, operazioni con la virgola). Ogni riga è un foglio A, e ogni riga legge le righe sopra di sé alla stessa colonna. Moltiplicazione lunga, 437 × 25:

La moltiplicazione lunga è **ricorsiva**: a × b = (a × b senza le unità) × 10 + a × unità. Esempio, 437 × 25:

```
437×25=
r1  CHIAMA 437×2=         TORNA 874     (b senza le unità: ogni cifra scende di una colonna)
r2  CHIAMA 437×5=         TORNA 2185    (foglio A)
r3  CHIAMA 2185+8740=     TORNA 10925   (874 ricopiato una colonna più a sinistra, con lo zero: ×10)
r4  10925
```

Sono sempre tre chiamate, qualunque sia la lunghezza di b. Un moltiplicatore più lungo vuol dire una chiamata più profonda, non un foglio più lungo. Nel codice, per 10 × 10 cifre: 28 fogli, il più lungo di 168 caselle; con le righe in un foglio unico il padre ne aveva 754.

La divisione **non** usa il metodo umano. Una persona stima la cifra del quoziente perché sottrarre molte volte è noioso. Per una rete invece la stima è il passo difficile e soggetto a errori, mentre il lavoro in più non costa nulla. La divisione è ricorsiva come la moltiplicazione, 9137 : 23:

```
r1  CHIAMA 913:23=       TORNA 39, resto 16    (a senza le unità)
r2  CHIAMA 167 f 23=     TORNA 7, resto 6      (16 ricopiato una colonna a sinistra, più l'unità 7)
r3  397                                        (39 spostato, più 7)
r4  resto 6
```

`f` vuol dire "quante volte 23 sta in 167", ed è a sua volta ricorsivo:
- si calcola 167 − 23;
- se la sottrazione va sotto zero, il prestito finale lo dice: la risposta è 0, con resto 167;
- altrimenti è 1 + (quante volte 23 sta in 144).

Non si indovina e non si corregge mai: ogni passo è una sottrazione già nota, che si verifica da sola. Lo stesso prestito finale fa da **confronto** (a < b se a − b va sotto zero) e sarà il **segno** dei numeri negativi.
- L'**MCD** è Euclide: MCD(a, b) = MCD(b, a mod b), due chiamate per foglio.
- La **fattorizzazione** è una sequenza di prove "n : d" con d = 2, 3, 4, … I divisori composti non dividono mai, perché i loro fattori primi sono già stati tolti, quindi non serve la lista dei primi. Ci si ferma quando d × d > n.

Nel codice, con numeri di 20 cifre, nessun foglio supera 170 caselle:

| Operazione | Fogli | Foglio più lungo |
|---|---|---|
| moltiplicazione 10 × 10 cifre | 28 | 168 caselle |
| divisione 20 cifre : 5 cifre | 132 | 116 caselle |
| MCD 20 e 17 cifre | 858 | 163 caselle |

**Numeri con segno.** Un numero con segno è una cifra di segno (1 = negativo) davanti alle cifre. Le operazioni si riducono a chiamate sui naturali:
- **somma**: con segni uguali si sommano i valori assoluti. Con segni diversi si calcola |a| − |b|: se il prestito finale dice che è andata sotto zero, si chiama |b| − |a|, e il risultato prende il segno del più grande;
- **differenza**: a − b = a + (−b), cioè una chiamata con il segno di b girato;
- **prodotto**: i valori assoluti si moltiplicano; il segno è negativo se lo è esattamente un fattore. Lo zero non è mai negativo.

**Espressioni: per scomposizione, non per riscrittura.** Il metodo della scuola riscrive tutta l'espressione a ogni passo, quindi il foglio cresce come il quadrato della sua lunghezza. Qui l'espressione si **spezza** sull'operazione principale:
- una somma (`e`) si divide nei suoi termini, sui + e − fuori da ogni parentesi;
- un termine (`x`) si divide nei suoi fattori, sui ×;
- un fattore (`a`) è un numero oppure un'espressione tra parentesi, cioè una nuova chiamata a `e`.

Ogni pezzo è una chiamata, e i valori si combinano da sinistra a destra con le operazioni con segno. Per sapere dove spezzare, il foglio scrive prima una riga con la **profondità** di ogni simbolo, cioè quante parentesi sono aperte prima di lui. Ogni profondità è quella a sinistra, +1 dopo "(" e −1 dopo ")": un passo locale. Poi copia i simboli del pezzo e scrive "=" dove trova un separatore a profondità 0. **L'ordine delle operazioni sta tutto in questa scelta**: le somme si spezzano prima dei prodotti, quindi i prodotti si fanno dentro i termini.

```
2+3×(4+5)=
r1  2 3 + 3 × ( 4 + 5 ) =        con le profondità 0 0 0 0 0 0 1 1 1 1 0
r2  CHIAMA x 2=                  TORNA 2
r3  CHIAMA x 3×(4+5)=            TORNA 27   (lì: CHIAMA a 3, CHIAMA a (4+5), CHIAMA 3 t 9)
r4  CHIAMA 2 p 27=               TORNA 29
r5  29
```

Il foglio di un'espressione cresce con la lunghezza della **sua** espressione, non con quella dei numeri né delle parti annidate. Un'espressione di 858 simboli dà però un foglio di circa 3.800 caselle; agli esami servono espressioni di qualche decina di simboli.

Per le **equazioni** la riscrittura resta il metodo naturale. Ogni riga è la riga sopra con **una sola** mossa fatta su entrambi i piatti, e i calcoli sono chiamate. Tutti i gradini alti diventano espressioni o equazioni:
- **potenze**: 2^5 → `2×2×2×2×2`, poi come un'espressione (o meglio, per ricorsione: 2^5 = 2^4 × 2);
- **frazioni**: 3/4 + 1/6 → MCD(4, 6) a margine con Euclide → mcm 12 → `9/12 + 2/12` → `11/12` → semplifica (MCD 1);
- **percentuali**: "25% di 80" → `25/100×80`. Le domande inverse ("che percentuale di 80 è 20?") diventano equazioni;
- **equazioni**: la mossa sottolineata vale per **entrambi i piatti**, poi si semplifica:

```
5x−3=2x+9
r1  mossa [−2x]  →  5x−3−2x=2x+9−2x  →  3x−3=9
r2  mossa [+3]   →  3x=12
r3  mossa [:3]   →  x=4
prova: 5×4−3 = 17,  2×4+9 = 17  OK   (foglio C sui due piatti)
```

### 2.4 La chiamata: il margine è un foglio nuovo

Quando un passo dei fogli B o C ha bisogno di un sotto-calcolo, la rete non lo svolge sullo stesso foglio. Funziona così:
1. scrive `CHIAMA` seguito dal sotto-problema (per esempio `CHIAMA 4370×2=`);
2. il quaderno apre un **foglio nuovo e pulito**;
3. la stessa rete lo risolve con il foglio del gradino che lo sa fare, e quel foglio può a sua volta chiamare;
4. il risultato torna sul foglio di partenza dopo `TORNA`, scritto nelle colonne giuste.

Il quaderno tiene una pila di fogli aperti. Per esempio: espressione → prodotto lungo → ×cifra e somma, cioè tre livelli. Nei fogli B dell'esempio, ogni riga `×5`, `×2`, `+` diventa una chiamata a un foglio A. I fogli A non chiamano: sono già corti e sono quelli che funzionano.

Perché è meglio di un foglio unico:
- **Fogli corti.** Ogni foglio è al massimo poche centinaia di caselle. La moltiplicazione 10 × 10 cifre diventa circa 30 righe brevi più i loro fogli figli, invece di un foglio da circa 2.000 caselle.
- **Generalizza per costruzione.** Più cifre vuol dire più chiamate dello stesso tipo, non un foglio più lungo. Le reti che imparano programmi con la ricorsione generalizzano in modo dimostrabile, quelle senza no (Cai, Shin, Song, ICLR 2017). *Recursion of Thought* (Lee e Kim, 2023) applica questa idea ai transformer: con i simboli di chiamata, modelli minuscoli fanno moltiplicazioni e divisioni di decine di cifre.
- **Ogni chiamata è verificabile da sola.** Il verificatore controlla ogni risultato restituito, e le chiamate a un gradino sono anche esercizi ed esami di quel gradino.
- **La regola 1 vale anche qui.** Il quaderno sa dove scrivere il risultato da ciò che è già scritto.

**Come si allena e come si esamina.**
- *Allenamento*: ogni foglio è un esercizio a sé. Nel foglio padre i risultati delle chiamate sono quelli giusti, scritti dall'insegnante; i fogli figli sono esercizi del loro gradino.
- *Esame*: la rete fa tutto da sola, chiamate comprese, e un errore in un foglio figlio si propaga al padre. È l'esame vero.

### 2.5 Oggetti, base, virgola

- **Oggetti.** File di `●`; per i rettangoli, righe di `●`; per la retta, una fila con lo zero marcato.
  - Contare = sotto ogni pallino si scrive il successivo (un "+1" nel foglio A).
  - Le mazzette = ogni b pallini si sostituiscono con un simbolo di mazzetta.
  - Confrontare due file = appaiare i pallini uno a uno.
- **Base.** Un simbolo in testa a ogni esercizio dice la grandezza della mazzetta (2…16). Le cifre vanno da 0 a 15, e i fogli A e B sono gli stessi in ogni base.
- **Virgola.** Le colonne a destra della virgola sono −1, −2, …: addizione e sottrazione allineano la virgola gratis. La moltiplicazione è una riga "tolgo la virgola", poi il foglio B, poi "rimetto la virgola contando le cifre decimali".
- **Segno.** Il segno è una casella a sé davanti al numero. Le operazioni con i negativi sono tre righe: confronto dei valori assoluti, scelta dell'operazione e del segno, foglio A.

### 2.6 Alfabeto

Cifre 0–15, `●`, mazzetta, `+ − × : / ^ %`, `( ) [ ]`, `=`, `,`, `x`, `□`, segno meno, `< >`, `SEP`, `END`, `NO` (cancello e rifaccio), `OK` (la prova torna), `CHIAMA`, `TORNA`, `V`/`F` (vero/falso), più i simboli dei ruoli. Circa 50 simboli: tutti i gradini usano lo stesso alfabeto e lo stesso studente.

## 3. I gradini

Per ogni gradino: cosa deve capire, come lo si insegna, il metodo scritto, gli esami.

### Gradino 1 — I numeri naturali

**Deve capire.** Contare è aggiungere uno; ogni numero ha un successivo e si va avanti per sempre; lo zero è "nessun oggetto" ed è anche il segnaposto; ogni numero viene prima o dopo un altro.

**Lezioni.**
- *Contare oggetti*: data una fila di `●`, scrivere il conteggio a ogni oggetto (1, 2, …). Il cambio di colonna (9 → 10) nasce dal contare.
- *Successivo e precedente* di numeri scritti, con la catena dei riporti (399 → 400, 1000 → 999).
- *Zero*: la fila vuota; numeri con zeri interni (105, 2003).
- *Confronto*: chi viene dopo contando; poi la procedura da sinistra (prima la lunghezza, poi cifra per cifra).

**Metodo scritto.** Conteggio: un passo per oggetto, ogni passo scrive il numero corrente in colonne, con l'eventuale riporto. Confronto: un passo per colonna, da sinistra, con lo stato "uguali finora / più grande il primo / più grande il secondo".

**Esami.** File più lunghe di quelle viste; successivo di numeri con molte più cifre (fino a 20); confronto di numeri lunghi e di lunghezze diverse; **base mai vista** (contare in base 7 se non è stata insegnata).

### Gradino 2 — Il valore posizionale

**Deve capire.** 15 è 1 decina e 5 unità; dieci decine fanno un centinaio; la cifra vale per la colonna in cui sta.

**Lezioni.**
- *Raggruppare*: da una fila di oggetti fare mazzette da b, poi mazzette di mazzette; scrivere le cifre.
- *Comporre e scomporre*: `347` ↔ "3 centinaia, 4 decine, 7 unità" ↔ `300 + 40 + 7` ↔ la fila di oggetti.
- *Domande da maestro*: quante decine ci sono in 347 (34)? quanto vale il 4 in 347 (40)? arrotonda alle decine.
- *× b e : b come spostamento di colonna* (in base b).

**Esami.** Quantità più grandi; **basi mai viste** (insegnate 2–10 tranne la 7; esame in base 7, 11, 12); passaggio tra rappresentazioni mai allenato in quella direzione; arrotondamento di numeri lunghi.

### Gradino 3 — Addizione e sottrazione

**Deve capire.** Addizione: unire. Sottrazione in tre sensi che sono la stessa operazione: togliere, confrontare (differenza), completare (quanto manca). Riporto = legare una mazzetta; prestito = slegarla. Sono una l'inverso dell'altra.

**Lezioni.**
- Significato con gli oggetti: unire due file; togliere da una fila; mettere due file affiancate e contare l'eccedenza; contare quanto manca.
- Metodo in colonna (già costruito): addizione con riporto, sottrazione con prestito, in qualunque base.
- La prova: (a − b) + b = a; (a + b) − b = a.
- *Che cosa vuol dire "="* (prepara le equazioni, vedi il gradino 13). Fin da subito "=" vuol dire "pesano uguale", non "adesso scrivi il risultato":
  - uguaglianze vere o false (`7 = 3+4` V, `5+2 = 4+3` V, `5+2 = 8` F);
  - la casella vuota in ogni posizione (`3+□ = 8`, `□ = 8−3`, `3+5 = □+2`).

**Esami.** Fino a 20 cifre, lunghezze miste, catene di riporti e prestiti (oggi: 100%); **in basi mai viste**; **operazione inversa mai insegnata**: allenata solo "8 − 5", risolve "quanto manca da 5 a 8"? Velocità di apprendimento rispetto alla rete che non ha fatto i gradini 1–2.

### Gradino 4 — I numeri negativi

**Deve capire.** La retta dei numeri: a destra i naturali, a sinistra i loro specchi. Aggiungere è andare a destra, togliere è andare a sinistra; così la sottrazione è sempre possibile. Situazioni: temperature, debiti, piani interrati.

**Lezioni.**
- Passi sulla retta con oggetti e posizioni.
- Somme e sottrazioni con segno: −3 + 5, 3 − 5, 3 − (−2), −4 − 3.
- Il valore assoluto come distanza dallo zero; il confronto tra negativi (−5 < −2).
- Metodo scritto: decidere il segno del risultato confrontando i valori assoluti, poi usare la sottrazione o l'addizione in colonna già capite.

**Esami.** **Sottrazioni con risultato negativo mai mostrate** (insegnati i negativi solo come passi sulla retta); numeri lunghi con segno; confronto tra negativi lunghi.

### Gradino 5 — La moltiplicazione

**Deve capire.** 3 × 4 sono 3 gruppi da 4, un rettangolo di pallini. Girare il rettangolo non cambia il numero (commutativa); spezzarlo dà la distributiva. × 10 sposta ogni cifra di una colonna. La regola dei segni.

**Lezioni.**
- Rettangoli: costruirli e contarli con le mazzette; girarli; spezzarli.
- *Tabelline ragionate*: ricavare i fatti nuovi da quelli noti (7 × 8 = doppio di 7 × 4; 9 × 6 = 60 − 6).
- × una cifra (già costruito), × 10, × 100: sono passaggi intermedi, non il punto d'arrivo.
- *Moltiplicazione tra numeri di più cifre* (l'obiettivo del gradino, per esempio 4.372 × 589): una riga di prodotto parziale per ogni cifra del secondo numero (4.372 × 9, 4.372 × 8 spostato di una colonna, 4.372 × 5 spostato di due), poi la somma in colonna delle righe. Il foglio diventa a due dimensioni: righe e colonne. Ogni riga è una moltiplicazione per una cifra già capita, la somma finale è l'addizione già capita: la rete deve imparare a comporle.
- Lezioni con entrambi i fattori fino a 4–5 cifre; i casi difficili (riporti lunghi, zeri interni come 4.002 × 305) sono esercizi frequenti.
- *Regola dei segni* dalla continuazione di uno schema: 3 × 1 = 3, 3 × 0 = 0, quindi 3 × (−1) = −3; (−3) × 0 = 0, quindi (−3) × (−1) = 3.
- La prova: la divisione (dopo il gradino 6) o la moltiplicazione in ordine inverso.

**Esami.** Tabelline mai viste ricavate da quelle note; **entrambi i fattori più lunghi di quelli allenati** (fino a 10 × 10 cifre e oltre) e fattori di lunghezze molto diverse (15 cifre × 2 cifre); basi mai viste; **regola dei segni non mostrata** (ricavata dallo schema).

### Gradino 6 — La divisione

**Deve capire.** Spartire (12 caramelle a 3 bambini) e contenere (quante volte il 3 sta nel 12) sono la stessa operazione; il resto; la divisione è l'inverso della moltiplicazione.

**Lezioni.**
- Con gli oggetti: distribuire una fila in gruppi; togliere gruppi da una fila; il resto che avanza.
- *Divisione lunga*, da sinistra: abbassare una cifra, trovare quante volte ci sta il divisore (provando con le moltiplicazioni, controllate dal verificatore), sottrarre, scrivere il resto, abbassare la cifra dopo. Prima divisori di una cifra, poi di più cifre.
- Divisione con segno.
- La prova: quoziente × divisore + resto = dividendo; se non torna, rifare.

**Esami.** **42 : 6 senza averlo mai insegnato, sapendo 6 × 7 = 42**; dividendi e divisori più lunghi; basi mai viste; la rete che si accorge da sola di un errore con la prova.

### Gradino 7 — La fattorizzazione

**Deve capire.** Un numero è primo se con i suoi pallini si può fare solo il rettangolo 1 × n; ogni numero si scompone in primi in un modo solo.

**Lezioni.**
- Rettangoli possibili e impossibili con gli oggetti.
- *Divisioni successive*: provare 2, 3, 5, 7…; se il resto è zero scrivere il fattore e continuare con il quoziente; fermarsi quando il divisore al quadrato supera ciò che resta.
- *Scorciatoie capite*: divisibilità per 2, 5, 10 dall'ultima cifra; per 3 e 9 dalla somma delle cifre, spiegata con il valore posizionale (10 diviso 3 dà resto 1).
- La prova: il prodotto dei fattori ridà il numero.
- Collegamenti: massimo comune divisore e minimo comune multiplo dai fattori.

**Esami.** Numeri con più cifre di quelli allenati; numeri con fattori primi grandi; basi mai viste. **Limite noto**: fattorizzare è lento per natura (nessun metodo veloce noto per numeri grandi), quindi l'obiettivo è il metodo su numeri di qualche cifra, non la velocità.

### Gradino 8 — Espressioni e ordine delle operazioni

**Deve capire.** Un'espressione combina più operazioni; l'ordine non è una convenzione arbitraria ma ha un senso: 2 + 3 × 4 vuol dire "2 più tre gruppi da 4", quindi la moltiplicazione "lega di più". Le parentesi dicono "questo prima". Le domande della vita reale sono espressioni ("compro 3 quaderni da 4 € e una penna da 2 €, pago con 20 €: quanto resto?").

**Lezioni.**
- Con gli oggetti: 2 + 3 × 4 come una fila di 2 e un rettangolo 3 × 4; (2 + 3) × 4 come un rettangolo 5 × 4.
- *Riduzione passo passo*, come nelle espressioni della scuola italiana: a ogni passo la rete riscrive l'espressione facendo una sola operazione, scelta con la regola: prima le parentesi più interne, poi le potenze (dopo il gradino 9), poi × e : da sinistra a destra, poi + e − da sinistra a destra. Ogni operazione è fatta con il metodo in colonna già capito, a margine.
- Parentesi tonde, quadre e graffe annidate.
- *Problemi a parole* tradotti in espressione, poi risolti.
- La prova: ricalcolare l'espressione in un ordine diverso ma corretto (per esempio distribuendo) deve dare lo stesso risultato.

**Esami.** Espressioni più lunghe e **più annidate** di quelle allenate; numeri più lunghi dentro le espressioni; combinazioni di operazioni mai viste insieme; con numeri negativi; il test dell'ordine: 2 + 3 × 4 contro (2 + 3) × 4 in tutte le varianti.

### Gradino 9 — Le potenze

**Deve capire.** 2⁵ sono 2 moltiplicato per se stesso 5 volte (come la moltiplicazione è un'addizione ripetuta). Le regole nascono dal contare i fattori: 2³ × 2⁴ = 2⁷ perché sono 3 + 4 fattori. a⁰ = 1 e a¹ = a dalla continuazione di uno schema (2³ = 8, 2² = 4, 2¹ = 2, quindi 2⁰ = 1: ogni volta si divide per 2). Le potenze di 10 sono il valore posizionale (10³ = un migliaio, una colonna in più per ogni esponente).

**Lezioni.**
- Moltiplicazioni ripetute, scritte passo passo (ogni passo è una moltiplicazione lunga già capita).
- Le regole (prodotto e quoziente di potenze con la stessa base, potenza di potenza) ricavate contando i fattori.
- Esponente 0 e 1 dallo schema.
- Potenze di 10 e notazione delle colonne; quadrati e cubi come aree e volumi di pallini.
- Potenze dentro le espressioni (completa il gradino 8).

**Esami.** Esponenti e basi più grandi di quelli allenati; le regole applicate a casi mai visti; a⁰ ricavato senza averlo mostrato.

### Gradino 10 — Le frazioni

**Deve capire.** Una frazione è un **conteggio di una nuova unità**: 3/4 sono "tre quarti" come 30 sono "tre decine". È il gradino 2 al contrario: là si raggruppa in unità più grandi, qui si spezza in unità più piccole.
- L'unità 1/4 nasce dividendo l'intero in 4 parti **uguali**.
- La frazione è anche una **divisione**: 3 pizze tra 4 bambini fanno 3/4 a testa.
- È anche un **punto sulla retta**.
- Frazioni diverse possono indicare la stessa quantità.

**Lezioni**, in quest'ordine:

| Passo | Con gli oggetti | Cosa capisce |
|---|---|---|
| 1. Spartire | 12 `●` in 4 gruppi uguali; 3 pizze tra 4 bambini | la frazione nasce da parti **uguali**; è una divisione |
| 2. Frazioni unitarie | uno dei 4 gruppi = 1/4; 1/2, 1/3, 1/4, … della stessa fila | 1/d è un'unità, **più piccola se d cresce** |
| 3. Contare in quarti | 1 quarto, 2 quarti, … 4 quarti = 1 intero, 5 quarti = 1 intero e 1 quarto | 3/4 = tre volte 1/4; superato l'intero si "riporta", come al gradino 2 |
| 4. La retta | il segmento 0–1 diviso in d parti | ogni frazione è un punto; frazioni più grandi di 1 |
| 5. Equivalenza | spezzo ogni quarto in 2: 3/4 = 6/8; il contrario è semplificare | stessa quantità, pezzi diversi |
| 6. Confronto | stesso denominatore; stesso numeratore; quanto manca a 1 | ragionare, non fare sempre il conto |
| 7. Somma e differenza | 3/4 + 2/4 = 5 quarti, come 3 decine + 2 decine | si sommano solo unità uguali |
| 8. Denominatori diversi | 1/4 + 1/6: spezzo entrambi in dodicesimi | il denominatore comune è **cambiare mazzetta**; mcm e MCD sono chiamate al gradino 7 |
| 9. Prodotto | rettangolo di pallini: 3/4 delle righe e 2/3 delle colonne | "una parte di una parte"; l'area |
| 10. Divisione | quanti 1/4 stanno in 3? | divisione come misura: "quante volte ci sta" |

**Metodo scritto.** Foglio C; MCD, mcm e i prodotti sono chiamate. La prova si fa con l'aritmetica esatta delle frazioni: il verificatore è perfetto.

**Esami.**
- Denominatori più grandi di quelli allenati; frazioni equivalenti mai viste; frazioni dentro espressioni; problemi a parole.
- **Gli errori tipici dei bambini come trappole**: sono quelli di chi applica una regola dei numeri interi senza capire.
  - "1/8 > 1/6 perché 8 > 6";
  - "1/2 + 1/3 = 2/5";
  - "3/4 di 8 è più di 8";
  - "moltiplicare rende sempre più grande".
- Confronti mai visti che si risolvono ragionando: 7/8 o 8/9? A entrambe manca un pezzo per arrivare a 1, e 1/9 è più piccolo di 1/8.

### Gradino 11 — I numeri con la virgola

**Deve capire.** La virgola estende il valore posizionale verso destra: come 10 unità fanno una decina, una unità si divide in 10 decimi, un decimo in 10 centesimi. 0,25 sono 25 centesimi, cioè 25/100. Le colonne a destra della virgola sono colonne come le altre.

**Lezioni.**
- Con gli oggetti: una mazzetta "slegata" in 10 pezzi più piccoli; righe e quadrati divisi in 10 e in 100.
- Lettura e scrittura; frazioni decimali ↔ numeri con la virgola; confronto (0,5 > 0,45).
- Operazioni in colonna allineando la virgola (il foglio a quadretti ha colonne anche a destra: decimi = −1, centesimi = −2, …); moltiplicazione contando le cifre decimali; divisione che continua dopo la virgola; numeri periodici come divisioni che non finiscono.
- Arrotondamento ai decimi, ai centesimi.

**Esami.** Più cifre decimali di quelle allenate; numeri con molte cifre da entrambe le parti della virgola; operazioni miste in espressioni; passaggio frazione ↔ virgola in casi mai visti.

### Gradino 12 — Le percentuali

**Deve capire.** "Per cento" vuol dire "su 100": il 25% è 25/100 = 0,25. Il 25% di 80 è un quarto di 80. Aumentare del 10% vuol dire moltiplicare per 1,10; sconti, interessi, statistiche.

**Lezioni.**
- Con gli oggetti: una griglia di 100 pallini, colorarne alcuni.
- Percentuale di un numero; quanto per cento è un numero di un altro; il numero di partenza conoscendo la percentuale (le tre domande inverse).
- Aumenti e sconti, anche ripetuti (perché due sconti del 10% non fanno uno sconto del 20%).
- Problemi a parole tradotti in espressione.

**Esami.** Le tre domande inverse anche se ne è stata allenata solo una; percentuali con la virgola; aumenti e sconti ripetuti; problemi a parole nuovi.

### Gradino 13 — Le equazioni

**Deve capire.** Un'equazione è una domanda: "quale numero sta nella scatola?" (□ + 3 = 8). Si fonda su un'idea preparata dal gradino 3: **"=" vuol dire "pesano uguale"**. Il principale ostacolo all'algebra, nella ricerca didattica, è leggere "=" come "scrivi il risultato". L'equazione è una **bilancia** in equilibrio: se si fa la stessa cosa sui due piatti resta in equilibrio. Risolvere vuol dire trasformare la bilancia finché la scatola resta da sola su un piatto.

**Lezioni**, in quest'ordine (ogni metodo nasce quando il precedente non basta più):
1. **Tentativi e prova.** `□ + 3 = 8`: provo un numero, sostituisco, controllo. Il verificatore è l'equazione stessa; la rete conosce già la prova.
2. **Tornare indietro.** "Penso un numero, lo triplico, aggiungo 5: fa 23". Si disfano le mosse in ordine inverso, con le operazioni inverse: −5, poi :3. Funziona finché la scatola compare una volta sola.
3. **La bilancia con gli oggetti.** Scatole e pallini sui due piatti: `2 scatole + 3● = 11●`. Tolgo 3● da entrambi, poi divido in due. È l'unico metodo che regge anche le scatole su tutti e due i piatti (`5 scatole + … = 2 scatole + …`: tolgo 2 scatole da entrambi).
4. **Dalla bilancia ai simboli.** Stesse mosse, scritte col foglio C (sezione 2.3): la mossa sottolineata vale per entrambi i piatti, poi si semplifica.
5. **Forme via via più difficili.** In un passo (x + 3 = 8, 3x = 12), in due passi (3x + 2 = 14), con x da entrambe le parti (5x − 3 = 2x + 9), con parentesi, con soluzioni negative, frazionarie e con la virgola.
6. **Problemi a parole** tradotti in equazione.
7. **Casi speciali**: nessuna soluzione (x + 1 = x + 2, la bilancia non sta mai in equilibrio) e infinite soluzioni (2x = x + x, sta sempre in equilibrio).

**Generare gli esercizi al contrario.** Creare un'equazione è il contrario di risolverla. Si parte dalla soluzione (`x = 4`) e si applicano mosse a caso su entrambi i piatti (×3, +2, +2x, …). Si ottengono equazioni infinite con soluzione nota, e il percorso di soluzione è quello all'indietro. Vale per le lezioni e per i sogni.

**Cosa NON si insegna.** La regola "porto dall'altra parte e cambio segno" è una scorciatoia mnemonica. Se la rete ha capito la bilancia deve poterla usare bene da sola, e un esame controlla che non sbagli i segni sui casi mai visti.

**Esami.** Equazioni più lunghe e con più passaggi di quelle allenate; coefficienti e soluzioni più grandi; soluzioni negative o con la virgola mai viste in quella forma; riconoscere i casi impossibili e indeterminati; problemi a parole nuovi.

## 4. Come si allena: tutti i metodi, ognuno con la sua prova

### 4.1 Le sei fasi di ogni gradino

Come in classe, ogni gradino passa per sei fasi:
1. **Concreto.** Gli oggetti: pallini, mazzette, rettangoli, retta, bilancia.
2. **Esempi svolti.** Fogli completi scritti dall'insegnante; la rete impara a riempire ogni casella (ciò che facciamo oggi).
3. **Esempi che sbiadiscono.** La rete scrive da sola parti sempre più grandi del foglio: prima l'ultima colonna, poi metà, poi tutto. Il verificatore corregge le caselle sbagliate, e la correzione è la lezione. Serve perché una rete allenata solo su fogli perfetti non ha mai visto i propri errori e non sa riprendersi (in letteratura è lo *scheduled sampling*, Bengio et al. 2015).
4. **Esercizio libero e correzione del compito.** La rete risolve da sola e il verificatore controlla.
   - I fogli giusti diventano esercizi.
   - I fogli sbagliati diventano esercizi di **"trova l'errore"**: la riga sbagliata, poi `NO`, poi la riga rifatta.
   - È così che la rete impara l'abitudine della prova.
5. **Sonno.** Di notte la rete sogna esercizi dei gradini già fatti e il verificatore li corregge. Si usa ciò che ha funzionato nel progetto: il ripasso verificato mescolato alla veglia e l'ottimizzatore condiviso tra veglia e sonno.
6. **Esame.** Si passa al gradino dopo solo superando la soglia (sezione 5).

### 4.2 I metodi lungo tutto il corso

| Metodo | Cosa si fa | Perché |
|---|---|---|
| **Difficoltà adattiva** | gli esercizi si scelgono dove la rete sbaglia ancora, con il successo tra 70% e 85%; la lunghezza massima sale quando quella attuale è superata | si impara al bordo di ciò che si sa (la "zona di sviluppo prossimale") |
| **Casi limite in quota fissa** | catene di riporti e prestiti, zeri interni, resto zero, denominatore 1 | sono i casi che chi memorizza sbaglia; con le catene di riporti funziona già |
| **Pratica mescolata** | dopo che un'operazione è introdotta, esercizi di tipo diverso mescolati nella stessa lezione | la rete impara a **scegliere** il metodo, non solo a eseguirlo; in matematica è uno degli effetti più solidi della ricerca didattica |
| **Ripasso distanziato** | il ripasso si concentra sui gradini che si stanno dimenticando, misurati con mini-esami frequenti | contro la dimenticanza, al costo minimo |
| **Casi a confronto** | esercizi a coppie che differiscono in una cosa sola: 2+3×4 e (2+3)×4; 3/4 e 4/3; x+3=8 e 3x=8 | la differenza mostra che cosa conta |
| **Più rappresentazioni** | traduzioni oggetti ↔ colonne ↔ simboli ↔ retta, in tutte le direzioni | un concetto capito sopravvive al cambio di rappresentazione |
| **Domande inverse e prova** | in ogni gradino la domanda al contrario, e la verifica con l'operazione inversa | chi ha capito un'operazione sa anche disfarla |
| **Variazione che smaschera la memoria** | basi diverse, colonne e righe spostate a caso, lettere diverse per l'incognita | ciò che non cambia è il concetto, ciò che cambia non si può memorizzare |
| **Errori tipici da trovare** | fogli con l'errore tipico dei bambini da trovare e correggere | allena la verifica e mette in guardia dalle regole superficiali |
| **Chiamate** | i sotto-calcoli si fanno chiamando un foglio nuovo (sezione 2.4) | fogli corti; generalizzazione per costruzione |
| **Allenare oltre l'adattamento** | weight decay; si continua ad allenare dopo che l'errore di allenamento è zero, guardando l'esame e non la loss | la soluzione che generalizza può arrivare molto dopo quella che memorizza (il *grokking*, Power et al. 2022) |
| **Regola di apprendimento evoluta** | la regola trovata da cristallo + scuola sostituisce AdamW | da usare solo se batte AdamW su un gradino che non ha mai visto durante l'evoluzione |

### 4.3 Ogni metodo deve guadagnarsi il posto

Per ogni metodo c'è un controllo (sezione 6): la stessa scuola **senza** quel metodo. Se toglierlo non costa nulla sugli esami di comprensione, lo si toglie. Alla fine resta il minimo che fa capire tutto, ed è anche il risultato scientifico: **quali** ingredienti servono per capire invece di memorizzare.

## 5. Come si valuta

- **Esame di gradino**: per passare serve il ≥ 99% sugli esami di generalizzazione del gradino (lunghezze fino a 4 volte quelle studiate, lunghezze miste, casi limite) e almeno il 95% sulle basi mai viste.
- **Prova del nove della comprensione**: per ogni gradino almeno un esame che la memoria non può superare (base nuova, operazione inversa mai insegnata, regola ricavata da uno schema).
- **Velocità di apprendimento**: passi necessari per superare il gradino successivo, rispetto a una rete che salta i gradini precedenti.
- **Dimenticanza**: dopo ogni gradino si ripetono gli esami di tutti i precedenti.
- **Guardare dentro**: sonde lineari sulle attivazioni per vedere se la rete rappresenta il valore dei numeri (il "15" interno vicino al "14" e al "16").
- **Semi**: ogni risultato su almeno 3 semi.

## 6. I controlli (per sapere che è la scuola a funzionare)

- **Un metodo alla volta**: per ogni metodo della sezione 4, la stessa scuola senza quel metodo.

- **Senza scuola**: stessa rete, stessi dati, solo domanda e risposta (come prima della scuola).
- **Senza gradini**: la rete che impara direttamente la procedura finale, senza i gradini precedenti.
- **Senza ripasso**: per misurare quanto la scuola dimentica.
- **Senza oggetti**: solo simboli, per vedere se il passaggio concreto → simbolo serve davvero.

## 7. Cosa può andare storto

- **File di oggetti lunghe**: centinaia di simboli; si parte con quantità fino a 100–200.
- **Fogli lunghi.** Le chiamate (sezione 2.4) li evitano. Restano due cose:
  - la fattorizzazione cresce con √n, quindi agli esami solo numeri fino a 6–7 cifre o con fattori piccoli;
  - la **scrittura breve** resta un confronto da fare: con l'indirizzo la rete legge x e y dove sono e scrive solo cifra e riporto. Va provata perché la ricopiatura è parte di ciò che ha funzionato.
- **Errori che si propagano tra le chiamate.** Uno sbaglio in un foglio figlio rovina il padre. Per questo c'è la prova in ogni foglio e il `NO` che permette di rifare.
- **Le fasi 3–4 (la rete che scrive da sola) costano**: generare costa più che correggere un foglio dato. Si usano su una quota delle lezioni.
- **L'indirizzo calcolato da ciò che è scritto** (regola 1) va programmato con cura per ogni foglio: un errore lì farebbe trapelare la risposta. Ogni foglio ha un test: la forma calcolata casella per casella deve essere uguale a quella del foglio completo.
- **La base come parametro** richiede che la rete confronti una cifra con la base: non sappiamo quanto le venga naturale.
- **Comporre procedure** (sotto-calcoli a margine) è più difficile che eseguirne una sola.
- **Il quaderno lo prepariamo noi**: la rete sa riempire le caselle che le diamo, non ancora organizzare il foglio da sola. È un gradino futuro: togliere le etichette delle caselle e poi i passaggi scritti ("a mente").

## 8. Stato

| Gradino | Stato |
|---|---|
| 3 — addizione | fatto: 100% fino a 20 cifre, lunghezze miste e catene di riporti (seme 1) |
| 3 — sottrazione con prestito | fatto: 95–100% fino a 20 cifre, 100% su lunghezze miste e catene di prestiti |
| 5 — × una cifra (passaggio intermedio) | in parte: 100% fino a 11 cifre, ~55% a 18–20 (il righello non porta il moltiplicatore in ogni colonna) |
| 5 — moltiplicazione tra numeri di più cifre | quaderno pronto (foglio B ricorsivo), studente non ancora allenato |
| formato del quaderno | costruito in `experiments/quaderno.py`: casella con indirizzo, dito, chiamate, foglio A (+, −, × una cifra, basi 2–16), moltiplicazione lunga ricorsiva, sottrazione con segno (confronto), divisione per sottrazioni ripetute, MCD, numeri con segno (+, −, ×), espressioni con + − × e parentesi per scomposizione, generazione libera per gli esami. Da costruire: fattorizzazione, divisione nelle espressioni, potenze, frazioni, virgola, equazioni |
| togliere l'impalcatura | da costruire: (1) la rete prevede da sola ruolo, colonna e indirizzo della casella dopo; (2) testo semplice con le colonne scritte dalla rete; (3) passaggi interiorizzati ("a mente") |
| metodi di allenamento (sezione 4) | in uso: esempi svolti, casi limite, colonne spostate, ripasso e sonno; il resto da costruire |
| tutti gli altri (1, 2, 4, 6–13) | da costruire |

Codice: `experiments/school.py` (gradini 3 e 5 parziale, con i risultati), `experiments/quaderno.py` (il quaderno nuovo), `tests/test_school.py`, `tests/test_quaderno.py`.
