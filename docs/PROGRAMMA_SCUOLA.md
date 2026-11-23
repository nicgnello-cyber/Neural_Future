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
6. **Non si passa al gradino dopo finché il precedente non è capito** (soglia d'esame, sezione 4).
7. **Ripasso.** Ogni lezione contiene una quota di esercizi dei gradini precedenti (il ripasso mescolato alla veglia, che è ciò che ha funzionato contro la dimenticanza in tutto il progetto). Si misura quanto si dimentica di ogni gradino.

## 2. Il quaderno (rappresentazione comune a tutti i gradini)

- **Foglio a quadretti in due dimensioni.** Ogni simbolo ha una **colonna** (unità = 1, decine = 2, …) e, dove serve, una **riga** (le righe dei prodotti parziali, i passi della divisione). Le colonne vengono spostate a caso durante le lezioni, perché anche quelle alte siano esercitate.
- **Caselle etichettate.** Ogni posizione sa che casella viene dopo (ruolo e colonna). In un gradino avanzato la rete dovrà prevederla da sola.
- **Righello.** Alcune teste di attenzione guardano solo dove serve: la stessa colonna, quella precedente (il riporto), la stessa riga, oppure la casella che il procedimento indica (il moltiplicatore, il divisore). Si scorre **da destra** per addizione, sottrazione e moltiplicazione, **da sinistra** per confronto e divisione.
- **Oggetti.** Una fila di simboli `●`; per i rettangoli, righe di `●`; per la retta, una fila con lo zero marcato.
- **Base.** Un simbolo all'inizio di ogni esercizio dice la grandezza della mazzetta (2…16).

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

**Deve capire.** Una frazione è una parte di un tutto diviso in parti uguali (3/4 di una pizza), ma anche una divisione (3/4 = 3 : 4) e un punto sulla retta tra 0 e 1. Frazioni diverse possono indicare la stessa quantità (1/2 = 2/4 = 50/100).

**Lezioni.**
- Con gli oggetti: dividere una fila o un rettangolo in parti uguali e prenderne alcune.
- Frazioni equivalenti e semplificazione (usa il massimo comune divisore del gradino 7).
- Confronto tra frazioni; frazioni sulla retta; frazioni più grandi di 1.
- Operazioni: addizione e sottrazione con lo stesso denominatore, poi con il minimo comune multiplo (gradino 7); moltiplicazione come "una parte di una parte"; divisione come "quante volte ci sta".
- La prova: riportare il risultato alla stessa unità e confrontare.

**Esami.** Denominatori più grandi di quelli allenati; frazioni equivalenti mai viste; operazioni combinate in espressioni.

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

**Deve capire.** Un'equazione è una domanda: "quale numero sta nella scatola?" (□ + 3 = 8). È una **bilancia** in equilibrio: se si fa la stessa cosa sui due piatti, resta in equilibrio. Risolvere vuol dire trasformare la bilancia finché la scatola resta da sola su un piatto.

**Lezioni.**
- Con gli oggetti: una bilancia con scatole e pallini sui due piatti.
- Equazioni in un passo (x + 3 = 8, 3x = 12), poi in due passi (3x + 2 = 14), poi con x da entrambe le parti (5x − 3 = 2x + 9), con parentesi, con soluzioni negative, frazionarie e con la virgola.
- Metodo scritto: a ogni passo la rete scrive l'operazione fatta su entrambi i piatti e la nuova equazione.
- La prova: sostituire la soluzione e controllare che i due piatti siano uguali (il verificatore è l'equazione stessa).
- Problemi a parole tradotti in equazione ("pensa un numero, triplicalo, aggiungi 5: fa 23").
- Casi speciali: nessuna soluzione (x + 1 = x + 2), infinite soluzioni (2x = x + x).

**Esami.** Equazioni più lunghe e con più passaggi di quelle allenate; coefficienti e soluzioni più grandi; soluzioni negative o con la virgola mai viste in quella forma; riconoscere i casi impossibili e indeterminati; problemi a parole nuovi.

## 4. Come si valuta

- **Esame di gradino**: per passare serve il ≥ 99% sugli esami di generalizzazione del gradino (lunghezze fino a 4 volte quelle studiate, lunghezze miste, casi limite) e almeno il 95% sulle basi mai viste.
- **Prova del nove della comprensione**: per ogni gradino almeno un esame che la memoria non può superare (base nuova, operazione inversa mai insegnata, regola ricavata da uno schema).
- **Velocità di apprendimento**: passi necessari per superare il gradino successivo, rispetto a una rete che salta i gradini precedenti.
- **Dimenticanza**: dopo ogni gradino si ripetono gli esami di tutti i precedenti.
- **Guardare dentro**: sonde lineari sulle attivazioni per vedere se la rete rappresenta il valore dei numeri (il "15" interno vicino al "14" e al "16").
- **Semi**: ogni risultato su almeno 3 semi.

## 5. I controlli (per sapere che è la scuola a funzionare)

- **Senza scuola**: stessa rete, stessi dati, solo domanda e risposta (come prima della scuola).
- **Senza gradini**: la rete che impara direttamente la procedura finale, senza i gradini precedenti.
- **Senza ripasso**: per misurare quanto la scuola dimentica.
- **Senza oggetti**: solo simboli, per vedere se il passaggio concreto → simbolo serve davvero.

## 6. Cosa può andare storto

- **File di oggetti lunghe**: centinaia di simboli; si parte con quantità fino a 100–200.
- **Fogli che crescono come n²** (moltiplicazione lunga) o di più (fattorizzazione): contesto e tempo di calcolo; servono righelli in due dimensioni.
- **La base come parametro** richiede che la rete confronti una cifra con la base: non sappiamo quanto le venga naturale.
- **Comporre procedure** (sotto-calcoli a margine) è più difficile che eseguirne una sola.
- **Il quaderno lo prepariamo noi**: la rete sa riempire le caselle che le diamo, non ancora organizzare il foglio da sola. È un gradino futuro: togliere le etichette delle caselle e poi i passaggi scritti ("a mente").

## 7. Stato

| Gradino | Stato |
|---|---|
| 3 — addizione | fatto: 100% fino a 20 cifre, lunghezze miste e catene di riporti (seme 1) |
| 3 — sottrazione con prestito | fatto: 95–100% fino a 20 cifre, 100% su lunghezze miste e catene di prestiti |
| 5 — × una cifra (passaggio intermedio) | in parte: 100% fino a 11 cifre, ~55% a 18–20 (il righello non porta il moltiplicatore in ogni colonna) |
| 5 — moltiplicazione tra numeri di più cifre | da costruire (foglio a due dimensioni) |
| tutti gli altri (1, 2, 4, 6–13) | da costruire |

Codice: `experiments/school.py` (gradini 3 e 5 parziale), `tests/test_school.py`.
