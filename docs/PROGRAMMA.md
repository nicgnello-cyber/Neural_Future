# NeuroSleep: insegnare la matematica a una rete piccola, davvero

**Obiettivo.** Una rete piccola, non pre-allenata, che **capisce** i concetti della matematica, dal numero alle equazioni, invece di memorizzarli.

## 1. La regola

- **Impara solo la rete.** Python fa l'insegnante (scrive gli esempi) e l'esaminatore (controlla le risposte). Non costruisce mai il campo per la rete: niente posizioni, colonne o ruoli calcolati da noi, niente maschere di attenzione fatte a mano, niente procedure o chiamate guidate da Python.
- **All'esame la rete riceve solo la domanda** e scrive da sola tutta la risposta.
- **Architettura generica**, uguale per qualsiasi compito. Oggi è un transformer causale senza codifica di posizione (NoPE): la maschera causale basta per distinguere le posizioni, e in letteratura è la scelta che generalizza meglio sulle lunghezze. Cambiarla è lecito solo con un'altra scelta generica (per esempio una rete che ripete i suoi strati).
- **La rete non è pre-allenata**: parte da pesi casuali.
- **Esempi svolti.** Sono ammessi solo in allenamento e solo in testo semplice: sono un libro di scuola, non un aiuto all'esame. I concetti si esaminano sempre senza passaggi scritti. Ogni volta che si usano, c'è un controllo con solo domanda e risposta.

La scuola con fogli, colonne, righello e chiamate (`school.py`, `quaderno.py`) violava questa regola ed è stata tolta. I suoi risultati, compreso il 100% fino a 20 cifre, **non contano** come prova di comprensione.

## 2. Che cosa vuol dire "ha capito"

Tre tipi di prova, che devono essere tutte d'accordo:
1. **Domande che la memoria non può superare**: dimensioni più grandi di tutte quelle studiate, domande inverse mai allenate, proprietà (a + b = b + a), trovare l'errore.
2. **Coerenza**: domande diverse sullo stesso numero devono dare risposte che si accordano tra loro.
3. **Guardare dentro**: una sonda lineare legge il numero dallo stato interno della rete, ed è **la stessa** idea di numero sia quando il numero arriva come pallini sia quando arriva come cifre. In seguito, interventi causali: si cambia il numero dentro la rete e la risposta deve cambiare di conseguenza.

Ogni prova ha un controllo: la rete non allenata (e, quando serve, una rete che memorizza). Se anche il controllo la supera, la prova non vale.

## 3. Gradino 1 — Che cos'è un numero (`experiments/numero.py`)

Sei domande, una sola rete: deve usare **una sola idea di numero** per rispondere a tutte.

| Domanda | Esempio |
|---|---|
| contare | `●●●●●●● =` → `7` (con `--aloud`: `1 , 2 , … , 7`) |
| mostrare | `13 =` → 13 `●` |
| successivo | `399 =` → `400` |
| precedente | `400 =` → `399` |
| confrontare pallini | `●●●● , ●●●●●● =` → `<` |
| confrontare cifre | `1003 , 998 =` → `>` |

Si studiano file di 0–20 pallini e numeri fino a 3 cifre.

**L'esame**, con soglie fissate prima di vedere i risultati:

| Prova | Soglia |
|---|---|
| dimensioni studiate, ogni domanda | ≥ 99% |
| più grande del mai visto (file di 21–40 pallini, numeri di 4–6 cifre) | ≥ 90% |
| coerenza: confronto di pallini e di cifre danno lo stesso verdetto | ≥ 99% studiate, ≥ 95% più grandi |
| coerenza: mostro n pallini e li riconto → n | ≥ 99% studiate, ≥ 95% più grandi |
| sonda da pallini a cifre (R², almeno uno strato) | ≥ 0,9, con la rete non allenata sotto 0,5 |

## 4. I gradini successivi

Ognuno ha domande, esame di comprensione e controlli come il gradino 1:
1. numero e contare;
2. valore posizionale e raggruppare (decine, basi diverse);
3. addizione e sottrazione;
4. negativi;
5. moltiplicazione (anche lunga);
6. divisione;
7. fattorizzazione;
8. espressioni e ordine delle operazioni;
9. potenze;
10. frazioni;
11. numeri con la virgola;
12. percentuali;
13. equazioni.

## 5. Gli strumenti leciti per l'allenamento

Python come insegnante può:
- generare esempi, anche esempi svolti in testo semplice;
- scegliere la difficoltà (difficoltà adattiva);
- mescolare il ripasso dei gradini vecchi;
- correggere i sogni della rete con il verificatore. Il ripasso verificato mescolato alla veglia e l'ottimizzatore condiviso tra veglia e sonno sono i risultati che restano validi del progetto.

## 6. Stato

| Gradino | Stato |
|---|---|
| 1 — numero e contare | prima prova (domanda e risposta, 4 strati × 128, 4.000 passi, 2 minuti): **non capito**. Dimensioni studiate ~100%, ma file più lunghe 0% (contare e mostrare), successivo e precedente a 4–6 cifre 13–27%. Coerenza del confronto pallini/cifre solo 91% anche sulle dimensioni studiate. La sonda da pallini a cifre è negativa: due idee separate, non un concetto. La grandezza delle file è però leggibile linearmente fino a 40 (R² 1,0), anche oltre le file studiate. Prossima prova: contare ad alta voce (`--aloud`) e domande che mescolano pallini e cifre |
| 1 — seconda e terza prova | 10 domande, tra cui confronti misti, cifre e pallini insieme ("7 ●●●●●●● , 3 ●●●") e "dicono la stessa cosa?". 20.000 passi, lr 2e-4, con e senza "tocco e dico" (● 1 ● 2 …). Entrambe **non capito**: oltre le dimensioni studiate contare e mostrare restano 0%; la coerenza sulle dimensioni studiate sale a 97–98,5%, su quelle nuove crolla (28–38%). Diagnosi da ciò che scrive: con "tocco e dico" su 21 pallini recita 1…20 e si ferma, cioè **ha memorizzato la filastrocca fino a 20** invece di usare "il numero di prima più uno", che pure conosce (dopo 1999 dice 2000). Su 4567 il successivo è "458": perde il segno con più cifre (un problema di posizione). Il training più lungo rende più precisa la rete su ciò che sa, non le fa capire di più |
| 1 — quarta prova: contare a partire da un numero qualsiasi | Con "conta da 37 questi pallini" la partenza cambia sempre, e la filastrocca non basta più. **Primo passo avanti**: conta correttamente 21–25 pallini mai visti (dopo 20 dice 21, 22, …); contare file più lunghe passa dallo 0% al 32,5%. I nomi ora sono giusti: l'errore che resta è **quando fermarsi** (con 26 pallini si ferma a 25; oltre 33 si perde). Mostrare resta 0% (con 21 si ferma a 12). Con le posizioni relative (RoPE) va peggio (40 pallini → 26; 4567 → "5 6 8"): si resta senza posizioni |
| 1 — quinta prova | Mostrare a partire da un numero qualsiasi ("da 37 fino a 41"), e "prima conto, poi rispondo" per le domande che chiedono il nome di una fila. **Non sblocca il mostrare**: con 26–30 richiesti si ferma a 16–20, cioè si ferma quando coincide l'ultima cifra (un'altra scorciatoia). Contare resta intorno al 30%; il confronto misto peggiora, perché ora dipende da un conteggio ancora impreciso. La rete in loop è stata fermata a metà, perché era lenta e attaccava lo stesso problema in modo indiretto. **Conclusione**: in tre prove l'errore che resta è sempre tenere il segno con precisione (a che pallino sono, quando fermarmi). È un limite dell'attenzione, e cambiare gli esempi non basta più |
| 1 — sesta prova: strato ricorrente | **Migliora il contare**: conta esattamente fino a **31** pallini mai visti (prima 25), e contare file più lunghe passa dal 29% al **55,5%**. Oltre 31 perde un pallino (con 40 dice 38). Il successivo su numeri più lunghi ora a volte è giusto (99999 → 100000), ma su 4567 scrive "4568" con una cifra in più o perde cifre (123456 → 1236). **Mostrare resta 0%**: sbaglia le decine (con 22 richiesti si ferma a 32), cioè non confronta bene il numero detto con quello chiesto. La coerenza sulle dimensioni nuove crolla (13%). Diagnosi: le teste di attenzione si confondono su sequenze più lunghe di quelle viste |
| 1 — settima prova (in corso) | Strato ricorrente + metà delle teste **locali** (vedono solo gli ultimi 8 simboli, come nei transformer a finestra scorrevole): ogni posizione guarda un vicinato della stessa grandezza qualunque sia la lunghezza; l'altra metà delle teste vede tutto, per ritrovare il numero chiesto | La stessa, con uno strato ricorrente (LSTM) sotto l'attenzione. È generico: uno stato che si aggiorna a ogni simbolo, e può tenere conti esatti su qualsiasi lunghezza |
| tutti gli altri | da costruire |
