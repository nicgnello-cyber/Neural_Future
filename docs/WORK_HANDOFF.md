# NeuroSleep — istruzioni per continuare in ChatGPT Work

> Questo è il passaggio di consegne originale. Il [README aggiornato](../README.md) documenta l'implementazione, i comandi e i risultati successivi al prototipo.

## Contesto
L'utente vuole costruire da zero un piccolo modello neurale linguistico (obiettivo finale circa **100 milioni di parametri**) per studiare se può migliorare generazione dopo generazione senza aumentare la sua dimensione finale. La proposta combina:

- addestramento di nuovi compiti durante la **veglia / wake phase**;
- **sonno artificiale**: replay di dati precedenti e distillazione per consolidare le competenze;
- **riciclo selettivo** di neuroni MLP dormienti / poco attivi;
- **evoluzione** di pesi e strategie di apprendimento su più candidati;
- **selezione e rollback**: il campione migliore rimane protetto;
- futura **espansione temporanea + compressione**, mantenendo circa 100M parametri alla fine di ogni ciclo.

La metafora biologica è una guida, non una rivendicazione di equivalenza neuroscientifica.

## Decisione della conversazione
Per la linea scientifica principale **partire da zero** è preferibile: consente di studiare l'intero processo. Un modello già preaddestrato va mantenuto come controllo e per prototipazione rapida. Con una RTX 3050 da 4GB conviene salire gradualmente: ~0.1M toy -> 1-5M LM reale -> 10-30M -> ~100M, misurando costi prima di ogni scalata.

## Cosa è già presente
Il codice Python/PyTorch dell'MVP in `run.py`, `neurosleep/` e `tests/`. Il toy Transformer da 103.040 parametri svolge due task min/max; implementa replay, distillazione, riciclo ispirato a ReDo, selezione sequenziale, storico JSONL e champion.pt. Questo NON è ancora un 100M LM né una dimostrazione di benefici del metodo sul linguaggio.

## Prima richiesta da eseguire in Work
1. Ispezionare e lanciare test/smoke test dell'MVP.
2. Proporre un piano modulare concreto per un training *from scratch* su testo reale a 1-5M parametri, adeguato alla GPU.
3. Sviluppare una vera evoluzione dei geni (mutazioni ereditarie, semina e budget), misure di forgetting/plasticità e confronti ad armi pari.
4. Non modificare automaticamente repository remoti o avviare training lunghi senza verificare limiti di risorse.
5. Documentare ogni cambiamento, ipotesi, metrica e limite dei risultati.

**Documento principale:** `PROGETTO_NEUROSLEEP.md`.  **Istruzioni d'esecuzione:** `README.md`.
