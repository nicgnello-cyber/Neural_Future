# NeuroSleep

Insegnare a una rete piccola, non pre-allenata, a **capire** la matematica invece di memorizzarla. Si parte dal concetto di numero.

**Tutto il lavoro fatto, con i risultati e le lezioni, è in [docs/RENDICONTO.md](docs/RENDICONTO.md).** La visione originale è in [docs/PROGETTO_NEUROSLEEP.md](docs/PROGETTO_NEUROSLEEP.md).

```text
experiments/numero.py   gradino 1: che cos'è un numero (domande, rete, esame di comprensione)
tests/test_numero.py    test
docs/                   rendiconto, visione originale, dossier
runs/                   risultati di tutte le prove (non in git)
```

Il codice delle fasi precedenti (MVP evolutivo, sogni, plasticità, aritmetica continua, idee radicali, scuola) è nell'etichetta git `archivio-2026-11-24`.

```powershell
python -m pip install -r requirements.txt
python -m pytest tests -q
python -m experiments.numero --output runs/numero/prova --aloud --recurrent --steps 12000 --lr 2e-4
```
