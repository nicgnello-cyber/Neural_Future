"""Audit the completed battery and write one Italian report."""
import json
from pathlib import Path
from statistics import mean,stdev

from experiments.dream100 import SEEDS,SOURCES,WIDTHS,SIZE,split

def load(path): return json.loads(path.read_text())

def hybrid_section(out):
    from experiments.dream100_sequence import SEEDS as init_seeds, SPLITS
    from experiments.dream100_hybrid import HYBRIDS
    folder = out / "sequence"
    if not (folder / f"{SPLITS[0]}-{init_seeds[0]}" / (HYBRIDS[0]+".json")).exists():
        return []
    names = {"wide_replay":"Solo ripasso", "wide_dream":"Ripasso e sogni sul nuovo",
             "wide_extra":"Più ripasso reale sul vecchio",
             "wide_mixed":"Ripasso e sogni sul vecchio e sul nuovo",
             "wide_targeted":"Stessa miscela con riciclo mirato", "wide_random":"Stessa miscela con reset casuale"}
    records = {arm:[load(folder / f"{s}-{i}" / (arm+".json")) for s in SPLITS for i in init_seeds]
               for arm in names}
    def final_score(r):
        return mean(r["cycles"][-1]["final"].values())
    def loss(r):
        stages = [r["base"]] + [c["final"] for c in r["cycles"]]
        return mean(max(h[t] for h in stages[:-1] if t in h)-stages[-1][t] for t in stages[-2])
    lines = ["## Ripasso, sogni sulle vecchie abilità e recupero neurale", "",
             "Il modello precedente ripassava dati reali e sognava sul nuovo compito. Le varianti aggiungono più ripasso delle abilità vecchie oppure generano sogni verificati anche per queste. Sei prove appaiate, tre cicli per prova, stessa base, stessi ordini e partizioni del confronto a cinque abilità. I controlli precedenti vengono riutilizzati. Tutti i metodi in questa sezione impiegano espansione e compressione.",
             "", "| Strategia | Media finale (5 abilità) | Media delle 4 precedenti | Ultima abilità | Calo delle 4 precedenti dal massimo storico |",
             "|---|---:|---:|---:|---:|"]
    for arm, runs in records.items():
        previous, new = [], []
        for r in runs:
            scores = r["cycles"][-1]["final"]
            last = r["order"][-1]
            previous.append(mean(v for t,v in scores.items() if t!=last))
            new.append(scores[last])
        lines.append(f"| {names[arm]} | {100*mean(map(final_score,runs)):.2f}% | {100*mean(previous):.2f}% | {100*mean(new):.2f}% | {100*mean(map(loss,runs)):.2f} punti |")
    lines += ["", "| Confronto | Differenza finale (punti) | Min–max | Prove a favore |", "|---|---:|---:|---:|"]
    for a,b in [("wide_extra","wide_dream"),("wide_mixed","wide_dream"),("wide_mixed","wide_extra"),
                ("wide_mixed","wide_replay"),("wide_targeted","wide_mixed"),("wide_targeted","wide_random")]:
        ds = [100*(final_score(r)-final_score(q)) for r,q in zip(records[a],records[b])]
        lines.append(f"| {names[a]} meno {names[b]} | {mean(ds):+.2f} | {min(ds):+.2f} / {max(ds):+.2f} | {sum(d>0 for d in ds)}/6 |")
    lines += ["", "### Distribuzione degli aggiornamenti", "",
              "| Strategia | Ripasso reale vecchio | Ripasso reale nuovo | Sogni vecchi | Sogni nuovi |",
              "|---|---:|---:|---:|---:|", "| Solo ripasso | 50% | 50% | 0% | 0% |",
              "| Ripasso e sogni sul nuovo | 50% | 25% | 0% | 25% |",
              "| Più ripasso reale sul vecchio | 62,5% | 25% | 0% | 12,5% |",
              "| Sogni sul vecchio e sul nuovo, tutte le varianti | 50% | 25% | 12,5% | 12,5% |",
              "", "Le quote valgono per sonno e distillazione. La veglia usa soltanto dati reali del compito nuovo. Per ogni turno il modello a sogni misti genera e risolve 96 esempi nuovi del compito corrente e 96 suddivisi equamente fra quelli precedenti. Ogni esempio deve superare il verificatore. La deduplicazione delle coppie per compito copre tutti e tre i cicli nelle nuove varianti. La memoria conserva 512 esempi reali vecchi. Il numero di passi è uguale, il tempo per generare e misurare le attivazioni può variare. La quota aggiuntiva di ripasso reale e i sogni vecchi usano etichette esatte durante il sonno. La distillazione finale usa anche le risposte del teacher.",
              "", "### Quante unità sono state recuperate", "",
              "Subito dopo il ritorno alla taglia iniziale e prima dei 96 passi di distillazione, si misurano le attivazioni assolute post-GELU nei due blocchi MLP su 96 esempi reali di ciascun compito già incontrato, incluso quello corrente. Il punteggio di un'unità è rapportato alla media del proprio blocco. La soglia storica del 2,5% viene solo misurata. La variante attiva ammette unità sotto il 50% della media e reimposta al massimo due delle 256 unità per blocco, scegliendo prima i punteggi più bassi. Il controllo casuale calcola la quota sulla propria traiettoria e sceglie posizioni casuali nello stesso blocco. Si reinizializzano i pesi in ingresso e si azzerano quelli in uscita. Questo misura l'effetto del reset sulle prestazioni, senza stabilire che ogni singola unità sia tornata utile.",
              "", "Per il conteggio alla soglia storica si usa un controllo separato sui sei modelli finali, con tutte le cinque regole e le 540 coppie di sviluppo in entrambi gli ordini. In totale si osservano 3.072 unità per variante. Questa misura non ricostruisce quante unità abbiano superato la soglia immediatamente dopo il reset.",
              "", "| Variante | Unità finali sotto soglia storica | Reset totali | Cicli con reset | Reset per ciclo (min–max) |", "|---|---:|---:|---:|---:|"]
    diagnostic = load(folder/"hybrid_dormancy.json")
    for arm in ("wide_mixed","wide_targeted","wide_random"):
        cycles = [c for r in records[arm] for c in r["cycles"]]
        strict = sum(diagnostic[f"{s}-{i}/{arm}"] for s in SPLITS for i in init_seeds)
        resets = [c.get("reset",{}).get("recycled",0) for c in cycles]
        lines.append(f"| {names[arm]} | {strict} | {sum(resets)} | {sum(n>0 for n in resets)}/18 | {min(resets)}–{max(resets)} |")
    traced = load(folder/"hybrid_trace.json")
    units = [u for stage in traced for u in stage["units"]]
    if units:
        lines += ["", f"Tracciamento della prima prova mirata (816237, 51), riprodotta verificando le stesse accuratezze a ogni ciclo. Fra i {len(units)} eventi tracciati, {sum(u['after']>=.5 for u in units)} tornano almeno al 50% dell'attivazione media del blocco sullo stesso campione dopo i 96 passi di distillazione e {sum(u['outgoing_norm']>0 for u in units)} riacquistano pesi in uscita diversi da zero. Attivazione relativa media prima e dopo: {mean(u['before'] for u in units):.3f} e {mean(u['after'] for u in units):.3f}. La misura riguarda una sola prova e descrive l'attività, senza attribuire un miglioramento a una particolare unità."]
    lines += ["", "Ogni reset è un evento su un'unità in un ciclo. Una posizione può ricomparire in cicli successivi. I risultati riguardano tre ordini e partizioni già usati sul benchmark. Il modello ibrido distribuito comprende il riciclo mirato e proviene dalla prima prova (816237, 51), scelta per convenzione. Si carica con lo stesso codice del modello precedente, usando il nome `NeuroSleep_Ripasso_Sogni_Recupero.pt`.",
              "", "Riproduzione con `python -m experiments.dream100_hybrid` seguito da `python -m experiments.dream100_report`.", ""]
    return lines

def sequence_section(out):
    from experiments.dream100_sequence import ARMS, BASE, NEW, SEEDS as init_seeds, SPLITS
    folder = out / "sequence"
    if not folder.exists():
        return []
    runs = {arm:[load(folder / f"{s}-{i}" / (arm+".json")) for s in SPLITS for i in init_seeds]
            for arm in ARMS}
    labels = dict(wide_replay="Espanso con ripasso", wide_uniform="Espanso con esercizi casuali",
                  wide_dream="Espanso con sogni", fixed_dream="Piccolo con sogni")
    def trajectory(r):
        return [r["base"]] + [stage["final"] for stage in r["cycles"]]
    def final(r):
        return r["cycles"][-1]["final"]
    def forgetting(r):
        history = trajectory(r)
        return mean(max(stage[t] for stage in history[:-1] if t in stage) - history[-1][t]
                    for t in history[-2])
    lines = ["## Tre cicli consecutivi e cinque abilità", "",
             "La rete parte da minimo e massimo. Ogni ciclo introduce una regola e la rete del ciclo successivo riparte dai pesi dello studente consolidato. La metrica principale è l'accuratezza media sui cinque compiti alla fine del terzo ciclo. Tutti gli studenti hanno 108.800 parametri.",
             "", "| Metodo | Dopo 1 ciclo (3 abilità) | Dopo 2 cicli (4 abilità) | Dopo 3 cicli (5 abilità) | Calo sui quattro compiti precedenti |",
             "|---|---:|---:|---:|---:|"]
    for arm, records in runs.items():
        steps = [mean(mean(trajectory(r)[i].values()) for r in records) for i in (1,2,3)]
        values = " | ".join(f"{100*v:.2f}%" for v in steps)
        lines.append(f"| {labels[arm]} | {values} | {100*mean(map(forgetting,records)):.2f} punti |")
    lines += ["", "Il calo confronta l'accuratezza finale di ciascuna delle quattro abilità già acquisite prima dell'ultimo ciclo con il suo miglior risultato precedente, misurato alla base o alla fine di un ciclo. Un miglioramento rispetto al massimo precedente conta come calo negativo. Le prime tre colonne comprendono anche l'abilità appena introdotta e cambiano composizione tra cicli.",
              "", "| Metodo | Minimo | Massimo | Più vicino a 50 | Preferenza per il pari | Cifra delle unità maggiore |",
              "|---|---:|---:|---:|---:|---:|"]
    for arm, records in runs.items():
        cells = " | ".join(f"{100*mean(final(r)[t] for r in records):.2f}%" for t in BASE+NEW)
        lines.append(f"| {labels[arm]} | {cells} |")
    lines += ["", "| Abilità nel ciclo espanso con sogni | Alla prima acquisizione | Dopo tutti i cicli |",
              "|---|---:|---:|"]
    for task, name in zip(BASE+NEW,("Minimo","Massimo","Più vicino a 50","Preferenza per il pari","Cifra delle unità maggiore")):
        acquisition = [next(stage[task] for stage in trajectory(r) if task in stage) for r in runs["wide_dream"]]
        retained = mean(final(r)[task] for r in runs["wide_dream"])
        lines.append(f"| {name} | {100*mean(acquisition):.2f}% | {100*retained:.2f}% |")
    lines += ["", "La prima acquisizione è misurata al termine dell'addestramento iniziale per minimo e massimo, e subito dopo il primo consolidamento di ciascuna nuova regola per le altre abilità."]
    lines += ["", "| Espanso con sogni rispetto a | Differenza finale media | Min–max nelle 6 prove | Prove favorevoli |",
              "|---|---:|---:|---:|"]
    for arm in ("wide_replay","wide_uniform","fixed_dream"):
        ds = [100*(mean(final(a).values())-mean(final(b).values()))
              for a,b in zip(runs["wide_dream"],runs[arm])]
        lines.append(f"| {labels[arm]} | {mean(ds):+.2f} punti | {min(ds):+.2f} / {max(ds):+.2f} | {sum(d>0 for d in ds)}/6 |")
    gaps = [100*(mean(r["cycles"][-1]["final"].values())-mean(r["cycles"][-1]["sleep"].values()))
            for r in runs["wide_dream"]]
    lines += ["", f"Nel terzo ciclo con sogni, il passaggio dal teacher espanso post-sonno allo studente consolidato cambia la media delle cinque abilità di {mean(gaps):+.2f} punti. Le misure successive alla veglia e al sonno utilizzano sempre il modello di quella fase.",
              "", "| Ordine delle nuove abilità | Sogni meno ripasso | Sogni meno casuali | Espanso meno piccolo con sogni |",
              "|---|---:|---:|---:|"]
    task_names = dict(closest="Vicino a 50",even="Pari",units="Unità")
    for split in SPLITS:
        entries = {arm:[r for r in rs if r["split"]==split] for arm,rs in runs.items()}
        order = " → ".join(task_names[t] for t in entries["wide_dream"][0]["order"])
        score = {arm:100*mean(mean(final(r).values()) for r in rs) for arm,rs in entries.items()}
        cells = " | ".join(f"{score['wide_dream']-score[arm]:+.2f}" for arm in ("wide_replay","wide_uniform","fixed_dream"))
        lines.append(f"| {order} | {cells} |")
    lines += ["", "### Protocollo e riproduzione", "",
              "- Tre partizioni delle coppie (816237–816239) e due inizializzazioni (51 e 52). Si ruota l'ordine delle tre nuove abilità tra partizioni. Ogni abilità occupa ciascuna posizione in due prove. Per ciascuna prova i quattro metodi condividono base, sequenza dei dati reali e casi di test. Ogni partizione contiene 1.010 coppie non ordinate di test riservate per tutte le abilità. Si valutano entrambi gli ordini salvo in caso di operandi uguali. L'effetto dell'ordine e quello della partizione variano insieme.",
              "- Si sceglie sempre uno dei due operandi tra 0 e 99. Per la regola del pari si preferisce il pari se uno solo dei due lo è. Per la regola delle unità si confrontano i resti modulo 10. Per ciascuna delle tre regole si sceglie il numero minore in caso di parità.",
              "- La base riceve 1.680 aggiornamenti. Ogni ciclo comprende 384 passi sul nuovo compito, quattro turni di sonno da 96 passi e 96 passi di distillazione. Il modello espanso passa a 158.336 parametri prima della veglia e torna a 108.800 a ogni ciclo. Il piccolo usa lo stesso calendario e riceve autodistillazione a larghezza fissa. Il confronto pareggia i passi di ottimizzazione. Il costo per passo e per generare gli esercizi può variare.",
              "- Le strategie sintetiche producono e risolvono 192 esercizi nuovi per turno. Un oracolo accetta solo risposte corrette. Ciascun ciclo accumula 768 coppie distinte per il compito corrente, per un totale di 2.304 esperienze compito–coppia nei tre cicli. Una coppia può ricomparire con una regola diversa. Per il controllo casuale cambiano solo le proposte degli operandi. Il ripasso usa 192 esempi reali della veglia. In sonno e distillazione, metà dei passi usa la memoria vecchia, un quarto il ripasso reale del nuovo compito e un quarto la sorgente assegnata.",
              "- La memoria episodica conserva 512 esempi reali già incontrati, ripartiti fra le abilità. I sogni di un ciclo agiscono sui pesi e la loro banca viene scartata al ciclo successivo. Il benchmark usa una sola famiglia di regole aritmetiche.",
              "", "Per riprodurre il training eseguire `python -m experiments.dream100_sequence`, poi `python -m experiments.dream100_report`. La cartella `runs/dream100/sequence` contiene pesi finali, identificatori dei compiti e accuratezze dopo veglia, sonno e consolidamento per ogni ciclo e prova.",
              "", "Il modello distribuito è lo studente compresso del ciclo con sogni della prima partizione e prima inizializzazione (816237, 51), scelto per convenzione. Le tabelle riportano la media di tutte le prove. Il modello accetta coppie di interi in un tensore PyTorch int64 di forma (N, 2) e il nome della regola tra `min`, `max`, `closest`, `even` e `units`.",
              "", "```python", "import torch", 'modello = torch.jit.load("NeuroSleep_Cinque_Abilita.pt").eval()', 'risposte = modello("even", torch.tensor([[13, 24], [8, 7]]))', "```", ""]
    return lines

def long_section(out):
    from experiments.dream100_long import BASE_STEPS, ROUNDS, SEEDS as init_seeds, SPLITS, WAKE_STEPS
    folder = out / "long"
    if not folder.exists():
        return []
    runs = [load(folder / f"{s}-{i}.json") for s in SPLITS for i in init_seeds]
    labels = {"wide_dream": "Sogni", "wide_uniform": "Casuali verificati",
              "wide_replay": "Ripasso", "fixed_dream": "Piccolo con sogni"}
    def values(base, rounds, arm, metric="macro"):
        return [r["training"][str(base)]["arms"][arm]["rounds"][str(rounds)]["final"][metric] for r in runs]

    lines = ["## Addestramento prolungato e quattro turni di sonno", "",
             "Tre nuove partizioni (816234–816236) e due inizializzazioni (49 e 50) per partizione. In ogni prova la base lunga prosegue dalla stessa traiettoria della base breve. Gli studenti finali hanno tutti 108.800 parametri.",
             "", "| Passi base / veglia | Turni di sonno | Sogni | Casuali verificati | Ripasso | Sogni meno casuali | Prove a favore dei sogni |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    contrasts = {}
    for base, wake in zip(BASE_STEPS, WAKE_STEPS):
        for n in (1, ROUNDS):
            dream, uniform, replay = [values(base, n, arm) for arm in ("wide_dream", "wide_uniform", "wide_replay")]
            diff = [100*(d-u) for d, u in zip(dream, uniform)]
            contrasts[base, n] = diff
            cells = " | ".join(f"{100*mean(v):.2f}%" for v in (dream, uniform, replay))
            lines.append(f"| {base} / {wake} | {n} | {cells} | {mean(diff):+.2f} punti | {sum(d > 0 for d in diff)}/6 |")
    lines += ["", "Le tre percentuali sono accuratezze medie su minimo, massimo e operando più vicino a 50, con lo stesso peso per ogni compito. Le differenze sono calcolate prima dell'arrotondamento.",
              "", "| Addestramento lungo e quattro turni | Vecchi compiti | Vicino a 50 | Media dei tre |",
              "|---|---:|---:|---:|"]
    base = BASE_STEPS[-1]
    for arm, label in labels.items():
        old = mean(values(base, ROUNDS, arm, "min") + values(base, ROUNDS, arm, "max"))
        new = mean(values(base, ROUNDS, arm, "closest"))
        macro = mean(values(base, ROUNDS, arm))
        lines.append(f"| {label} | {100*old:.2f}% | {100*new:.2f}% | {100*macro:.2f}% |")
    short, long = BASE_STEPS
    def stage_old(base):
        return 50*mean(r["training"][str(base)]["base"]["min"] + r["training"][str(base)]["base"]["max"] for r in runs)
    def awake_new(base):
        return 100*mean(r["training"][str(base)]["wide_awake"]["closest"] for r in runs)
    change = mean(contrasts[long, ROUNDS]) - mean(contrasts[long, 1])
    full = contrasts[long, ROUNDS]
    by_split = [mean(d for d, r in zip(full, runs) if r["split"] == s) for s in SPLITS]
    lines += ["", f"Prima della veglia, l'accuratezza media su minimo e massimo passa da {stage_old(short):.2f}% a {stage_old(long):.2f}% con l'addestramento prolungato. Subito dopo la veglia, il modello espanso raggiunge {awake_new(short):.2f}% e {awake_new(long):.2f}% sul nuovo compito, rispettivamente.",
              "", f"Con la preparazione lunga, passare da uno a quattro turni cambia il margine dei sogni sui casuali di {change:+.2f} punti. Dopo quattro turni i margini sulle tre partizioni sono " + ", ".join(f"{v:+.2f}" for v in by_split) + " punti. Le due inizializzazioni di ogni partizione condividono i casi di test.",
              "", "Ogni turno aggiunge 96 aggiornamenti di sonno. Nei due bracci sintetici il modello corrente deve proporre e risolvere 192 nuove coppie per turno. Un verificatore aritmetico accetta solo risposte esatte e ogni coppia può essere accettata una volta per prova e strategia, anche se proposta in ordine inverso. Le banche si accumulano fino a 768 coppie uniche. Il controllo casuale estrae gli operandi uniformemente e usa lo stesso modello per rispondere. Il ripasso dispone di 192 esercizi reali di veglia.",
              "", "Tutti i bracci espansi usano lo stesso numero di passi per condizione e la stessa compressione finale di 96 passi. Il piccolo con sogni riceve gli stessi passi e la stessa autodistillazione a larghezza fissa. Il tempo di generazione può differire. Le misure dopo uno e dopo quattro turni sono due copie della stessa traiettoria. L'addestramento iniziale e la veglia aumentano insieme, così come il numero di esercizi sintetici e i passi di sonno. La prova misura il loro effetto combinato su una sola abilità nuova.",
              "", "Riproduzione con `python -m experiments.dream100_long` e `python -m experiments.dream100_report`. I sei file in `runs/dream100/long` contengono le misure della base, della veglia, del modello prima della compressione e degli studenti finali.", ""]
    return lines

def budget_section(out):
    from experiments.dream100_budget import SEEDS as init_seeds, SPLITS
    folder = out / "budget"
    if not folder.exists():
        return []
    runs = [load(folder / f"{s}-{i}.json") for s in SPLITS for i in init_seeds]
    labels = {
        "cycle_replay": "Ciclo espanso con ripasso",
        "cycle_uniform": "Ciclo espanso con esercizi casuali verificati",
        "cycle_dream": "Ciclo espanso con sogni propri",
        "small_replay": "Piccolo con ripasso",
        "small_shared": "Piccolo con gli stessi sogni del ciclo espanso",
        "small_dream": "Piccolo con sogni propri",
    }
    lines = ["## Verifica su nuove partizioni e a tempo comparabile", "",
             "Tre nuove partizioni delle 5.050 coppie, ciascuna con due inizializzazioni (47 e 48). In ognuna delle sei prove le strategie partono dalla stessa base riaddestrata. Il test contiene 1.010 coppie non ordinate per partizione, valutate nei due ordini quando gli operandi differiscono. Le partizioni possono avere coppie in comune fra prove. I risultati riguardano un solo ciclo di apprendimento.",
             "", "| Strategia | Min/max | Vicino a 50 | Media dei tre | Passi medi | Secondi medi |",
             "|---|---:|---:|---:|---:|---:|"]
    for arm, label in labels.items():
        results = [r["arms"][arm] for r in runs]
        old = mean((v["audit"]["min"] + v["audit"]["max"]) / 2 for v in results)
        new = mean(v["audit"]["closest"] for v in results)
        macro = mean(v["macro"] for v in results)
        steps = mean(v["steps"] for v in results)
        seconds = mean(v["seconds"] for v in results)
        lines.append(f"| {label} | {100*old:.2f}% | {100*new:.2f}% | {100*macro:.2f}% | {steps:.1f} | {seconds:.2f} |")
    def dream_effect(task):
        return 100 * mean(r["arms"]["cycle_dream"]["audit"][task] - r["arms"]["cycle_replay"]["audit"][task] for r in runs)
    lines += ["", f"Sostituire il ripasso con i sogni nel ciclo espanso cambia l'accuratezza di {dream_effect('closest'):+.2f} punti sul nuovo compito e di {mean(dream_effect(t) for t in ('min', 'max')):+.2f} punti sui due vecchi. Il confronto con le coppie casuali verificate misura quanto aggiunge la scelta degli operandi da parte del modello.",
              "", "Differenze appaiate in punti percentuali sulla media dei tre compiti. Ogni colonna di partizione riporta la media delle due inizializzazioni.",
              "", "| Confronto | 816231 | 816232 | 816233 | Media | Prove a favore |",
              "|---|---:|---:|---:|---:|---:|"]
    comparisons = [
        ("cycle_dream", "cycle_replay", "Ciclo con sogni meno ciclo con ripasso"),
        ("cycle_dream", "cycle_uniform", "Ciclo con sogni meno ciclo con esercizi casuali"),
        ("cycle_dream", "small_shared", "Ciclo meno piccolo con gli stessi sogni"),
        ("cycle_dream", "small_dream", "Ciclo meno piccolo con sogni propri"),
        ("small_dream", "small_replay", "Piccolo con sogni propri meno piccolo con ripasso"),
        ("cycle_dream", "small_shared_288", "Ciclo meno piccolo con gli stessi sogni, entrambi a 288 passi"),
    ]
    for left, right, label in comparisons:
        diff = [100 * (r["arms"][left]["macro"] - r["arms"][right]["macro"]) for r in runs]
        by_split = [mean(d for r, d in zip(runs, diff) if r["split"] == s) for s in SPLITS]
        values = " | ".join(f"{v:+.2f}" for v in [*by_split, mean(diff)])
        lines.append(f"| {label} | {values} | {sum(v > 0 for v in diff)}/{len(diff)} |")
    deviations = [100 * (r["arms"][arm]["seconds"] / r["arms"]["cycle_dream"]["seconds"] - 1)
                  for r in runs for arm in ("small_replay", "small_shared", "small_dream")]
    lines += ["", "Il ciclo completo passa da 108.800 a 158.336 parametri e torna a 108.800. I tre cicli espansi ricevono 288 aggiornamenti. I piccoli mantengono 108.800 parametri e usano la normale perdita supervisionata. Condividono i batch di veglia e gli stessi esempi reali di memoria. Il piccolo con sogni condivisi riceve anche gli stessi 192 esercizi sintetici e gli stessi indici di campionamento fino al passo 288. Il piccolo autonomo genera e verifica 192 esercizi propri.",
              "", f"Il riferimento temporale di ogni prova è la durata del ciclo espanso con sogni sulla stessa CPU, con due thread. Include generazione, verifica, insegnante e compressione. Sono esclusi la preparazione comune e il test. Il piccolo può usare il tempo residuo per altri aggiornamenti in gruppi di quattro. Lo scarto osservato rispetto al riferimento va da {min(deviations):+.2f}% a {max(deviations):+.2f}%. Questi tempi dipendono dalla macchina.",
              "", "Al controllo con banca condivisa è addebitato il tempo di generazione e verifica del modello grande già addestrato. Il costo per ottenere quel proponente rimane esterno al controllo. Il piccolo con sogni propri fornisce il confronto operativo autonomo. L'espansione e la distillazione cambiano insieme nel confronto con i piccoli.",
              "", "Per riprodurre questa estensione eseguire `python -m experiments.dream100_budget` dalla cartella del progetto, poi `python -m experiments.dream100_report`. Le sei misurazioni appaiate sono in `runs/dream100/budget`.", ""]
    return lines

def report(out):
    rows=load(out/"results.json")
    rewards=load(out/"reward.json")
    controls=load(out/"controls.json")
    groups=split()
    novel=set(groups["novel"])
    assert len(rows)==45 and len(rewards)==10 and len(controls)==20
    all_rows={}
    total=0
    for r in rows+rewards+controls:
        assert set(r["audit"])=={"min","max","closest"}
        key=(r["seed"],r["id"])
        assert key not in all_rows
        all_rows[key]=r
        r["old"]=mean([r["audit"]["min"],r["audit"]["max"]])
        r["new"]=r["audit"]["closest"]
        r["score"]=mean(r["audit"].values())
        if r in rows:
            assert r["final_count"]==108800
            if r["source"]=="replay": continue
            samples=load(out/str(r["seed"])/(r["id"]+"-examples.json"))
            assert r["proposal_counts"]["accepted"]==SIZE
        elif r in rewards:
            samples=r["examples"]
            assert r["wake_dev"]==all_rows[r["seed"],"before-dream"]["wake_dev"]
        else:
            continue
        keys=set()
        for sample in samples:
            a,b=sample[:2]
            k=tuple(sorted((a,b)))
            assert k in novel and k not in keys
            keys.add(k)
            if len(sample)==3:
                assert sample[2]==min((a,b),key=lambda x:(abs(x-50),x))
        assert len(keys)==SIZE
        total+=len(keys)
    assert total==7680
    ids=["base","new_only","mixed_real","mixed_real_extra"]+[s+"-"+d for s in WIDTHS for d in SOURCES]+["rl","shuffled"]
    def group(i): return [all_rows[s,i] for s in SEEDS]
    def metric(i,k): return 100*mean(r[k] for r in group(i))
    names=dict(base="Base prima della veglia", new_only="Solo nuovo compito", mixed_real="Training misto su dati reali",
               mixed_real_extra="Training misto, 384 aggiornamenti",rl="Espansione prima · sogni con ricompensa",shuffled="Espansione prima · ricompensa riassegnata")
    for s,label in zip(WIDTHS,("Larghezza fissa","Espansione prima della veglia","Espansione dopo la veglia")):
        for d,ds in zip(SOURCES,("ripasso","coppie casuali verificate","sogni del modello")):
            names[s+"-"+d]=label+" · "+ds
    lines=["# NeuroSleep – sogni verificati e compressione", "",
           "Cinque semi appaiati (42–46), una nuova partizione delle coppie e una sola generazione. Tutte le valutazioni finali usano studenti da 108.800 parametri.",
           "", "## Domanda e fonte", "",
           "Quanto guadagna lo studente piccolo quando un modello temporaneamente più ampio inventa esercizi da cui imparare? Riferimento: Behrouz, Hashemi e Mirrokni, *Language Models Need Sleep: Learning to Self-Modify and Consolidate Memories* (arXiv:2606.03979). Il paper usa knowledge seeding e curriculum sintetico con RL. Il pilota usa un Transformer denso, un verificatore aritmetico e distillazione discendente per rientrare nel budget di NeuroSleep.",
           "", "## Accuratezza finale di test", "", "| Condizione | Min/max | Vicino a 50 | Media dei tre |", "|---|---:|---:|---:|"]
    for i in ids:
        lines.append("| "+names[i]+" | "+" | ".join(f"{metric(i,k):.2f}%" for k in ("old","new","score"))+" |")
    lines+=["","Min/max è la media delle prime due abilità. La metrica primaria attribuisce lo stesso peso a ognuno dei tre compiti.", "",
            "## Differenze appaiate", "", "| Confronto | Δ medio sui tre (punti) | Δ minimo–massimo sui semi | Semi favorevoli |","|---|---:|---:|---:|"]
    for a,b in (("before-dream","before-replay"),("before-dream","before-uniform"),("before-dream","fixed-dream"),
                ("before-dream","after-dream"),("before-dream","fixed-replay"),("before-dream","mixed_real"),
                ("fixed-dream","fixed-replay"),("rl","shuffled"),("rl","before-dream")):
        vals=[100*(r["score"]-q["score"]) for r,q in zip(group(a),group(b))]
        lines.append(f"| {names[a]} rispetto a {names[b]} | {mean(vals):+.2f} | {min(vals):+.2f} / {max(vals):+.2f} | {sum(v>0 for v in vals)}/5 |")
    lines+=["","## Decisione sul candidato", "",
            "Il confronto principale per l'effetto dei sogni è espansione prima della veglia con sogni contro lo stesso ciclo con ripasso. Il confronto con problemi casuali isola il beneficio della scelta degli operandi da parte della rete. Le differenze sono descrittive su uno split condiviso. Non è stata effettuata promozione automatica in base al test.", "",
            "## Metodo", "",
            "- 5.050 coppie non ordinate: 2.100 disponibili come dati reali, 1.400 riservate esclusivamente alle nuove esperienze, 540 di sviluppo e 1.010 per l'audit. Le due permutazioni restano nello stesso insieme. Le cinque basi sono riaddestrate da zero per escludere l'esposizione ai futuri sogni o all'audit da checkpoint precedenti.",
            "- Base allenata su minimo e massimo per 420 aggiornamenti. Il nuovo compito richiede l'operando più vicino a 50; in caso di parità si sceglie il numero minore. Ogni intero è un token. Veglia, sonno e compressione durano 96 aggiornamenti ciascuno, con 64 esempi per aggiornamento. La veglia usa solo il nuovo compito.",
            "- Espansione degli MLP da 256 a 448 unità: entrate nuove inizializzate e colonne in uscita azzerate. Il modello ampliato contiene "+str(group("before-dream")[0]["teacher_count"])+" parametri. Per comprimere, si conservano le unità originarie in una copia e si distilla dal teacher congelato dopo il sonno. A larghezza fissa si esegue lo stesso budget di autodistillazione.",
            "- Nel sonno, metà dei batch è ripasso dei due vecchi compiti con teacher iniziale, un quarto contiene esercizi reali della veglia e un quarto usa la sorgente in esame. La compressione usa le stesse proporzioni con il teacher post-sonno. Il ripasso campiona da 192 coppie già viste. Ogni banca nuova contiene 192 coppie diverse e disgiunte dai dati reali e di audit.",
            "- Per sognare, il modello post-veglia campiona il primo numero dai propri logits dato il marcatore del compito, poi il secondo condizionando anche sul primo. Si ammettono solo token numerici, standardizzando i logits. Il modello predice la risposta; il programma scarta errori, duplicati e coppie fuori dal dominio riservato. Il controllo casuale usa la stessa previsione e verifica, con operandi proposti uniformemente. Il formato e il tipo di esercizio sono assegnati.",
            "- Il controllo misto esterno può campionare da tutto il training reale. I primi due controlli esterni usano 288 aggiornamenti e il controllo aggiuntivo ne usa 384. La parità di passi dello studente non pareggia FLOP, generazione e aggiornamenti virtuali. I nuovi dati provengono tutti dalle stesse regole aritmetiche.",
            "- Variante RL: copia del modello post-veglia come proponente. Per 12 round, quattro gruppi da otto nuove coppie verificate sono valutati tramite la riduzione della loss su 128 esempi reali a seguito di un passo SGD virtuale. REINFORCE adatta il proponente con ricompense centrate. Il controllo ruota le ricompense fra gruppi con lo stesso costo. La banca finale è ricampionata, verificata dal solver congelato e deduplicata; i due bracci RL usano lo stesso campionatore. Il confronto RL con il generatore congelato ha costi e dettaglio di campionamento diversi. Il test non fornisce ricompense.",
            "", "## Prima e dopo la compressione", "", "Accuratezza media dei tre compiti in sviluppo. Questi valori consentono il confronto fra fasi sulla stessa partizione.", "",
            "| Ciclo con espansione prima | Dopo veglia | Dopo sonno | Studente finale |","|---|---:|---:|---:|"]
    for i in ("before-replay","before-uniform","before-dream"):
        lines.append("| "+names[i]+" | "+" | ".join(f"{100*mean(mean(r[k].values()) for r in group(i)):.2f}%" for k in ("wake_dev","sleep_dev","final_dev"))+" |")
    lines+=["","## Risultati per seme", "", "| Seme | Replay espanso | Casuale espanso | Sogni espansi | RL | RL controllo |", "|---|---:|---:|---:|---:|"]
    for s in SEEDS:
        lines.append(f"| {s} | "+" | ".join(f"{100*all_rows[s,i]['score']:.2f}%" for i in ("before-replay","before-uniform","before-dream","rl","shuffled"))+" |")
    lines+=["","## Generazione e controllo", "",
            "| Ciclo espanso | Proposte esaminate | Fuori dalla riserva | Duplicati già accettati | Risposte errate | Accettate |",
            "|---|---:|---:|---:|---:|---:|"]
    for i in ("before-uniform","before-dream"):
        counts=[sum(r["proposal_counts"][k] for r in group(i)) for k in ("generated","outside_pool","duplicate","wrong","accepted")]
        lines.append("| "+names[i]+" | "+" | ".join(map(str,counts))+" |")
    lines+=["","Le banche sono deduplicate al livello di coppia non ordinata entro ogni prova. Una coppia può ricomparire in strategie o semi diversi.",
            "", "## Fonti e riproduzione","",
            "- [Paper originale su arXiv](https://arxiv.org/abs/2606.03979)",
            "- [Descrizione di Google Research](https://research.google/blog/the-sleep-framework-a-new-way-for-llms-to-retain-knowledge-in-continual-learning/)",
            "- Specifiche del progetto: NeuroSleep_Specifiche_Complete.md, versione 1.0.",
            "", "Dalla cartella del progetto eseguire `python -m experiments.dream100`, `python -m experiments.dream100_controls` e `python -m experiments.dream100_reward`, poi `python -m experiments.dream100_report`. Il percorso predefinito di una nuova esecuzione deve essere libero. I file results.json, controls.json e reward.json conservano risultati individuali, fasi intermedie e ricompense. Le banche di esercizi sono conservate per seme."]
    extra = budget_section(out)
    if extra:
        lines[2:2] = extra + ["## Esperimento iniziale", ""]
    lines[2:2] = long_section(out)
    lines[2:2] = sequence_section(out)
    lines[2:2] = hybrid_section(out)
    (out/"NeuroSleep_Sogni_Verificati.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("\n".join(lines[:40]))
    print("Verified unique, allowed, correctly labelled examples per bank:",total)

if __name__=="__main__":
    report(Path("runs/dream100"))
