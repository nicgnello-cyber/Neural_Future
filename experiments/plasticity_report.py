"""Validate and summarize a completed NeuroSleep battery by matched seed and order."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from experiments.plasticity100 import ARMS, ORDERS, SEEDS
from experiments.minmax100 import split_pairs

NAMES = dict(sequential="Solo nuovo compito", replay="Ripasso", kd="Ripasso + distillazione",
             strict="Soglia di inattività 0,025", target1="Riciclo mirato 1%", target5="Riciclo mirato 5%",
             random5="Riciclo casuale 5%", target10="Riciclo mirato 10%", random_search="Ricerca casuale",
             evolve="Selezione ereditaria", compress1="Distillazione a larghezza fissa",
             grow150="Espansione MLP ×1,5 e compressione")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarize(path):
    rows = [json.loads(line) for line in (path/"trajectories.jsonl").read_text().splitlines()]
    indexed = {(r["seed"],tuple(r["order"]),r["arm"]): r for r in rows}
    assert len(indexed)==len(rows)==len(SEEDS)*len(ORDERS)*len(ARMS)
    assert set(indexed)=={(s,o,a) for s in SEEDS for o in ORDERS for a in ARMS}
    detailed=[]
    for r in rows:
        assert len(r["history"])==3
        for i,h in enumerate(r["history"]):
            assert len(h["blocks"])==4 and len(h["validation_curve"])==3 and h["task"]==r["order"][i]
            v=h["test"]
            detailed.append(dict(seed=r["seed"], first=r["order"][0], arm=r["arm"], stage=i+1, task=h["task"],
                                 test_min=v["min"],test_max=v["max"],test_new=v[h["task"]],
                                 test_seen=mean(v.values()), val_start=h["validation_curve"][0],
                                 val_half=h["validation_curve"][1], val_end=h["validation_curve"][2],
                                 gain_auc=h["acquisition_auc"]-h["validation_curve"][0],
                                 reset=sum(b["reset"] for b in h["blocks"])))
    write_csv(path/"stages.csv",detailed)
    scores=[]
    keys=("min","max","closest","far","distance")
    for a in ARMS:
        matched=[r for r in rows if r["arm"]==a]
        values={t:mean(r["history"][-1]["test"][t] for r in matched) for t in keys}
        vals=[st for st in detailed if st["arm"]==a]
        scores.append(dict(arm=a,**values,old=mean([values["min"],values["max"]]),all_five=mean(values.values()),
                           gain_auc=mean(st["gain_auc"] for st in vals), resets_per_stage=mean(st["reset"] for st in vals),
                           accepted=sum(b.get("winner") is not None for r in matched for st in r["history"] for b in st["blocks"]),
                           seconds=sum(r["seconds"] for r in matched)))
    write_csv(path/"strategies.csv",scores)
    pairs=[("replay","sequential"),("kd","replay"),("strict","kd"),("target1","kd"),("target5","kd"),
           ("target10","kd"),("target5","random5"),("evolve","target5"),("evolve","random_search"),
           ("grow150","compress1")]
    contrasts=[]
    for arm,control in pairs:
        for seed in SEEDS:
            diffs=[]
            for order in ORDERS:
                a=indexed[seed,order,arm]["history"]
                c=indexed[seed,order,control]["history"]
                diffs.append(dict(old=mean(a[-1]["test"][t]-c[-1]["test"][t] for t in ("min","max")),
                                  all_five=mean(a[-1]["test"][t]-c[-1]["test"][t] for t in keys),
                                  gain_auc=mean((x["acquisition_auc"]-x["validation_curve"][0])-
                                                (y["acquisition_auc"]-y["validation_curve"][0]) for x,y in zip(a,c))))
            contrasts.append(dict(arm=arm,control=control,seed=seed,**{k:mean(d[k] for d in diffs) for k in diffs[0]}))
    write_csv(path/"paired_seeds.csv",contrasts)
    imm=json.loads((path/"immediate.json").read_text())
    assert len(imm)==50
    immediate={}
    for a in ("strict","target1","target5","random5","target10"):
        rs=[r for r in imm if r["mode"]==a]
        immediate[a]=dict(neurons=mean(r["reset"] for r in rs),delta=mean(mean(r["after"][t]-r["before"][t]
                                                                               for t in ("min","max")) for r in rs))
    groups=split_pairs()
    def labels(pairs, name):
        ordered = pairs+[(b,a) for a,b in pairs if a!=b]
        return [int(abs(a-b)>=25) if name=="far" else abs(a-b) for a,b in ordered]
    majority={}
    for task in ("far","distance"):
        pred=Counter(labels(groups["train"],task)).most_common(1)[0][0]
        y=labels(groups["test"],task)
        majority[task]=dict(constant=pred,accuracy=y.count(pred)/len(y))
    (path/"diagnostics.json").write_text(json.dumps(dict(immediate=immediate,majority=majority),indent=2))
    hdr=["# Risultati NeuroSleep", "", "Medie finali su cinque semi e due ordini degli stessi compiti. Accuratezza in percentuale.", "",
         "| Strategia | Minimo | Massimo | Vicino a 50 | Distanza ≥25 | Distanza esatta | Media dei cinque |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for r in scores:
        hdr.append("| "+NAMES[r["arm"]]+" | "+" | ".join(f"{100*r[k]:.2f}" for k in (*keys,"all_five"))+" |")
    hdr += ["","## Confronti appaiati","","Differenze medie in punti percentuali. Ogni seme pesa ugualmente dopo la media sui due ordini. L'area di apprendimento usa il guadagno di accuratezza di validazione sul nuovo compito a 0, 48 e 96 aggiornamenti.",
            "", "| Strategia rispetto al controllo | Min/max finali | Media dei cinque | Area del guadagno | Semi con vantaggio sui cinque |",
            "|---|---:|---:|---:|---:|"]
    for a,c in pairs:
        rs=[r for r in contrasts if r["arm"]==a and r["control"]==c]
        hdr.append("| "+NAMES[a]+" rispetto a "+NAMES[c]+" | "+
                   " | ".join(f"{100*mean(r[k] for r in rs):+.2f}" for k in ("old","all_five","gain_auc"))+
                   f" | {sum(r['all_five']>0 for r in rs)}/5 |")
    hdr+=["","## Reset prima del training","","Variazione immediata dell'accuratezza media di validazione su minimo e massimo, dopo un solo intervento sui checkpoint iniziali.", "",
          "| Metodo | Unità resettate su 512 | Variazione (punti) |","|---|---:|---:|"]
    for a,v in immediate.items():
        hdr.append(f"| {NAMES[a]} | {v['neurons']:.1f} | {100*v['delta']:+.2f} |")
    hdr+=["","## Riferimenti per i nuovi compiti",""]
    for name,v in majority.items():
        hdr.append(f"- {name}: predire sempre {v['constant']}, valore più frequente nel training, dà {100*v['accuracy']:.2f}% sul test.")
    single=json.loads((path/"single_tasks.json").read_text())
    assert len(single)==15
    hdr+=["","## Controlli sul singolo compito","",
          "Partenza dagli stessi pesi min/max. Accuratezze di validazione a budget crescenti e accuratezza di test dopo 576 aggiornamenti. Un training separato per ogni compito e seme.",
          "", "| Compito | Val 0 | Val 48 | Val 96 | Val 288 | Val 576 | Test 576 |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for task in ("closest","far","distance"):
        rs=[r for r in single if r["task"]==task]
        values=[mean(r["curve"][i]["validation"] for r in rs) for i in range(5)]
        values.append(mean(r["test"][task] for r in rs))
        hdr.append("| "+task+" | "+" | ".join(f"{100*x:.2f}" for x in values)+" |")
    initial=json.loads(Path("runs/minmax100/results.json").read_text())
    baseline={r["seed"]:r["distill"] for r in initial["by_seed"]}
    forgetting=[]
    for r in rows:
        observed=dict(baseline[r["seed"]])
        for stage, h in enumerate(r["history"], 1):
            for t,s in observed.items():
                forgetting.append(dict(seed=r["seed"],first=r["order"][0],arm=r["arm"],stage=stage,
                                       task=t,previous_peak=s,current=h["test"][t],drop_from_peak=s-h["test"][t]))
            for t,s in h["test"].items():
                observed[t]=max(observed.get(t,s),s)
    write_csv(path/"forgetting.csv",forgetting)
    hdr+=["", "Il riferimento iniziale sul test è "+", ".join(
        f"{t} {100*mean(baseline[s][t] for s in SEEDS):.2f}%" for t in ("min","max"))+
        ". In forgetting.csv la perdita viene calcolata rispetto al massimo misurato prima della fase, per ogni seme e compito già appreso."]
    (path/"Risultati.md").write_text("\n".join(hdr)+"\n",encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("runs/plasticity100"))
    summarize(p.parse_args().output)
