"""Optional plot of the five seed-level paired differences."""
import csv
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out=Path(sys.argv[1]) if len(sys.argv)>1 else Path("runs/plasticity100")
with (out/"paired_seeds.csv").open(encoding="utf-8-sig") as f:
    rows=list(csv.DictReader(f))
pairs=[("kd","replay","Distillazione vs solo ripasso"),
       ("target5","kd","Riciclo mirato 5% vs nessun reset"),
       ("target5","random5","Riciclo mirato vs casuale (5%)"),
       ("evolve","target5","Evoluzione vs strategia fissa"),
       ("evolve","random_search","Geni ereditari vs ricerca casuale"),
       ("grow150","compress1","MLP espanso vs larghezza fissa")]
fig,axes=plt.subplots(1,2,figsize=(12,5.3),sharey=True)
for ax,(metric,title) in zip(axes,[("old","Minimo e massimo dopo tre nuovi compiti"),("all_five","Media finale dei cinque compiti")]):
    for j,(a,c,label) in enumerate(pairs):
        v=[100*float(r[metric]) for r in rows if r["arm"]==a and r["control"]==c]
        ax.scatter(v,[j+(i-2)*.055 for i in range(len(v))],color="#368793",s=25,zorder=3)
        ax.scatter(sum(v)/len(v),j,marker="D",s=48,color="#193c61",zorder=4)
    ax.axvline(0,color="#686868",lw=1)
    ax.set_title(title,fontsize=10)
    ax.grid(axis="x",color="#dddddd",lw=.6)
    ax.set_xlabel("Differenza di accuratezza (punti percentuali)")
axes[0].set_yticks(range(len(pairs)),[p[2] for p in pairs])
axes[0].invert_yaxis()
fig.suptitle("Confronti appaiati per seme",fontsize=15)
fig.text(.5,.012,"Ogni punto rappresenta un seme, mediato sui due ordini. Il rombo indica la media dei cinque semi.",ha="center",fontsize=9)
fig.tight_layout(rect=(0,.055,1,.94))
fig.savefig(out/"confronti.png",dpi=160,bbox_inches="tight")
