"""Ordinary continued training controls, using only real examples and the same base weights."""
import copy
import json
import time
from pathlib import Path
import torch
from experiments.dream100 import SEEDS, TASKS, BATCH, batched, checkpoint, restore, rows, split, measure, update, opt, mean

def run():
    torch.set_num_threads(2)
    out=Path("runs/dream100")
    groups=split()
    real=rows(groups["real"])
    audit=rows(groups["audit"])
    controls=[]
    for seed in SEEDS:
        basefile=out/str(seed)/"base.pt"
        # Main experiment commits this small checkpoint early in each seed.
        for _ in range(600):
            if basefile.exists() and basefile.stat().st_size>440000:
                break
            time.sleep(1)
        original=restore(basefile,"cpu")
        controls.append(dict(seed=seed,id="base",audit=measure(original,audit)))
        for arm in ("new_only","mixed_real","mixed_real_extra"):
            m=copy.deepcopy(original)
            start=time.perf_counter()
            # All comparators share the 96-step wake batch sequence used by fixed-width arms.
            batched(m,real,96,seed+300,("closest",))
            repetitions=144 if arm=="mixed_real_extra" else 96
            for k in range(2):
                optimizer=opt(m)
                g=torch.Generator().manual_seed(seed+500+k*100)
                for i in range(repetitions):
                    t=TASKS[i%4] if arm!="new_only" and i%4<2 else "closest"
                    x,y=real[t]
                    ix=torch.randint(len(y),(BATCH,),generator=g)
                    update(m,optimizer,x[ix],y[ix])
            controls.append(dict(seed=seed,id=arm,steps=96+2*repetitions,audit=measure(m,audit),seconds=time.perf_counter()-start))
    (out/"controls.json").write_text(json.dumps(controls,indent=2))

if __name__=="__main__":
    run()
