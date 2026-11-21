"""Single-task learning curves from the same min/max base, with no replay."""
import json
from pathlib import Path

import torch
from experiments.minmax100 import SEEDS, measure, restore, split_pairs, update
from experiments.plasticity100 import BATCH, ROOT, dataset


def run(out):
    torch.set_num_threads(2)
    groups = split_pairs()
    train, val, test = [dataset(groups[k]) for k in ("train","val","test")]
    rows = []
    for seed in SEEDS:
        for task in ("closest","far","distance"):
            model=restore(ROOT/str(seed)/"distill.pt","cpu")
            opt=torch.optim.AdamW(model.parameters(),lr=0.001)
            rng=torch.Generator().manual_seed(900000+seed)
            curve=[]
            for step in range(577):
                if step in (0,48,96,288,576):
                    acc=measure(model,{task:val[task]})[task]
                    curve.append(dict(step=step,validation=acc))
                if step<576:
                    idx=torch.randint(len(train[task][1]),(BATCH,),generator=rng)
                    update(model,opt,train[task],idx)
            scores=measure(model,{t:test[t] for t in ("min","max",task)})
            rows.append(dict(seed=seed,task=task,curve=curve,test=scores))
        print(f"Single-task checks finished for seed {seed}",flush=True)
    (out/"single_tasks.json").write_text(json.dumps(rows,indent=2))


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("runs/plasticity100"))
    run(p.parse_args().output)
