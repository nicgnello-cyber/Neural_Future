"""Immediate effect of a single reset, before any gradient updates."""
import copy
import json
from pathlib import Path

import torch
from experiments.minmax100 import SEEDS, logits, restore, split_pairs
from neurosleep.model import recycle_dormant
from experiments.plasticity100 import ORDERS, ROOT, dataset, metrics


def run(out):
    torch.set_num_threads(2)
    groups = split_pairs()
    train = dataset(groups["train"])
    val = dataset(groups["val"])
    rows = []
    for seed in SEEDS:
        model = restore(ROOT/str(seed)/"distill.pt","cpu")
        for order in ORDERS:
            tasks = ["min","max",order[0]]
            key = seed*100000
            indices = torch.randperm(len(train["min"][1]),generator=torch.Generator().manual_seed(key))[:32]
            probe = torch.cat([train[t][0][indices] for t in tasks])
            before = metrics(model,val,tasks)
            original = {t:logits(model,val[t][0]).argmax(-1).eq(val[t][1]) for t in ("min","max")}
            gaps = (val["min"][0][:,1]-val["min"][0][:,3]).abs()
            for name,mode,fraction,threshold in (
                ("strict","targeted",.05,.025),("target1","targeted",.01,1e6),
                ("target5","targeted",.05,1e6),("random5","random",.05,1e6),
                ("target10","targeted",.10,1e6)):
                torch.manual_seed(key)
                child = copy.deepcopy(model)
                reset = recycle_dormant(child,probe,threshold,fraction,mode)
                after = metrics(child,val,tasks)
                flips = {}
                for task in ("min","max"):
                    correct = logits(child,val[task][0]).argmax(-1).eq(val[task][1])
                    masks = {"all":gaps>=0, "gap_0_to_3":gaps<=3, "gap_4_to_24":(gaps>3)&(gaps<25),
                             "gap_at_least_25":gaps>=25}
                    flips[task] = {k:dict(n=int(mask.sum()),
                                          lost=int((mask & original[task] & ~correct).sum()),
                                          recovered=int((mask & ~original[task] & correct).sum()))
                                   for k,mask in masks.items()}
                rows.append(dict(seed=seed,first=order[0],mode=name,reset=reset["recycled"],before=before,after=after,flips=flips))
    (out/"immediate.json").write_text(json.dumps(rows,indent=2))


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("runs/plasticity100"))
    run(p.parse_args().output)
