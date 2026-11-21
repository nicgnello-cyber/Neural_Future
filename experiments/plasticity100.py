"""Continual-learning battery from the five minmax100 distilled checkpoints."""
import argparse
import copy
import json
import math
import random
import time
from pathlib import Path
from statistics import mean

import torch
from torch.nn import functional as F

from experiments.minmax100 import CONFIG, SEEDS, checkpoint, logits, measure, restore, split_pairs, tensors
from neurosleep.model import recycle_dormant, resize_mlp

ARMS = ("sequential", "replay", "kd", "strict", "target1", "target5", "random5",
        "target10", "random_search", "evolve", "compress1", "grow150")
ORDERS = (("closest", "far", "distance"), ("far", "closest", "distance"))
BLOCK, BATCH, ROUNDS = 24, 64, 2
DEFAULT = (0.001, 0.25, 0.25)  # learning rate, replay fraction, KD weight
LIMITS = ((0.0005,0.002), (0.125,0.375), (0.125,0.5))
ROOT = Path("runs/minmax100")


def dataset(pairs):
    data = tensors(pairs, "cpu")
    template = data["min"][0]
    a, b = template[:,1], template[:,3]
    da, db = (a-50).abs(), (b-50).abs()
    closest = torch.where(da == db, a.minimum(b), torch.where(da < db, a, b))
    for name, first, last, y in (("closest",102,103,closest), ("far",103,103,((a-b).abs()>=25).long()),
                                 ("distance",102,102,(a-b).abs())):
        x = template.clone()
        x[:,0], x[:,-1] = first, last
        data[name] = x, y
    return data


def metrics(model, data, names):
    return measure(model, {n:data[n] for n in names})


def vary(genes, rng, independent):
    child = []
    for value,(low, high) in zip(genes,LIMITS):
        draw = math.exp(rng.uniform(math.log(low),math.log(high))) if independent else value*math.exp(rng.uniform(-0.45,0.45))
        child.append(min(high,max(low,draw)))
    return tuple(child)


def fit_block(model, genes, arm, current, old, train, memory, teacher, probe, draws, seed, block):
    torch.manual_seed(seed)
    mode = "targeted"
    frac = {"target1":0.01, "target10":0.10}.get(arm,0.05)
    threshold = 0.025 if arm=="strict" else 1e6
    if arm=="random5":
        mode = "random"
    if arm in ("sequential","replay","kd","compress1","grow150"):
        mode = "none"
    reset = recycle_dormant(model, probe, threshold, frac, mode)["recycled"]
    growth = arm in ("grow150","compress1")
    if growth:
        resize_mlp(model, 384 if arm=="grow150" else 256)
    opt = torch.optim.AdamW(model.parameters(),lr=genes[0])
    n_old = 0 if arm=="sequential" else round(BLOCK*genes[1])
    # All replay happens during the second half. Quotas stay fixed within a block.
    old_steps = {BLOCK//2 + (i+1)*(BLOCK//2)//n_old-1:i for i in range(n_old)}
    new_teacher = {}
    for step, idx in enumerate(draws):
        if growth and step == BLOCK//2:
            for j in range(step,BLOCK):
                if j not in old_steps:
                    x = train[current][0][draws[j]]
                    new_teacher[j] = (logits(model,x)/2).softmax(-1)
            resize_mlp(model,256)
        if step == BLOCK//2:
            opt = torch.optim.AdamW(model.parameters(),lr=genes[0])
        target = new_teacher.get(step)
        if step in old_steps:
            name = old[(block*n_old + old_steps[step]) % len(old)]
            # A separate uniform draw stream indexes a balanced replay reservoir.
            pos = idx.remainder(len(memory))
            x, y = (v[memory[pos]] for v in train[name])
            if arm != "replay":
                target = teacher[name][pos]
        else:
            x, y = (v[idx] for v in train[current])
        model.train()
        opt.zero_grad(set_to_none=True)
        out = model(x)
        loss = F.cross_entropy(out,y)
        if target is not None:
            loss = loss + genes[2]*4*F.kl_div((out/2).log_softmax(-1),target,reduction="batchmean")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1)
        opt.step()
    return reset


def trajectory(seed, order, arm, data, out):
    train, val, test = data
    model = restore(ROOT/str(seed)/"distill.pt","cpu")
    genes = DEFAULT
    seen = ["min","max"]
    history, snapshots = [], []
    peaks = metrics(model,val,seen)
    search = arm in ("random_search","evolve")
    for stage, current in enumerate(order):
        names = seen+[current]
        key = seed*100000+stage*1000
        rng = torch.Generator().manual_seed(key)
        n = len(train[current][1])
        memory = torch.randperm(n,generator=rng)[:256]
        probe = torch.cat([train[t][0][memory[:32]] for t in names])
        teacher = {t:(logits(model,train[t][0][memory])/2).softmax(-1) for t in seen} if arm not in ("sequential","replay") else {}
        draws = torch.randint(n,(4,BLOCK,BATCH),generator=rng)
        scores = metrics(model,val,names)
        start = scores.copy()
        progress = [scores[current]]
        logs = []
        for round_id in range(ROUNDS):
            incumbent = scores
            candidates = []
            for i in range(2):
                b = round_id*2+i
                s = key+b
                child = copy.deepcopy(model) if search else model
                g = vary(genes,random.Random(s),arm=="random_search") if search else DEFAULT
                recycled = fit_block(child,g,arm,current,seen,train,memory,teacher,probe,draws[b],s,b)
                if search or i==1:
                    scores_child = metrics(child,val,names)
                if search:
                    ok = (mean(scores_child.values()) > mean(incumbent.values()) + .002 and
                          all(scores_child[t]>=peaks[t]-.075 for t in seen))
                    if ok:
                        candidates.append((mean(scores_child.values()),child,g,scores_child,b))
                elif i==1:
                    scores = scores_child
                logs.append(dict(block=b,reset=recycled,genes=g,
                                 eligible=ok if search else None))
            if search:
                if candidates:
                    _, model, genes, scores, winner = max(candidates,key=lambda item:item[0])
                    logs[-1]["winner"] = winner
                else:
                    logs[-1]["winner"] = None
            for t in seen:
                peaks[t] = max(peaks[t],scores[t])
            progress.append(scores[current])
        peaks[current] = scores[current]
        history.append(dict(task=current,val_before=start,val_after=scores,validation_curve=progress,
                            acquisition_auc=(progress[0]+2*progress[1]+progress[2])/4,
                            blocks=logs))
        snapshots.append(copy.deepcopy(model))
        seen = names
    # The entire trajectory and all its promotion decisions precede test access.
    for st, snap in zip(history,snapshots):
        st["test"] = metrics(snap,test,st["val_after"])
    if arm=="evolve":
        checkpoint(model,out/f"evolve-{seed}-{order[0]}.pt")
    assert sum(p.numel() for p in model.parameters()) == 108800
    return history


def run(out):
    torch.set_num_threads(2)
    groups = split_pairs()
    data = tuple(dataset(groups[k]) for k in ("train","val","test"))
    out.mkdir(exist_ok=False,parents=True)
    protocol = dict(arms=ARMS,orders=ORDERS,seeds=SEEDS,block=BLOCK,batch=BATCH,rounds=ROUNDS,
                    steps_per_stage=4*BLOCK,old_memory_per_task=256,split_seed=20261121,
                    parameter_count=108800,initial_genes=DEFAULT,search_bounds=LIMITS,
                    threshold_gain=.002,maximum_forgetting=.075,device="cpu",torch_version=str(torch.__version__))
    (out/"protocol.json").write_text(json.dumps(protocol,indent=2))
    with (out/"trajectories.jsonl").open("x",encoding="utf-8") as f:
        for seed in SEEDS:
            for order in ORDERS:
                for arm in ARMS:
                    start = time.perf_counter()
                    hist = trajectory(seed,order,arm,data,out)
                    row = dict(seed=seed,order=order,arm=arm,history=hist,seconds=time.perf_counter()-start)
                    f.write(json.dumps(row,allow_nan=False)+"\n")
                    f.flush()
                print(f"seed {seed}, order {order[0]}: all {len(ARMS)} arms done",flush=True)
    rows = [json.loads(line) for line in (out/"trajectories.jsonl").read_text().splitlines()]
    summary={}
    for arm in ARMS:
        matched = [r for r in rows if r["arm"]==arm]
        summary[arm] = {t:mean(r["history"][-1]["test"][t] for r in matched) for t in data[0]}
        summary[arm]["initial_two"] = mean([summary[arm]["min"],summary[arm]["max"]])
        summary[arm]["all_five"] = mean(summary[arm][t] for t in data[0])
        summary[arm]["acquisition_auc"] = mean(st["acquisition_auc"] for r in matched for st in r["history"])
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("runs/plasticity100"))
    run(parser.parse_args().output)
