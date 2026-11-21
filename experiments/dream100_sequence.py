"""Five skills, sequential wake/sleep/compression and a bounded memory."""
import copy
import json
import random
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter

import torch

from experiments.dream100 import (BATCH, CONFIG, SIZE, TinyTransformer, count, logits, measure,
                      opt, oracle, proposals, resize_mlp, update)
from experiments.dream100_budget import generator, train_wake

BASE = ("min", "max")
NEW = ("closest", "even", "units")
PREFIX = dict(min=(100,), max=(101,), closest=(102,), even=(103, 100), units=(103, 101))
SPLITS = (816237, 816238, 816239)
SEEDS = (51, 52)
ARMS = ("wide_replay", "wide_uniform", "wide_dream", "fixed_dream")
OUT = Path("runs/dream100/sequence")
BASE_STEPS, WAKE, NIGHTS, NIGHT_STEPS, COMPRESS = 1680, 384, 4, 96, 96
MEMORY = 512


def encode(pairs, task):
    prefix = pairs.new_tensor(PREFIX[task]).expand(len(pairs), -1)
    a, b = pairs.T
    tail = torch.stack((a, torch.full_like(a, 102), b, torch.full_like(b, 103)), dim=1)
    return torch.cat((prefix, tail), dim=1)


def answer(pairs, task):
    if task in BASE + ("closest",):
        return oracle(pairs, task)
    a, b = pairs.T
    if task == "even":
        ka, kb = -(a % 2), -(b % 2)
    elif task == "units":
        ka, kb = a % 10, b % 10
    else:
        raise ValueError(task)
    return torch.where(ka == kb, a.minimum(b), torch.where(ka > kb, a, b))


def datasets(split):
    pairs = [(a,b) for a in range(100) for b in range(a,100)]
    random.Random(split).shuffle(pairs)
    real, synthetic, audit = pairs[:2100], set(pairs[2100:3500]), pairs[4040:]
    assert not (set(real) & synthetic or set(audit) & (synthetic | set(real)))
    def tensors(group):
        ab = torch.tensor(group + [(b,a) for a,b in group if a != b])
        return {t:(encode(ab,t), answer(ab,t)) for t in PREFIX}
    return tensors(real), synthetic, tensors(audit)


def reservoir(dataset, visited, seed, capacity):
    x, y = dataset
    ix = visited.flatten().unique()
    keys = set()
    selected = []
    for j in ix[torch.randperm(len(ix), generator=generator(seed))].tolist():
        a,b = x[j, -4].item(), x[j,-2].item()
        key = min(a,b), max(a,b)
        if key not in keys:
            selected.append(j)
            keys.add(key)
            if len(selected) == capacity:
                break
    assert len(selected) == capacity
    return x[selected], y[selected]


def train_base(real, seed):
    torch.manual_seed(seed)
    model = TinyTransformer(**CONFIG)
    optimizer, rng = opt(model), generator(seed+100)
    visits = {t:[] for t in BASE}
    for i in range(BASE_STEPS):
        task = BASE[i%2]
        x,y = real[task]
        ix = torch.randint(len(y),(BATCH,),generator=rng)
        visits[task].append(ix)
        update(model,optimizer,x[ix],y[ix])
    memory = {t:reservoir(real[t],torch.cat(visits[t]),seed+200+i,MEMORY//2)
              for i,t in enumerate(BASE)}
    return model, memory


def trim(memory, tasks):
    q, r = divmod(MEMORY, len(tasks))
    trimmed = {t:tuple(v[:q+(i<r)] for v in memory[t]) for i,t in enumerate(tasks)}
    assert sum(len(y) for _,y in trimmed.values()) == MEMORY
    return trimmed


def consolidate_steps(model, optimizer, steps, rng, memory, replay, bank,
                      old_targets=None, teacher=None, extra_old=None):
    tasks = tuple(memory)
    for i in range(steps):
        slot = i % 4
        target = None
        if slot < 2:
            task = tasks[(2*(i//4)+slot)%len(tasks)]
            x,y = memory[task]
            if old_targets is not None:
                target = old_targets[task]
        elif i % 8 == 7 and extra_old is not None:
            task = tasks[(i//8)%len(tasks)]
            x,y = extra_old[task]
        else:
            x,y = replay if slot == 2 else bank
        ix = torch.randint(len(y),(BATCH,),generator=rng)
        soft = logits(teacher,x[ix]) if teacher is not None else (target[ix] if target is not None else None)
        update(model,optimizer,x[ix],y[ix],soft)


def cycle(previous, memory, task, real, synthetic, audit, arm, seed, used=None,
          trace_reset=False):
    width, source = arm.split("_")
    torch.manual_seed(seed+700)
    model = copy.deepcopy(previous)
    if width == "wide":
        resize_mlp(model,448)
    assert count(model) == (158336 if width=="wide" else 108800)
    indices = torch.randint(len(real[task][1]),(WAKE,BATCH),generator=generator(seed+300))
    train_wake(model,real[task],indices)
    held = reservoir(real[task],indices,seed+210,SIZE)
    seen = tuple(memory) + (task,)
    test = {t:audit[t] for t in seen}
    record = {"wake":measure(model,test), "proposals":[]}
    old_targets = {t:logits(previous,x) for t,(x,_) in memory.items()}
    optimizer, rng = opt(model), generator(seed+500)
    remaining = synthetic.copy()
    banks = []
    hybrid = source in ("extra", "mixed", "targeted", "random")
    old_banks = {t:[] for t in memory}
    extra_old = None
    def dream_batch(t, size, draw_seed):
        allowed = synthetic - used[t]
        data, stats, examples = proposals(model,"dream",allowed,draw_seed, task=t,
                                          prefix_tokens=PREFIX[t],encode=encode,answer=answer,size=size)
        keys = {tuple(sorted((a,b))) for a,b,_ in examples}
        assert len(keys)==size and keys <= allowed
        used[t].update(keys)
        record["proposals"].append(dict(task=t,**stats))
        return data
    for night in range(NIGHTS):
        bank = held
        if hybrid:
            draw_seed = seed+400+night*1000
            banks.append(dream_batch(task,SIZE//2,draw_seed))
            bank = tuple(torch.cat(column) for column in zip(*banks))
            extra_old = memory
            if source != "extra":
                for i,t in enumerate(memory):
                    old_banks[t].append(dream_batch(t,SIZE//(2*len(memory)),draw_seed+1+i))
                extra_old = {t:tuple(torch.cat(column) for column in zip(*batches))
                             for t,batches in old_banks.items()}
        elif source != "replay":
            batch,stats,examples = proposals(model,source,remaining,seed+400+night*1000,
                                            task=task,prefix_tokens=PREFIX[task],encode=encode,answer=answer)
            keys = {tuple(sorted((a,b))) for a,b,_ in examples}
            assert len(keys)==SIZE and keys <= remaining
            remaining.difference_update(keys)
            record["proposals"].append(stats)
            banks.append(batch)
            bank = tuple(torch.cat(column) for column in zip(*banks))
        consolidate_steps(model,optimizer,NIGHT_STEPS,rng,memory,held,bank,
                          old_targets=old_targets,extra_old=extra_old)
    record["sleep"] = measure(model,test)
    small = copy.deepcopy(model)
    if width == "wide":
        resize_mlp(small,256)
    assert count(small)==108800
    if source in ("mixed","targeted","random"):
        from neurosleep.model import recycle_dormant, relative_activity
        probe = [x[:96] for x,_ in [*memory.values(),held]]
        record["strict"] = recycle_dormant(small,probe,threshold=.025,mode="measure")
        if source in ("targeted","random"):
            if trace_reset:
                before_scores = relative_activity(small,probe)
                before_weights = [b.fc1.weight.detach().clone() for b in small.blocks]
            torch.manual_seed(seed+850)
            record["reset"] = recycle_dormant(small,probe,threshold=.50,max_fraction=.01,mode=source)
            if trace_reset:
                changed = [(b.fc1.weight.detach()!=w).any(1).nonzero().flatten().tolist()
                           for b,w in zip(small.blocks,before_weights)]
                assert sum(map(len,changed)) == record["reset"]["recycled"]
    consolidate_steps(small,opt(small),COMPRESS,generator(seed+600),memory,held,bank,
                      teacher=model,extra_old=extra_old)
    if trace_reset and source in ("targeted","random"):
        # Recover the indices from the reset choice before the optimizer moves every row.
        after_scores = relative_activity(small,probe)
        record["tracked"] = [dict(block=b,index=j,before=before_scores[b][j].item(),
                                  after=after_scores[b][j].item(),
                                  outgoing_norm=small.blocks[b].fc2.weight[:,j].detach().norm().item())
                             for b,indices in enumerate(changed) for j in indices]
    record["final"] = measure(small,test)
    record["distinct_synthetic"] = sum(s["accepted"] for s in record["proposals"])
    return small,trim({**memory, task:held},seen),record


def run_trial(args, arms=ARMS):
    split,seed = args
    torch.set_num_threads(1)
    folder = OUT / f"{split}-{seed}"
    folder.mkdir(parents=True,exist_ok=True)
    real, synthetic, audit = datasets(split)
    base, memory = train_base(real,seed)
    offset = SPLITS.index(split)
    order = NEW[offset:]+NEW[:offset]
    base_scores = measure(base,{t:audit[t] for t in BASE})
    for arm in arms:
        target = folder / (arm+".json")
        if target.exists() and (folder/(arm+".pt")).exists():
            continue
        start = perf_counter()
        model, mem = base, memory
        records = []
        used = {t:set() for t in PREFIX}
        for i,task in enumerate(order):
            model,mem,record = cycle(model,mem,task,real,synthetic,audit,arm,seed+i*10000,used)
            records.append(record)
        weights = folder / (arm+".pt")
        tmp = weights.with_suffix(".pt.tmp")
        torch.save(dict(config=CONFIG,model=model.state_dict(),task_prefixes=PREFIX,order=order,
                        arm=arm,split=split,seed=seed),tmp)
        tmp.replace(weights)
        result = dict(split=split,seed=seed,order=order,base=base_scores,cycles=records,
                      arm=arm,seconds=perf_counter()-start)
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(result,indent=2),encoding="utf-8")
        tmp.replace(target)
        print(f"{split}/{seed} {arm} completed",flush=True)


class SkillPredictor(torch.nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, task: str, pairs: torch.Tensor) -> torch.Tensor:
        if pairs.dim() != 2 or pairs.size(1) != 2 or pairs.dtype != torch.long:
            raise ValueError("Expected an N by 2 tensor of int64 operands.")
        if torch.any(pairs < 0) or torch.any(pairs > 99):
            raise ValueError("Operands must be integers from 0 through 99.")
        a, b = pairs[:, 0], pairs[:, 1]
        sep, end = torch.full_like(a, 102), torch.full_like(a, 103)
        if task == "even" or task == "units":
            tag = 100 if task == "even" else 101
            x = torch.stack([end, torch.full_like(a,tag), a, sep, b, end],1)
        else:
            if task == "min":
                tag = 100
            elif task == "max":
                tag = 101
            elif task == "closest":
                tag = 102
            else:
                raise ValueError("Unknown task.")
            x = torch.stack([torch.full_like(a,tag), a, sep, b, end],1)
        return self.network(x).argmax(1)


@torch.no_grad()
def export_model(arm="wide_dream", filename="NeuroSleep_Cinque_Abilita.pt"):
    torch.set_num_threads(1)
    folder = OUT / f"{SPLITS[0]}-{SEEDS[0]}"
    saved = torch.load(folder / (arm+".pt"),weights_only=True)
    model = TinyTransformer(**saved["config"]).eval()
    model.load_state_dict(saved["model"])
    _, _, audit = datasets(SPLITS[0])
    core = torch.jit.trace(model,audit["min"][0][:8],check_trace=False)
    path = OUT / filename
    torch.jit.save(torch.jit.script(SkillPredictor(core)),str(path))
    trained = torch.jit.load(str(path)).eval()
    scores = json.loads((folder/(arm+".json")).read_text())["cycles"][-1]["final"]
    for task,(x,y) in audit.items():
        pairs = x[:,[-4,-2]]
        predictions = torch.cat([trained(task,batch) for batch in pairs.split(128)])
        assert torch.equal(predictions,logits(model,x).argmax(1))
        assert predictions.eq(y).sum().item()/len(y)==scores[task]
        assert trained(task,pairs[:1]).item() == predictions[0].item()
    print("Portable model verified on all five held-out tasks.",flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=3) as workers:
        list(workers.map(run_trial,product(SPLITS,SEEDS)))
    export_model()
