"""Verified self-generated arithmetic experiences in a fixed-size continual learner."""
import argparse
import copy
import json
import random
import time
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F
from experiments.minmax100 import TinyTransformer, CONFIG, SEEDS, logits, measure, checkpoint, restore
from neurosleep.model import resize_mlp

TASKS = ("min","max","closest")
SOURCES = ("replay","uniform","dream")
WIDTHS = ("fixed","before","after")
SIZE, BATCH = 192, 64
WAKE, SLEEP, COMPRESS = 96, 96, 96
SPLIT_SEED = 816230


def make_x(pairs, task):
    a,b = pairs.T
    marker = {"min":100,"max":101,"closest":102}[task]
    return torch.stack([a.new_full(a.shape,marker),a,a.new_full(a.shape,102),b,a.new_full(a.shape,103)],1)


def oracle(pairs, task):
    a,b = pairs.T
    if task=="min":
        return a.minimum(b)
    if task=="max":
        return a.maximum(b)
    da,db = (a-50).abs(),(b-50).abs()
    return torch.where(da==db,a.minimum(b),torch.where(da<db,a,b))


def rows(pairs):
    oriented = pairs+[(b,a) for a,b in pairs if a!=b]
    ab=torch.tensor(oriented)
    return {t:(make_x(ab,t),oracle(ab,t)) for t in TASKS}


def split():
    pairs=[(a,b) for a in range(100) for b in range(a,100)]
    random.Random(SPLIT_SEED).shuffle(pairs)
    sets=dict(real=pairs[:2100],novel=pairs[2100:3500],dev=pairs[3500:4040],audit=pairs[4040:])
    assert sum(len(x) for x in sets.values())==len(set(pairs))==5050
    return sets


def opt(model):
    return torch.optim.AdamW(model.parameters(),lr=.001)


def update(model,optimizer,x,y,teacher=None):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    z=model(x)
    loss=F.cross_entropy(z,y)
    if teacher is not None:
        loss=loss+F.kl_div((z/2).log_softmax(-1),(teacher/2).softmax(-1),reduction="batchmean")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    optimizer.step()


def batched(model,data,steps,seed,tasks):
    rng=torch.Generator().manual_seed(seed)
    optimizer=opt(model)
    for i in range(steps):
        x,y=data[tasks[i%len(tasks)]]
        ix=torch.randint(len(y),(BATCH,),generator=rng)
        update(model,optimizer,x[ix],y[ix])


@torch.no_grad()
def draw_token(model,prefix,rng):
    z=model(prefix)[:,:100]
    # Rescale prefix logits because the toy has originally learned to answer at the last position.
    z=(z-z.mean(1,keepdim=True))/z.std(1,keepdim=True).clamp_min(.01)
    return torch.multinomial(z.softmax(-1),1,generator=rng)


@torch.no_grad()
def proposals(model, source, pool, seed, *, task="closest", prefix_tokens=(102,),
              encode=make_x, answer=oracle, size=SIZE):
    model.eval()
    rng=torch.Generator().manual_seed(seed)
    accepted={}
    counts=dict(generated=0,outside_pool=0,duplicate=0,wrong=0,accepted=0)
    for _ in range(300):
        prefix=torch.tensor(prefix_tokens,dtype=torch.long).repeat(128,1)
        if source=="dream":
            a=draw_token(model,prefix,rng)
            b=draw_token(model,torch.cat([prefix,a,torch.full_like(a,102)],1),rng)
            ab=torch.cat([a,b],1)
        else:
            ab=torch.randint(100,(128,2),generator=rng)
        predicted=model(encode(ab,task)).argmax(1)
        correct=answer(ab,task)
        for (a,b),pred,y in zip(ab.tolist(),predicted.tolist(),correct.tolist()):
            counts["generated"]+=1
            key=tuple(sorted((a,b)))
            if key not in pool:
                counts["outside_pool"]+=1
            elif key in accepted:
                counts["duplicate"]+=1
            elif pred!=y:
                counts["wrong"]+=1
            else:
                accepted[key]=(a,b,pred)
                counts["accepted"]+=1
            if len(accepted)==size:
                values=torch.tensor(list(accepted.values()))
                assert torch.equal(values[:,2],answer(values[:,:2],task))
                return (encode(values[:,:2],task),values[:,2]),counts,values.tolist()
    raise RuntimeError("Insufficient unique verified proposals")


def count(m):
    return sum(v.numel() for v in m.parameters())


def one_seed(seed,out,sets,real,dev):
    torch.manual_seed(seed)
    base=TinyTransformer(**CONFIG)
    batched(base,real,420,seed+100,("min","max"))
    folder=out/str(seed)
    folder.mkdir()
    checkpoint(base,folder/"base.pt")
    rng=torch.Generator().manual_seed(seed+200)
    memory=torch.randperm(len(real["min"][1]),generator=rng)[:256]
    old={t:(x[memory],y[memory],logits(base,x[memory])) for t,(x,y) in real.items() if t!="closest"}
    # Replay only examples known to have appeared during wake, identical across arms.
    wake_rng=torch.Generator().manual_seed(seed+300)
    wake_indices=torch.randint(len(real["closest"][1]),(WAKE,BATCH),generator=wake_rng)
    visited=wake_indices.flatten().unique()
    visited=visited[torch.randperm(len(visited),generator=rng)]
    x,y=real["closest"]
    chosen=[]
    pairs=set()
    for ix in visited.tolist():
        key=tuple(sorted(x[ix,[1,3]].tolist()))
        if key not in pairs:
            chosen.append(ix)
            pairs.add(key)
        if len(chosen)==SIZE:
            break
    replay=(x[chosen],y[chosen])
    records=[]
    for stage in WIDTHS:
        awake=copy.deepcopy(base)
        if stage=="before":
            resize_mlp(awake,448)
            assert torch.allclose(logits(awake,x[:16]),logits(base,x[:16]),atol=1e-5,rtol=1e-5)
        optimizer=opt(awake)
        for ix in wake_indices:
            update(awake,optimizer,x[ix],y[ix])
        if stage=="after":
            resize_mlp(awake,448)
        wake_dev=measure(awake,dev)
        for source in SOURCES:
            start=time.perf_counter()
            student=copy.deepcopy(awake)
            stats={}
            if source=="replay":
                bank=replay
            else:
                bank,stats,examples=proposals(awake,source,set(sets["novel"]),seed+400)
                (folder/f"{stage}-{source}-examples.json").write_text(json.dumps(examples))
            optimizer=opt(student)
            rng2=torch.Generator().manual_seed(seed+500)
            for i in range(SLEEP):
                if i%4 in (0,1):
                    task=TASKS[i%4]
                    xx,yy,tt=old[task]
                    ix=torch.randint(len(yy),(BATCH,),generator=rng2)
                    update(student,optimizer,xx[ix],yy[ix],tt[ix])
                else:
                    xx,yy=replay if i%4==2 else bank
                    ix=torch.randint(SIZE,(BATCH,),generator=rng2)
                    update(student,optimizer,xx[ix],yy[ix])
            teacher=student
            post_dev=measure(teacher,dev)
            small=copy.deepcopy(teacher)
            if stage!="fixed":
                resize_mlp(small,256)
            assert count(small)==count(base)==108800
            # Fixed-size arms receive exactly the same student refinement protocol.
            optimizer=opt(small)
            rng3=torch.Generator().manual_seed(seed+600)
            for i in range(COMPRESS):
                if i%4<2:
                    xx,yy,_=old[TASKS[i%4]]
                else:
                    xx,yy=replay if i%4==2 else bank
                ix=torch.randint(len(yy),(BATCH,),generator=rng3)
                update(small,optimizer,xx[ix],yy[ix],logits(teacher,xx[ix]))
            cid=stage+"-"+source
            checkpoint(small,folder/(cid+".pt"))
            records.append(dict(seed=seed,id=cid,source=source,order=stage,base_dev=measure(base,dev),
                                wake_dev=wake_dev,sleep_dev=post_dev,final_dev=measure(small,dev),
                                teacher_count=count(teacher),final_count=count(small),proposal_counts=stats,
                                seconds_after_wake=time.perf_counter()-start))
        print(f"seed {seed}, {stage}: all three sources complete",flush=True)
    return records


def run(out):
    torch.set_num_threads(2)
    out.mkdir(parents=True,exist_ok=False)
    sets=split()
    real,dev=rows(sets["real"]),rows(sets["dev"])
    protocol=dict(seeds=SEEDS,split_seed=SPLIT_SEED,group_sizes={k:len(v) for k,v in sets.items()},
                  base_updates=420,wake=WAKE,sleep=SLEEP,compression=COMPRESS,batch=BATCH,
                  source_bank=SIZE,hidden_small=256,hidden_wide=448,orders=WIDTHS,sources=SOURCES,
                  primary="final audit macro accuracy over min, max, closest",lr=.001,
                  torch_version=str(torch.__version__))
    (out/"protocol.json").write_text(json.dumps(protocol,indent=2))
    records=[]
    for seed in SEEDS:
        part=one_seed(seed,out,sets,real,dev)
        records.extend(part)
        (out/str(seed)/"validation.json").write_text(json.dumps(part,indent=2))
    audit=rows(sets["audit"])
    for r in records:
        m=restore(out/str(r["seed"])/(r["id"]+".pt"),"cpu")
        r["audit"]=measure(m,audit)
        r["macro"]=mean(r["audit"].values())
    for r in records:
        assert count(m)==r["final_count"] and 0<=r["macro"]<=1
    (out/"results.json").write_text(json.dumps(records,indent=2))
    for stage in WIDTHS:
        for source in SOURCES:
            rs=[r for r in records if r["order"]==stage and r["source"]==source]
            print(stage,source,mean(r["macro"] for r in rs),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("runs/dream100"))
    run(p.parse_args().output)
