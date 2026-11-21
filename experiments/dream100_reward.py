"""Dream proposal policy trained by REINFORCE on one-step improvement on real wake examples."""
import argparse
import copy
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from experiments import dream100 as d

ROUNDS, GROUPS, GROUP_SIZE = 12, 4, 8


def distribution(model, prefix):
    z=model(prefix)[:,:100]
    return ((z-z.mean(1,keepdim=True))/z.std(1,keepdim=True).clamp_min(.01)).log_softmax(1)


def bank(policy, solver, pool, seed):
    # Keep the post-wake solver fixed while adapting a separate copy of its proposal policy.
    samples={}
    rng=torch.Generator().manual_seed(seed)
    count=0
    with torch.no_grad():
        while len(samples)<GROUPS*GROUP_SIZE:
            prefix=torch.full((128,1),102,dtype=torch.long)
            a=d.draw_token(policy,prefix,rng)
            b=d.draw_token(policy,torch.cat([prefix,a,prefix],1),rng)
            ab=torch.cat([a,b],1)
            y=d.oracle(ab,"closest")
            pred=solver(d.make_x(ab,"closest")).argmax(1)
            for (a,b),good in zip(ab.tolist(),(y==pred).tolist()):
                count+=1
                key=tuple(sorted((a,b)))
                if good and key in pool:
                    samples.setdefault(key,(a,b))
                if len(samples)==GROUPS*GROUP_SIZE:
                    break
            if count>100000:
                raise RuntimeError("Policy did not generate enough verified examples")
    return torch.tensor(list(samples.values())),count


def reinforce(awake,real,pool,seed,shuffled):
    policy=copy.deepcopy(awake)
    optimizer=torch.optim.AdamW(policy.parameters(),lr=.0002)
    anchor_rng=torch.Generator().manual_seed(seed+123)
    log=[]
    for step in range(ROUNDS):
        ab,attempts=bank(policy,awake,pool,seed+step)
        x,y=d.make_x(ab,"closest"),d.oracle(ab,"closest")
        rx,ry=real
        anchor=torch.randint(len(ry),(128,),generator=anchor_rng)
        with torch.no_grad():
            baseline=F.cross_entropy(awake(rx[anchor]),ry[anchor]).item()
        rewards=[]
        for sl in range(0,len(y),GROUP_SIZE):
            virtual=copy.deepcopy(awake)
            # One virtual SGD update. Reward is the resulting reduction in anchor loss.
            virtual_opt=torch.optim.SGD(virtual.parameters(),lr=.002)
            d.update(virtual,virtual_opt,x[sl:sl+GROUP_SIZE],y[sl:sl+GROUP_SIZE])
            with torch.no_grad():
                rewards.append(baseline-F.cross_entropy(virtual(rx[anchor]),ry[anchor]).item())
        reward=torch.tensor(rewards)
        adv=(reward-reward.mean())/reward.std().clamp_min(1e-6)
        if shuffled:
            adv=adv.roll(1)
        prefix=torch.full((len(ab),1),102,dtype=torch.long)
        log_a=distribution(policy,prefix).gather(1,ab[:,:1])
        log_b=distribution(policy,torch.cat([prefix,ab[:,:1],prefix],1)).gather(1,ab[:,1:])
        objective=-((log_a+log_b).reshape(GROUPS,GROUP_SIZE).mean(1)*adv).mean()
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(),1.)
        optimizer.step()
        log.append(dict(attempts=attempts,rewards=rewards))
    return policy,log


def run():
    torch.set_num_threads(2)
    out=Path("runs/dream100")
    sets=d.split()
    real=d.rows(sets["real"])
    dev=d.rows(sets["dev"])
    pool=set(sets["novel"])
    logs=[]
    for seed in d.SEEDS:
        folder=out/str(seed)
        for _ in range(600):
            if (folder/"base.pt").exists() and (folder/"base.pt").stat().st_size>440000:
                break
            time.sleep(1)
        old=d.restore(folder/"base.pt","cpu")
        memory=torch.randperm(len(real["min"][1]),generator=torch.Generator().manual_seed(seed+200))[:256]
        cached={t:(x[memory],y[memory],d.logits(old,x[memory])) for t,(x,y) in real.items() if t!="closest"}
        # Replay bank and wake batches identical to the main trial.
        rng=torch.Generator().manual_seed(seed+200)
        torch.randperm(len(real["min"][1]),generator=rng)
        draws=torch.randint(len(real["closest"][1]),(d.WAKE,d.BATCH),generator=torch.Generator().manual_seed(seed+300))
        visited=draws.flatten().unique()
        visited=visited[torch.randperm(len(visited),generator=rng)]
        xx,yy=real["closest"]
        keys=set()
        ids=[]
        for ix in visited.tolist():
            key=tuple(sorted(xx[ix,[1,3]].tolist()))
            if key not in keys:
                keys.add(key)
                ids.append(ix)
            if len(ids)==d.SIZE:
                break
        replay=xx[ids],yy[ids]
        # Recreate the primary arm's expansion initialization for exact paired comparison.
        torch.manual_seed(seed)
        d.TinyTransformer(**d.CONFIG)
        # restore() is not part of the main path: reinitialization above replays its original model allocation.
        wide=copy.deepcopy(old)
        d.resize_mlp(wide,448)
        optimizer=d.opt(wide)
        for ix in draws:
            d.update(wide,optimizer,xx[ix],yy[ix])
        for name in ("rl","shuffled"):
            policy,trace=reinforce(wide,real["closest"],pool,seed+900,name=="shuffled")
            # Proposal policy generates both operands; frozen post-wake solver answers before verification.
            # Sample the final pool anew, using identical seeds for both variants.
            samples={}
            tries=0
            for i in range(100):
                ab,n=bank(policy,wide,pool,seed+400+i*1024)
                tries+=n
                for a,b in ab.tolist():
                    samples.setdefault(tuple(sorted((a,b))),(a,b))
                    if len(samples)==d.SIZE:
                        break
                if len(samples)==d.SIZE:
                    break
            assert len(samples)==d.SIZE
            ab=torch.tensor(list(samples.values()))
            novel=d.make_x(ab,"closest"),d.oracle(ab,"closest")
            m=copy.deepcopy(wide)
            for phase in ("sleep","compress"):
                if phase=="compress":
                    teacher=m
                    m=copy.deepcopy(teacher)
                    d.resize_mlp(m,256)
                optimizer=d.opt(m)
                g=torch.Generator().manual_seed(seed+(500 if phase=="sleep" else 600))
                for i in range(d.SLEEP if phase=="sleep" else d.COMPRESS):
                    targets=None
                    if i%4<2:
                        x,y,t=cached[d.TASKS[i%4]]
                    else:
                        x,y=replay if i%4==2 else novel
                    ix=torch.randint(len(y),(d.BATCH,),generator=g)
                    if phase=="compress":
                        targets=d.logits(teacher,x[ix])
                    elif i%4<2:
                        targets=t[ix]
                    d.update(m,optimizer,x[ix],y[ix],targets)
            d.checkpoint(m,folder/f"{name}.pt")
            logs.append(dict(seed=seed,id=name,trace=trace,attempts_final=tries,examples=ab.tolist(),
                             wake_dev=d.measure(wide,dev),final_dev=d.measure(m,dev)))
        print(f"Reward experiment finished for seed {seed}",flush=True)
    test=d.rows(sets["audit"])
    for r in logs:
        m=d.restore(out/str(r["seed"])/(r["id"]+".pt"),"cpu")
        r["audit"]=d.measure(m,test)
        r["macro"]=d.mean(r["audit"].values())
    (out/"reward.json").write_text(json.dumps(logs,indent=2))


if __name__=="__main__":
    run()
