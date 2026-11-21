"""Compare replay/dream allocations and test dormant-unit recycling on the same hybrid."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
import json
import random
import torch

from experiments.dream100_sequence import (CONFIG, NEW, OUT, PREFIX, SEEDS, SPLITS, TinyTransformer, count,
                               cycle, datasets, encode, export_model, measure, run_trial, train_base)
from neurosleep.model import recycle_dormant

HYBRIDS = ("wide_extra", "wide_mixed", "wide_targeted", "wide_random")

def trace_first():
    """Rerun the predefined first replicate to track each reset across distillation."""
    torch.set_num_threads(1)
    split, seed = SPLITS[0], SEEDS[0]
    real,pool,audit = datasets(split)
    model,memory = train_base(real,seed)
    used = {t:set() for t in PREFIX}
    tracked = []
    for i,task in enumerate(NEW):
        model,memory,stage = cycle(model,memory,task,real,pool,audit,"wide_targeted",
                                   seed+i*10000,used,trace_reset=True)
        tracked.append(dict(task=task,units=stage["tracked"],final=stage["final"]))
    (OUT/"hybrid_trace.json").write_text(json.dumps(tracked,indent=2))

def verify():
    torch.set_num_threads(1)
    metrics = {}
    for split in SPLITS:
        pairs = [(a,b) for a in range(100) for b in range(a,100)]
        random.Random(split).shuffle(pairs)
        dev = pairs[3500:4040]
        ab = torch.tensor(dev + [(b,a) for a,b in dev if a != b])
        probe = [batch for t in PREFIX for batch in encode(ab,t).split(128)]
        _,_,audit = datasets(split)
        for seed in SEEDS:
            folder = OUT / f"{split}-{seed}"
            for arm in HYBRIDS:
                record = json.loads((folder/(arm+".json")).read_text())
                model = TinyTransformer(**CONFIG)
                state = torch.load(folder/(arm+".pt"),weights_only=True)
                model.load_state_dict(state["model"])
                assert count(model)==108800 and measure(model,audit)==record["cycles"][-1]["final"]
                if arm=="wide_targeted" and (split,seed)==(SPLITS[0],SEEDS[0]):
                    trace = json.loads((OUT/"hybrid_trace.json").read_text())
                    assert [t["final"] for t in trace]==[c["final"] for c in record["cycles"]]
                for c in record["cycles"]:
                    assert c["distinct_synthetic"]==(384 if arm=="wide_extra" else 768)
                    if "reset" in c:
                        assert c["reset"]["recycled"] <= 4
                stats = recycle_dormant(model,probe,threshold=.025,mode="measure")
                assert len(stats["below_threshold"]) == 2 and not stats["recycled"]
                metrics[f"{split}-{seed}/{arm}"] = sum(round(256*v) for v in stats["below_threshold"])
    tmp = OUT/"hybrid_dormancy.tmp"
    tmp.write_text(json.dumps(metrics,indent=2))
    tmp.replace(OUT/"hybrid_dormancy.json")

if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=3) as workers:
        list(workers.map(partial(run_trial,arms=HYBRIDS), product(SPLITS,SEEDS)))
    export_model("wide_targeted","NeuroSleep_Ripasso_Sogni_Recupero.pt")
    trace_first()
    verify()
