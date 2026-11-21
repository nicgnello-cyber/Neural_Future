"""Paired min/max benchmark on integers 0..99. Run: python -m experiments.minmax100"""
import argparse
import copy
import json
import random
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F
from neurosleep.model import TinyTransformer

CONFIG = dict(width=64, depth=2, heads=4, max_seq=32, vocab_size=104)
SEEDS = [42, 43, 44, 45, 46]
ARMS = ["max_only", "replay", "distill"]
LR, BATCH = 0.001, 64
CAP, INTERVAL, GOAL = 1200, 50, 0.90
STEPS, PERIOD, TEMP, KD = 640, 4, 2.0, 0.25
SPLIT = 20261121


def split_pairs():
    pairs = [(a, b) for a in range(100) for b in range(a, 100)]
    random.Random(SPLIT).shuffle(pairs)
    groups = dict(train=pairs[:3535], val=pairs[3535:4040], test=pairs[4040:])
    assert len(set.union(*(set(v) for v in groups.values()))) == sum(map(len, groups.values())) == 5050
    return groups


def tensors(pairs, device):
    ordered = pairs + [(b, a) for a, b in pairs if a != b]
    a, b = torch.tensor(ordered, device=device).T
    result = {}
    for task, marker, label in (("min", 100, a.minimum(b)), ("max", 101, a.maximum(b))):
        x = torch.stack([torch.full_like(a, marker), a, torch.full_like(a, 102), b,
                         torch.full_like(a, 103)], dim=1)
        result[task] = x, label
    return result


@torch.no_grad()
def logits(model, x):
    model.eval()
    return torch.cat([model(batch) for batch in x.split(256)])


def measure(model, data):
    return {task: (logits(model, x).argmax(-1) == y).sum().item() / len(y)
            for task, (x, y) in data.items()}


def update(model, opt, xy, idx, targets=None):
    x, y = xy
    model.train()
    opt.zero_grad(set_to_none=True)
    out = model(x[idx])
    loss = F.cross_entropy(out, y[idx])
    if targets is not None:
        loss = loss + KD * TEMP**2 * F.kl_div(F.log_softmax(out / TEMP, dim=1),
                                               targets[idx], reduction="batchmean")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()


def checkpoint(model, path):
    torch.save(dict(config=CONFIG, model={k: v.cpu() for k, v in model.state_dict().items()}), path)


def restore(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = TinyTransformer(**payload["config"])
    model.load_state_dict(payload["model"])
    return model.to(device)


def train_seed(folder, seed, train, val, device):
    folder.mkdir()
    torch.manual_seed(seed)
    model = TinyTransformer(**CONFIG).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    rng = torch.Generator().manual_seed(1000 + seed)
    best = -1
    n = len(train["min"][1])
    for step in range(1, CAP + 1):
        idx = torch.randint(n, (BATCH,), generator=rng).to(device)
        update(model, opt, train["min"], idx)
        if step % INTERVAL == 0:
            score = measure(model, {"min": val["min"]})["min"]
            if score > best:
                best, saved_step = score, step
                checkpoint(model, folder / "base.pt")
            if score >= GOAL:
                break
    print(f"seed {seed} base: validation {best:.2%}, step {saved_step}", flush=True)
    base = restore(folder / "base.pt", device)
    teacher = F.softmax(logits(base, train["min"][0]) / TEMP, dim=1)
    rng.manual_seed(2000 + seed)
    batches = torch.randint(n, (STEPS, BATCH), generator=rng).to(device)
    for arm in ARMS:
        student = copy.deepcopy(base)
        opt = torch.optim.AdamW(student.parameters(), lr=LR)
        for i, idx in enumerate(batches, 1):
            replay = arm != "max_only" and i % PERIOD == 0
            update(student, opt, train["min" if replay else "max"], idx,
                   teacher if replay and arm == "distill" else None)
        checkpoint(student, folder / (arm + ".pt"))
    print(f"seed {seed}: three arms completed", flush=True)
    return dict(seed=seed, base_val=best, best_step=saved_step, base_steps=step)


def run(path, device):
    torch.set_num_threads(2)
    groups = split_pairs()
    path.mkdir(parents=True, exist_ok=False)
    protocol = dict(config=CONFIG, seeds=SEEDS, split_seed=SPLIT, batch=BATCH, lr=LR,
                    initial_cap=CAP, validation_every=INTERVAL, target=GOAL, steps=STEPS,
                    replay_every=PERIOD, kd=KD, temperature=TEMP, device=device,
                    torch_version=str(torch.__version__), split_counts={k:len(v) for k,v in groups.items()})
    (path/"protocol.json").write_text(json.dumps(protocol, indent=2))
    train, val = [tensors(groups[s], device) for s in ("train","val")]
    rows = [train_seed(path/str(s), s, train, val, device) for s in SEEDS]
    test = tensors(groups["test"], device)
    for row in rows:
        for arm in ["base", *ARMS]:
            model = restore(path / str(row["seed"]) / (arm+".pt"), device)
            row[arm] = measure(model, test)
    summary = {arm: {k: mean(row[arm][k] for row in rows) for k in ("min","max")}
               for arm in ["base", *ARMS]}
    results = dict(by_seed=rows, mean=summary, test_prompts_per_task=len(test["min"][1]),
                   parameters=sum(p.numel() for p in model.parameters()))
    (path/"results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("runs/minmax100"))
    p.add_argument("--device", choices=["cpu","cuda"], default="cpu")
    args = p.parse_args()
    run(args.output, args.device)
