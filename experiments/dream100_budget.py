"""Compare the verified-dream cycle with compact learners under a measured CPU budget."""
import copy
import json
import random
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch

from experiments.dream100 import (BATCH, COMPRESS, CONFIG, SIZE, SLEEP, TASKS, WAKE, TinyTransformer,
                      batched, count, logits, measure, opt, proposals, resize_mlp, rows, update)


SPLITS = (816231, 816232, 816233)
SEEDS = (47, 48)
OUTPUT = Path("runs/dream100/budget")


def generator(seed):
    return torch.Generator().manual_seed(seed)


def partition(seed):
    pairs = [(a, b) for a in range(100) for b in range(a, 100)]
    random.Random(seed).shuffle(pairs)
    return rows(pairs[:2100]), set(pairs[2100:3500]), rows(pairs[4040:])


def prepare(real, seed, wake_steps=WAKE):
    rng = generator(seed + 200)
    memory = torch.randperm(len(real["min"][1]), generator=rng)[:256]
    old = [(x[memory], y[memory]) for x, y in (real["min"], real["max"])]
    x, y = real["closest"]
    indices = torch.randint(len(y), (wake_steps, BATCH), generator=generator(seed + 300))
    seen = indices.flatten().unique()
    chosen = {}
    for ix in seen[torch.randperm(len(seen), generator=rng)].tolist():
        chosen.setdefault(tuple(sorted(x[ix, [1, 3]].tolist())), ix)
        if len(chosen) == SIZE:
            break
    assert len(chosen) == SIZE
    ix = list(chosen.values())
    return indices, old, (x[ix], y[ix])


def train_wake(model, data, indices):
    optimizer = opt(model)
    x, y = data
    for ix in indices:
        update(model, optimizer, x[ix], y[ix])


def mixed_step(model, optimizer, sets, i, rng, old_targets=None, teacher=None):
    slot = i % 4
    x, y = sets[slot]
    ix = torch.randint(len(y), (BATCH,), generator=rng)
    targets = None
    if teacher is not None:
        targets = logits(teacher, x[ix])
    elif old_targets is not None and slot < 2:
        targets = old_targets[slot][ix]
    update(model, optimizer, x[ix], y[ix], targets)


def cycle(base, data, prepared, pool, seed, source):
    indices, old, replay = prepared
    torch.manual_seed(seed + 700)
    start = perf_counter()
    model = copy.deepcopy(base)
    resize_mlp(model, 448)
    assert count(model) == 158336
    train_wake(model, data, indices)
    t = perf_counter()
    bank = replay if source == "replay" else proposals(model, source, pool, seed + 400)[0]
    gen_seconds = perf_counter() - t
    sets = [*old, replay, bank]
    old_targets = [logits(base, x) for x, _ in old]
    optimizer, rng = opt(model), generator(seed + 500)
    for i in range(SLEEP):
        mixed_step(model, optimizer, sets, i, rng, old_targets=old_targets)
    small = copy.deepcopy(model)
    resize_mlp(small, 256)
    optimizer, rng = opt(small), generator(seed + 600)
    for i in range(COMPRESS):
        mixed_step(small, optimizer, sets, i, rng, teacher=model)
    return small, perf_counter() - start, bank, gen_seconds


def compact(base, data, prepared, pool, seed, mode, shared, charge, budget):
    indices, old, replay = prepared
    start = perf_counter()
    model = copy.deepcopy(base)
    train_wake(model, data, indices)
    if mode == "shared":
        bank = shared
    elif mode == "dream":
        bank = proposals(model, "dream", pool, seed + 400)[0]
    else:
        bank = replay
    sets = [*old, replay, bank]
    for length, offset in ((SLEEP, 500), (COMPRESS, 600)):
        optimizer, rng = opt(model), generator(seed + offset)
        for i in range(length):
            mixed_step(model, optimizer, sets, i, rng)
    elapsed = perf_counter() - start + charge
    matched_steps = copy.deepcopy(model)
    start = perf_counter()
    extra = 0
    # Complete the four-task sampling pattern before checking the clock.
    while elapsed + perf_counter() - start < budget:
        for i in range(4):
            mixed_step(model, optimizer, sets, i, rng)
        extra += 4
    return matched_steps, model, elapsed + perf_counter() - start, extra


def trial(split_seed, seed, order):
    real, pool, audit = partition(split_seed)
    torch.manual_seed(seed)
    base = TinyTransformer(**CONFIG)
    batched(base, real, 420, seed + 100, TASKS[:2])
    args = base, real["closest"], prepare(real, seed), pool, seed
    records = {}
    def record(name, model, seconds, steps):
        assert count(model) == 108800
        scores = measure(model, audit)
        records[name] = dict(audit=scores, macro=mean(scores.values()), seconds=seconds, steps=steps)

    sources = ["dream", "uniform", "replay"]
    for source in sources[order % 3:] + sources[:order % 3]:
        model, seconds, bank, gen_seconds = cycle(*args, source)
        record("cycle_" + source, model, seconds, WAKE + SLEEP + COMPRESS)
        if source == "dream":
            shared, charge, budget = bank, gen_seconds, seconds
    modes = ["replay", "shared", "dream"]
    for mode in modes[order % 3:] + modes[:order % 3]:
        fixed, model, seconds, extra = compact(*args, mode, shared, charge if mode == "shared" else 0, budget)
        record("small_" + mode + "_288", fixed, None, WAKE + SLEEP + COMPRESS)
        record("small_" + mode, model, seconds, WAKE + SLEEP + COMPRESS + extra)
    return dict(split=split_seed, seed=seed, shared_generation_seconds=charge, arms=records)


if __name__ == "__main__":
    torch.set_num_threads(2)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for j, split_seed in enumerate(SPLITS):
        for k, seed in enumerate(SEEDS):
            target = OUTPUT / f"{split_seed}-{seed}.json"
            if target.exists():
                continue
            result = trial(split_seed, seed, j * len(SEEDS) + k)
            tmp = target.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, indent=2), encoding="utf-8")
            tmp.replace(target)
            print(f"Completed split {split_seed}, seed {seed}", flush=True)
