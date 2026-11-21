"""Paired training-duration by verified-sleep-dose experiment."""
import copy
import json
from pathlib import Path
from statistics import mean

import torch

from experiments.dream100 import (BATCH, COMPRESS, CONFIG, SIZE, SLEEP, TASKS, TinyTransformer,
                      count, logits, measure, opt, proposals, resize_mlp, update)
from experiments.dream100_budget import generator, mixed_step, partition, prepare, train_wake


SPLITS = (816234, 816235, 816236)
SEEDS = (49, 50)
BASE_STEPS = (420, 1680)
WAKE_STEPS = (96, 384)
ROUNDS = 4
OUTPUT = Path("runs/dream100/long")


def train_bases(real, seed):
    torch.manual_seed(seed)
    model = TinyTransformer(**CONFIG)
    optimizer = opt(model)
    rng = generator(seed + 100)
    for step in range(1, BASE_STEPS[-1] + 1):
        task = TASKS[(step - 1) % 2]
        x, y = real[task]
        ix = torch.randint(len(y), (BATCH,), generator=rng)
        update(model, optimizer, x[ix], y[ix])
        if step in BASE_STEPS:
            yield copy.deepcopy(model)


def evaluate(model, audit):
    scores = measure(model, audit)
    return dict(**scores, macro=mean(scores.values()))


def consolidate(awake, base, prepared, pool, audit, seed, source, wide):
    _, old, replay = prepared
    sleeper = copy.deepcopy(awake)
    optimizer = opt(sleeper)
    rng = generator(seed + 500)
    old_targets = [logits(base, x) for x, _ in old]
    remaining = pool.copy()
    banks, counts, results = [], [], {}
    for night in range(1, ROUNDS + 1):
        bank = replay
        if source != "replay":
            new, stats, examples = proposals(sleeper, source, remaining, seed + 400 + (night-1)*1000)
            keys = {tuple(sorted((a, b))) for a, b, _ in examples}
            assert len(keys) == SIZE and keys <= remaining
            remaining.difference_update(keys)
            banks.append(new)
            counts.append(stats)
            bank = tuple(torch.cat(tensors) for tensors in zip(*banks))
        sets = [*old, replay, bank]
        for i in range(SLEEP):
            mixed_step(sleeper, optimizer, sets, i, rng, old_targets=old_targets)
        if night in (1, ROUNDS):
            student = copy.deepcopy(sleeper)
            if wide:
                resize_mlp(student, 256)
            assert count(student) == 108800
            student_opt, student_rng = opt(student), generator(seed + 600)
            for i in range(COMPRESS):
                mixed_step(student, student_opt, sets, i, student_rng, teacher=sleeper)
            results[str(night)] = dict(final=evaluate(student, audit),
                                       before_compression=evaluate(sleeper, audit),
                                       distinct_synthetic=len(pool)-len(remaining))
    return dict(rounds=results, counts=counts)


def trial(split_seed, seed):
    real, pool, audit = partition(split_seed)
    result = dict(split=split_seed, seed=seed, training={})
    bases = train_bases(real, seed)
    for base_steps, wake_steps, base in zip(BASE_STEPS, WAKE_STEPS, bases):
        prepared = prepare(real, seed, wake_steps)
        entry = dict(base=evaluate(base, audit), arms={}, wake_steps=wake_steps)
        result["training"][str(base_steps)] = entry
        for width in (("wide", "fixed") if base_steps == BASE_STEPS[-1] else ("wide",)):
            torch.manual_seed(seed + 700)
            awake = copy.deepcopy(base)
            if width == "wide":
                resize_mlp(awake, 448)
                assert count(awake) == 158336
            train_wake(awake, real["closest"], prepared[0])
            entry[width + "_awake"] = evaluate(awake, audit)
            for source in (("replay", "uniform", "dream") if width == "wide" else ("dream",)):
                entry["arms"][width + "_" + source] = consolidate(
                    awake, base, prepared, pool, audit, seed, source, width == "wide")
        print(f"Split {split_seed}, seed {seed}, base {base_steps} complete", flush=True)
    return result


if __name__ == "__main__":
    torch.set_num_threads(2)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for split_seed in SPLITS:
        for seed in SEEDS:
            target = OUTPUT / f"{split_seed}-{seed}.json"
            if target.exists():
                continue
            result = trial(split_seed, seed)
            tmp = target.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, indent=2), encoding="utf-8")
            tmp.replace(target)
