"""A lineage of networks that die every night: only verified dreams cross from one generation to the next.

Generation 0 is born from scratch and learns the 20 tasks from real 3-digit data. Every night the parent attempts
many problems, including problems longer than anything it was taught (the longest length grows by one digit per
generation, up to --max-len); the verifier keeps only those the parent answered correctly (it discards, it never
corrects); the parent dies; a newborn learns from scratch from at most --dreams-per-task of those dreams and
nothing else. Rules survive the bottleneck better than memorised cases, and whatever the parent gets right
beyond its data can be inherited and extended by the next generation.

Control (--mode live): the same loop, but the parent never dies and keeps training on its own verified dreams.

Run from the project root:
  python -m experiments.lineage --mode die  --output runs/lineage/die
  python -m experiments.lineage --mode live --output runs/lineage/live
"""
import argparse
import json
import time
from pathlib import Path
from statistics import mean

import torch

from experiments import math_mini as mm


def held_out(tasks):
    """(name, a, b) of every held-out 3-digit problem, so that no dream ever leaks the test."""
    out = set()
    for name, task in tasks.items():
        for row in task.held:
            a, b = divmod(row, len(task.rb))
            out.add((name, a + task.ra.start, b + task.rb.start))
    return out


@torch.no_grad()
def verified(model, task, texts, args):
    """The texts whose answer the model gets exactly right (teacher-forced exact match = greedy decoding)."""
    keep = []
    for i in range(0, len(texts), 1024):
        chunk = texts[i:i + 1024]
        raw = mm.RawRows(chunk, args.device)
        x, y, ans = mm.tensors([(raw, torch.arange(len(chunk)))], args.device)
        with mm.amp_ctx(args):
            pred = model(x, all_positions=True).argmax(-1)
        ok = ((pred == y) | ~ans).all(1).tolist()
        keep += [t for t, good in zip(chunk, ok) if good]
    return keep


def dream_night(model, tasks, args, gen, generation, avoid):
    """The parent's verified dreams, at most dreams_per_task per task, lengths 1..current maximum."""
    model.eval()
    lengths = list(range(1, min(args.max_len, 3 + generation) + 1))
    bank, by_length = {}, {}
    for name, task in tasks.items():
        texts = sorted(set(mm.long_texts(task, args.candidates_per_task, lengths, gen, avoid)))
        good = verified(model, task, texts, args)
        order = torch.randperm(len(good), generator=gen).tolist()[:args.dreams_per_task]
        bank[name] = [good[i] for i in order]
        for t in bank[name]:
            d = len(t[1:t.index(",")])
            by_length[d] = by_length.get(d, 0) + 1
    model.train()
    return bank, dict(sorted(by_length.items()))


def train(model, sampler, steps, args):
    trainer = mm.Trainer(model, args, steps)
    for _ in range(steps):
        trainer.step(model, sampler())


def evaluate(model, tasks, args):
    test = mm.accuracy(model, {t: (tasks[t], tasks[t].test) for t in mm.ORDER}, args)
    long = {d: mean(mm.accuracy(model, sets, args).values()) for d, sets in args.long_sets.items()}
    return dict(digits_3=mean(test.values()), **{f"digits_{d}": v for d, v in long.items()}, per_task_3=test)


def save(out, args, log):
    keep = {k: v for k, v in vars(args).items() if k not in ("long_sets", "long_avoid")}
    (out / "lineage.json").write_text(json.dumps(dict(args=keep, log=log), indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mode", choices=["die", "live"], required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--scale", choices=mm.SCALES, default="proto")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    for key, default in (("seed", 1), ("generations", 8), ("steps", 8000), ("dreams-per-task", 1000),
                         ("candidates-per-task", 10000), ("max-len", 6), ("batch", 128), ("warmup", 100),
                         ("split-seed", 20261121)):
        p.add_argument("--" + key, type=int, default=default)
    p.add_argument("--lr", type=float, default=5e-4)
    args = p.parse_args()
    args.amp, args.long = args.device == "cuda", True
    mm.configure("twenty", ctx=24)
    tasks = mm.load_tasks(args)  # also builds args.long_sets (4 and 5 digits) and args.long_avoid
    avoid = args.long_avoid | held_out(tasks)
    gen = torch.Generator().manual_seed(mm.hash_seed(args.seed, "lineage", args.mode))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    log = []

    def real_batch():
        counts = mm.allocate(args.batch, mm.ORDER)
        return [(tasks[t], mm.pick(tasks[t].train, counts[t], gen)) for t in mm.ORDER if counts[t]]

    start = time.perf_counter()
    model = mm.new_model(args, mm.hash_seed(args.seed, "generation", 0))
    train(model, real_batch, args.steps, args)
    log.append(dict(generation=0, **evaluate(model, tasks, args), seconds=time.perf_counter() - start))
    print(f"gen 0: {log[-1]['digits_3']:.3f} / {log[-1]['digits_4']:.3f} / {log[-1]['digits_5']:.3f}", flush=True)
    for g in range(1, args.generations + 1):
        bank, by_length = dream_night(model, tasks, args, gen, g, avoid)
        raws = {t: mm.RawRows(texts, args.device) for t, texts in bank.items() if texts}
        if not raws:  # the parent got nothing right: no culture is left to transmit
            log.append(dict(generation=g, extinct=True, seconds=time.perf_counter() - start))
            print(f"gen {g}: extinct", flush=True)
            break

        def dream_batch():
            counts = mm.allocate(args.batch, list(raws))
            return [(raws[t], mm.pick(torch.arange(len(raws[t].ids)), counts[t], gen)) for t in raws if counts[t]]

        if args.mode == "die":  # the parent dies; a newborn learns only from the dreams
            model = mm.new_model(args, mm.hash_seed(args.seed, "generation", g))
        train(model, dream_batch, args.steps, args)
        log.append(dict(generation=g, dreams=sum(map(len, bank.values())), dreams_by_length=by_length,
                        **evaluate(model, tasks, args), seconds=time.perf_counter() - start))
        print(f"gen {g}: {log[-1]['digits_3']:.3f} / {log[-1]['digits_4']:.3f} / {log[-1]['digits_5']:.3f} "
              f"dreams {log[-1]['dreams']} by length {by_length}", flush=True)
        save(out, args, log)
    save(out, args, log)


if __name__ == "__main__":
    main()
