"""Evolve how the student learns, rewarding understanding instead of fitting.

The learning rule is an Adam-like update with evolvable knobs (learning rate, the two moment decays, weight decay,
gradient noise) plus a tiny per-weight correction network that sees g/sqrt(v), m/sqrt(v) and the weight. It starts
exactly as AdamW. A rule's fitness is the exam score of a tiny student of the school (written column method,
squared paper, soft ruler, which only half generalises) on numbers LONGER than anything it studied, after a short
life. Evolution (OpenAI-ES, common random numbers within a generation) therefore looks for a way of learning that
favours understanding. The reference is AdamW with its best learning rate, chosen on the same fitness.

Run from the project root:  python -m experiments.evolve_school --output runs/evolve-school
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments import school as sc

KNOBS = 6  # log lr, logit beta1, logit beta2, log weight decay, log noise, correction scale
HIDDEN = 4
DIM = KNOBS + 3 * HIDDEN + HIDDEN + HIDDEN + 1


def adamw_theta(lr=1e-3):
    theta = torch.zeros(DIM)
    theta[:KNOBS] = torch.tensor([math.log(lr), math.log(0.9 / 0.1), math.log(0.999 / 0.001), math.log(0.01),
                                  -10.0, 0.0])
    return theta


def student_args(args):
    return argparse.Namespace(width=args.width, depth=args.depth, heads=4, abacus=True, trace=True, ruler=True,
                              hard_ruler=False, columns=64, max_len=200, steps=args.life, train_len=args.train_len,
                              batch=args.batch, hard=0.0, ops="+", max_offset=20, device=args.device)


@torch.no_grad()
def exam_score(model, sargs, lengths, size, seed):
    gen = torch.Generator().manual_seed(seed)
    model.eval()
    scores = []
    for length in lengths:
        problems = [sc.problem("+", length, length, gen) for _ in range(size)]
        x, y = sc.batch(problems, sargs, [0] * size, sargs.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=sargs.device == "cuda"):
            pred = model(**x).argmax(-1)
        scores.append(float(((pred == y) | (y == -100)).all(1).float().mean()))
    model.train()
    return scores


def live(theta, args, seed, life=None):
    """One student's life under the learning rule theta; returns its exam scores on longer numbers."""
    sargs = student_args(args)
    sargs.steps = life or args.life
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = sc.Student(sargs).to(args.device)
    params = [p for n, p in model.named_parameters() if not n.startswith("pos.")]  # unused with squared paper
    flat = torch.nn.utils.parameters_to_vector(params).detach()  # every weight in one vector: one update per step
    m, v = torch.zeros_like(flat), torch.zeros_like(flat)
    t = theta.to(args.device)
    lr0, b1, b2 = t[0].exp(), torch.sigmoid(t[1]), torch.sigmoid(t[2])
    wd, noise, alpha = t[3].exp(), t[4].exp(), t[5]
    w1 = t[KNOBS:KNOBS + 3 * HIDDEN].view(3, HIDDEN)
    c1 = t[KNOBS + 3 * HIDDEN:KNOBS + 4 * HIDDEN]
    w2, c2 = t[KNOBS + 4 * HIDDEN:KNOBS + 5 * HIDDEN], t[-1]
    use_correction, use_noise = bool(alpha != 0), bool(noise > 1e-4)  # the AdamW start uses neither
    noise_gen = torch.Generator(device=args.device).manual_seed(seed)
    for step in range(1, sargs.steps + 1):
        problems, offsets = sc.lesson(step, sargs, gen)
        x, y = sc.batch(problems, sargs, offsets, args.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.device == "cuda"):
            logits = model(**x).float()
        loss = F.cross_entropy(logits.reshape(-1, sc.VOCAB), y.reshape(-1), ignore_index=-100)
        g = torch.cat([gi.reshape(-1) for gi in torch.autograd.grad(loss, params)])
        lr = lr0 * min(1, step / 50) * (0.1 + 0.45 * (1 + math.cos(math.pi * step / sargs.steps)))
        with torch.no_grad():
            g = g * torch.clamp(1.0 / (g.norm() + 1e-8), max=1.0)  # global norm clipped at 1, as in the AdamW runs
            m.mul_(b1).add_((1 - b1) * g)
            v.mul_(b2).add_((1 - b2) * g * g)
            denom = (v / (1 - b2 ** step)).sqrt() + 1e-8
            upd = m / (1 - b1 ** step) / denom
            if use_correction:
                feats = torch.stack([g / denom, upd, flat], -1)
                upd = upd + alpha * (torch.tanh(feats @ w1 + c1) @ w2 + c2)
            upd = upd + wd * flat
            if use_noise:
                upd = upd + noise * torch.randn(flat.shape, device=flat.device, generator=noise_gen)
            flat.sub_(lr * upd)
            torch.nn.utils.vector_to_parameters(flat, params)
    return exam_score(model, sargs, range(args.train_len + 1, args.train_len + 1 + args.exam_span), args.exam_size,
                      seed + 999)


def fitness(theta, args, seed):
    return sum(live(theta, args, seed)) / args.exam_span


def fitness_job(job):
    theta, args, seed = job
    return fitness(theta, args, seed)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--output", required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    for key, default in (("seed", 1), ("generations", 20), ("population", 12), ("life", 400), ("workers", 4), ("batch", 64),
                         ("width", 64), ("depth", 2), ("train-len", 4), ("exam-span", 6), ("exam-size", 64)):
        p.add_argument("--" + key, type=int, default=default)
    for key, default in (("sigma", 0.1), ("es-lr", 0.05)):
        p.add_argument("--" + key, type=float, default=default)
    args = p.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    start, log = time.perf_counter(), dict(adamw={}, evolution=[])
    # A tiny student keeps the GPU waiting on kernel launches, so several lives run side by side.
    pool = ProcessPoolExecutor(max_workers=args.workers)
    evaluate = lambda jobs: list(pool.map(fitness_job, jobs))
    # Reference: AdamW with its best learning rate on the same fitness (three lives each).
    for lr in (3e-4, 1e-3, 3e-3, 1e-2):
        log["adamw"][lr] = sum(evaluate([(adamw_theta(lr), args, 100 + k) for k in range(3)])) / 3
        print(f"adamw lr {lr}: fitness {log['adamw'][lr]:.3f} ({time.perf_counter() - start:.0f}s)", flush=True)
    best_lr = max(log["adamw"], key=log["adamw"].get)
    mean = adamw_theta(best_lr)  # evolution starts from the best AdamW
    gen = torch.Generator().manual_seed(args.seed)
    adam_m, adam_v = torch.zeros(DIM), torch.zeros(DIM)
    for g in range(1, args.generations + 1):
        eps = torch.randn(args.population // 2, DIM, generator=gen)
        eps = torch.cat([eps, -eps])
        seed = 1000 + g  # common random numbers: every rule of a generation lives the same life
        f = torch.tensor(evaluate([(mean + args.sigma * e, args, seed) for e in eps]))
        ranks = torch.empty_like(f)
        ranks[f.argsort()] = torch.linspace(-0.5, 0.5, len(f))
        grad = (ranks[:, None] * eps).sum(0) / (len(f) * args.sigma)
        adam_m = 0.9 * adam_m + 0.1 * grad
        adam_v = 0.999 * adam_v + 0.001 * grad ** 2
        mean = mean + args.es_lr * (adam_m / (1 - 0.9 ** g)) / ((adam_v / (1 - 0.999 ** g)).sqrt() + 1e-8)
        log["evolution"].append(dict(generation=g, best=float(f.max()), mean=float(f.mean()),
                                     lr=float(mean[0].exp()), seconds=time.perf_counter() - start))
        print(f"gen {g}: population mean {f.mean():.3f} best {f.max():.3f} lr {mean[0].exp():.2e} "
              f"({time.perf_counter() - start:.0f}s)", flush=True)
        torch.save(mean, out / "rule.pt")
    # Final comparison on five fresh lives: the evolved rule against the best AdamW.
    final = {}
    for name, theta in (("evolved", mean), (f"adamw lr {best_lr}", adamw_theta(best_lr))):
        short = evaluate([(theta, args, 5000 + k) for k in range(5)])
        final[name] = dict(fitness_mean=sum(short) / 5, fitness=short)
        print(f"final {name}: fitness {final[name]['fitness_mean']:.3f} {['%.2f' % s for s in short]}", flush=True)
    log["final"] = final
    (out / "evolve.json").write_text(json.dumps(log, indent=2, default=str))


if __name__ == "__main__":
    main()
