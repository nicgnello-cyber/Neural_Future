"""Weights that grow like a crystal: no gradient, no optimizer. Every weight of a small network changes by the same
tiny learned local rule, which sees only the activity of the two neurons it connects, the verifier's verdict on the
answer (right or wrong, never the right answer), its own value and the mean of its neighbouring weights (neurons
sit on a line, inputs are ordered by digit value, so neighbours mean something). The rule is evolved (OpenAI-ES):
the fitness of a rule is how well networks grown by it from random weights solve max, min and (a+b) mod 10 on
digit pairs. The real question is transfer: does the evolved rule also grow networks for tasks it never saw?

Run from the project root:  python -m experiments.crystal --output runs/crystal
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

TRAIN_TASKS = {"max": lambda a, b: torch.maximum(a, b), "min": lambda a, b: torch.minimum(a, b),
               "add10": lambda a, b: (a + b) % 10}
HELD_OUT_TASKS = {"sub10": lambda a, b: (a - b) % 10, "mul10": lambda a, b: (a * b) % 10,
                  "absdiff": lambda a, b: (a - b).abs()}
FEATURES, HIDDEN_RULE = 6, 8


def problems(device):
    a, b = torch.meshgrid(torch.arange(10), torch.arange(10), indexing="ij")
    a, b = a.flatten().to(device), b.flatten().to(device)
    x = torch.cat([torch.nn.functional.one_hot(a, 10), torch.nn.functional.one_hot(b, 10)], 1).float()
    return a, b, x


def neighbours(w):
    """Mean of the up to four neighbouring weights in the (out, in) grid of every matrix in the batch."""
    pad = torch.nn.functional.pad(w, (1, 1, 1, 1))
    s = pad[..., :-2, 1:-1] + pad[..., 2:, 1:-1] + pad[..., 1:-1, :-2] + pad[..., 1:-1, 2:]
    ones = torch.nn.functional.pad(torch.ones_like(w), (1, 1, 1, 1))
    n = ones[..., :-2, 1:-1] + ones[..., 2:, 1:-1] + ones[..., 1:-1, :-2] + ones[..., 1:-1, 2:]
    return s / n


def rule_delta(theta, pre, post, reward, w, use_neighbours):
    """theta: (N, D) rules; pre: (N, B, I); post: (N, B, O); reward: (N, B); w: (N, O, I) -> dW (N, O, I)."""
    n, b = reward.shape
    w1 = theta[:, :FEATURES * HIDDEN_RULE].view(n, FEATURES, HIDDEN_RULE)
    b1 = theta[:, FEATURES * HIDDEN_RULE:FEATURES * HIDDEN_RULE + HIDDEN_RULE]
    w2 = theta[:, FEATURES * HIDDEN_RULE + HIDDEN_RULE:-1]
    b2 = theta[:, -1]
    nb = neighbours(w) if use_neighbours else torch.zeros_like(w)
    o, i = w.shape[1:]
    p = pre[:, :, None, :].expand(n, b, o, i)
    q = post[:, :, :, None].expand(n, b, o, i)
    f = torch.stack([p, q, p * q, reward[:, :, None, None].expand(n, b, o, i),
                     w[:, None].expand(n, b, o, i), nb[:, None].expand(n, b, o, i)], -1)
    h = torch.tanh(torch.einsum("nboif,nfh->nboih", f, w1) + b1[:, None, None, None])
    return (torch.einsum("nboih,nh->nboi", h, w2) + b2[:, None, None, None]).mean(1)


def life(theta, task, args, gen, use_neighbours, rule="evolved"):
    """Grow N networks (one per rule) from random weights on one task; return final accuracy per network."""
    a, b, x = problems(args.device)
    y = task(a, b)
    n = theta.shape[0] if theta is not None else args.lives
    w1 = torch.randn(n, args.hidden, 20, device=args.device, generator=gen) * 0.3
    w2 = torch.randn(n, 10, args.hidden, device=args.device, generator=gen) * 0.3
    for _ in range(args.steps):
        idx = torch.randint(0, 100, (n, args.batch), device=args.device, generator=gen)
        xb, yb = x[idx], y[idx]
        h = torch.tanh(torch.einsum("noi,nbi->nbo", w1, xb))
        logits = torch.einsum("noi,nbi->nbo", w2, h)
        act = torch.multinomial(torch.softmax(logits, -1).view(-1, 10), 1, generator=gen).view(n, -1)
        reward = (act == yb).float() * 2 - 1  # the verifier: right or wrong, never the answer
        fired = torch.nn.functional.one_hot(act, 10).float()
        if rule == "backprop":  # reference: ordinary supervised gradient step with the true labels
            w1.requires_grad_(True); w2.requires_grad_(True)
            hh = torch.tanh(torch.einsum("noi,nbi->nbo", w1, xb))
            loss = torch.nn.functional.cross_entropy(torch.einsum("noi,nbi->nbo", w2, hh).reshape(-1, 10),
                                                     yb.reshape(-1), reduction="sum") / args.batch
            g1, g2 = torch.autograd.grad(loss, [w1, w2])
            w1, w2 = (w1 - args.eta * 10 * g1).detach(), (w2 - args.eta * 10 * g2).detach()
            continue
        if rule == "hebbian":  # reference: reward-modulated Hebbian rule, no learning of the rule
            d2 = torch.einsum("nb,nbo,nbi->noi", reward, fired, h) / args.batch
            d1 = torch.einsum("nb,nbo,nbi->noi", reward, h, xb) / args.batch
        else:
            d2 = rule_delta(theta[:, :theta.shape[1] // 2], h, fired, reward, w2, use_neighbours)
            d1 = rule_delta(theta[:, theta.shape[1] // 2:], xb, h, reward, w1, use_neighbours)
        w2 = (w2 + args.eta * d2).clamp(-3, 3)
        w1 = (w1 + args.eta * d1).clamp(-3, 3)
    with torch.no_grad():
        logits = torch.einsum("noi,nbi->nbo", w2, torch.tanh(torch.einsum("noi,bi->nbo", w1, x)))
    return (logits.argmax(-1) == y).float().mean(1)


def evolve(args, use_neighbours, log):
    d_layer = FEATURES * HIDDEN_RULE + HIDDEN_RULE + HIDDEN_RULE + 1
    gen = torch.Generator(device=args.device).manual_seed(args.seed)
    mean = torch.zeros(2 * d_layer, device=args.device)
    adam_m, adam_v = torch.zeros_like(mean), torch.zeros_like(mean)
    start = time.perf_counter()
    for g in range(1, args.generations + 1):
        eps = torch.randn(args.population // 2, mean.numel(), device=args.device, generator=gen)
        eps = torch.cat([eps, -eps])
        theta = mean + args.sigma * eps
        fitness = torch.stack([life(theta, task, args, gen, use_neighbours) for task in TRAIN_TASKS.values()]).mean(0)
        ranks = torch.empty_like(fitness)
        ranks[fitness.argsort()] = torch.linspace(-0.5, 0.5, len(fitness), device=args.device)
        grad = (ranks[:, None] * eps).sum(0) / (len(fitness) * args.sigma)
        adam_m = 0.9 * adam_m + 0.1 * grad
        adam_v = 0.999 * adam_v + 0.001 * grad ** 2
        mean = mean + args.es_lr * (adam_m / (1 - 0.9 ** g)) / ((adam_v / (1 - 0.999 ** g)).sqrt() + 1e-8)
        if g % 10 == 0 or g == 1:
            score = torch.stack([life(mean[None].expand(args.lives, -1), t, args, gen, use_neighbours)
                                 for t in TRAIN_TASKS.values()]).mean().item()
            log.append(dict(neighbours=use_neighbours, generation=g, population_best=fitness.max().item(),
                            population_mean=fitness.mean().item(), mean_rule=score,
                            seconds=time.perf_counter() - start))
            print(f"{'crystal' if use_neighbours else 'local'} gen {g}: mean rule {score:.3f}, "
                  f"population best {fitness.max().item():.3f} ({time.perf_counter() - start:.0f}s)", flush=True)
    return mean


def transfer(theta, args, use_neighbours, rule):
    gen = torch.Generator(device=args.device).manual_seed(args.seed + 1)
    out = {}
    for name, task in {**TRAIN_TASKS, **HELD_OUT_TASKS}.items():
        t = None if theta is None else theta[None].expand(args.lives, -1)
        out[name] = life(t, task, args, gen, use_neighbours, rule).mean().item()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--output", required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    # Sized so that one ES generation takes ~2 s on a 3050 (the first sizing took 20 s per generation).
    for key, default in (("seed", 1), ("generations", 200), ("population", 64), ("steps", 100), ("batch", 16),
                         ("hidden", 24), ("lives", 32)):
        p.add_argument("--" + key, type=int, default=default)
    for key, default in (("sigma", 0.1), ("es-lr", 0.03), ("eta", 0.05)):
        p.add_argument("--" + key, type=float, default=default)
    args = p.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    log, results = [], {}
    for use_neighbours in (True, False):  # the crystal, and the same rule blind to its neighbours
        theta = evolve(args, use_neighbours, log)
        name = "crystal" if use_neighbours else "local"
        results[name] = transfer(theta, args, use_neighbours, "evolved")
        torch.save(theta.cpu(), out / f"{name}_rule.pt")
    results["hebbian"] = transfer(None, args, False, "hebbian")
    results["backprop (labels + gradient)"] = transfer(None, args, False, "backprop")
    chance = {n: 0.1 for n in {**TRAIN_TASKS, **HELD_OUT_TASKS}}
    results["chance"] = chance
    (out / "crystal.json").write_text(json.dumps(dict(args=vars(args), log=log, results=results), indent=2))
    print("\nAccuracy after growing from random weights (train tasks: max, min, add10; held out: sub10, mul10, "
          "absdiff)")
    for name, r in results.items():
        print(f"{name:30s} " + " ".join(f"{t} {v:.2f}" for t, v in r.items()))


if __name__ == "__main__":
    main()
