"""Baldwinian genome: a small genome is meta-trained so that the network it grows learns new rules fast and
forgets little. It stores no task: every mini-life draws fresh digit rules on the meta symbols a..h (permute the
three digits of a, then substitute every digit through a secret table), learned one after another without rehearsal, and the genome is rewarded for what the network still knows
of all of them at the end (first-order MAML through the generated weights). The 20 tasks of the suite are never
seen here. The output is a birth network for `math_mini --meta-vocab --birth`.

Control (`--mode pretrain`): a normal network trained on the very same stream of mini-lives, with no meta
objective. It separates "learned to learn" from "has already seen arithmetic".

Run from the project root:
  python -m experiments.baldwin --mode genome   --output runs/births/baldwin.pt
  python -m experiments.baldwin --mode pretrain --output runs/births/pretrained.pt
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.func import functional_call

from experiments import math_mini as mm


def draw_rules(k, gen):
    """k digit rules on distinct meta symbols: a permutation of the 3 digit positions and a substitution table.
    (A first version used (p*a + q*b + r) mod M: no network learned it within a mini-life, so the genome got no
    signal in 400 lives, runs/births/baldwin_v1.json.)"""
    syms = [mm.META_SYMBOLS[i] for i in torch.randperm(len(mm.META_SYMBOLS), generator=gen)[:k].tolist()]
    return [(sym, torch.randperm(3, generator=gen).tolist(), torch.randperm(10, generator=gen).tolist())
            for sym in syms]


def batch(rules, n, gen, device):
    """n problems split evenly across rules: "<sym>abc,0=<reversed answer>", a written with 3 digits."""
    texts = []
    for i in range(n):
        sym, perm, table = rules[i % len(rules)]
        digits = f"{int(torch.randint(0, 1000, (1,), generator=gen)):03d}"
        out = "".join(str(table[int(digits[j])]) for j in perm)
        texts.append(f"{sym}{digits},0={out[::-1]}")
    raw = mm.RawRows(texts, device)
    return mm.tensors([(raw, torch.arange(n))], device)


def loss_of(net, weights, x, y, ans):
    """Loss on the answer only: the operand digits are random, and their irreducible loss (0.69 in the pilot)
    drowned the meta-gradient in the first digit-rule run."""
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        logits = functional_call(net, weights, (x,), {"all_positions": True}).float()
    return F.cross_entropy(logits[ans], y[ans]), logits


def exact(logits, y, ans):
    return float(((logits.argmax(-1) == y) | ~ans).all(1).float().mean())


def life(net, start, rules, args, gen):
    """Learn the rules one after another from the weights `start`, with a share life_replay of every batch
    rehearsing the rules already met (0 = none); return the final weights."""
    weights = {n: w.detach().clone().requires_grad_() for n, w in start.items()}
    opt = torch.optim.AdamW(list(weights.values()), lr=args.inner_lr, weight_decay=0.0)
    for i, rule in enumerate(rules):
        n_old = round(args.batch * args.life_replay) if i else 0
        for _ in range(args.inner_steps):
            x, y, ans = batch([rule], args.batch - n_old, gen, args.device)
            if n_old:
                x, y, ans = (torch.cat(pair) for pair in zip((x, y, ans), batch(rules[:i], n_old, gen, args.device)))
            loss, _ = loss_of(net, weights, x, y, ans)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(weights.values()), 1.0)
            opt.step()
    return weights


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mode", choices=["genome", "init", "pretrain", "pilot"], required=True,
                   help="genome: meta-train a genome; init: meta-train the birth weights of a normal network")
    p.add_argument("--output", required=True)
    p.add_argument("--scale", choices=mm.SCALES, default="proto")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=1)
    for key, default in (("lives", 400), ("rules", 3), ("inner-steps", 40), ("batch", 64)):
        p.add_argument("--" + key, type=int, default=default)
    for key, default in (("inner-lr", 1e-3), ("outer-lr", 1e-3), ("life-replay", 0.0)):
        p.add_argument("--" + key, type=float, default=default)
    args = p.parse_args()
    mm.configure("twenty", meta=True)
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(mm.hash_seed(args.seed, "baldwin", args.mode))
    margs = argparse.Namespace(scale=args.scale, device=args.device, birth=None)
    net = mm.new_model(margs, args.seed)
    genome = mm.Genome(net).bind(net).to(args.device) if args.mode == "genome" else None
    if args.mode == "pilot":  # learnability: can a network from scratch learn one rule within a mini-life?
        rule = draw_rules(1, gen)
        weights = {n: w.detach().clone().requires_grad_() for n, w in net.named_parameters()}
        opt = torch.optim.AdamW(list(weights.values()), lr=args.inner_lr, weight_decay=0.0)
        for step in range(1, args.inner_steps + 1):
            x, y, ans = batch(rule, args.batch, gen, args.device)
            loss, _ = loss_of(net, weights, x, y, ans)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step % 10 == 0:
                with torch.no_grad():
                    x, y, ans = batch(rule, 512, gen, args.device)
                    _, logits = loss_of(net, weights, x, y, ans)
                print(f"pilot step {step}: loss {float(loss):.3f}, exact {exact(logits, y, ans):.3f}", flush=True)
        return
    params = list(genome.parameters()) if genome is not None else list(net.parameters())
    outer = torch.optim.AdamW(params, lr=args.outer_lr, weight_decay=0.0)
    log, start_time = [], time.perf_counter()
    for k in range(1, args.lives + 1):
        for group in outer.param_groups:  # warmup, then cosine to 10%
            group["lr"] = args.outer_lr * min(1, k / 20) * (0.1 + 0.45 * (1 + math.cos(math.pi * k / args.lives)))
        rules = draw_rules(args.rules, gen)
        if args.mode in ("genome", "init"):
            born = genome.express() if genome is not None else dict(net.named_parameters())
            final = life(net, born, rules, args, gen)
            x, y, ans = batch(rules, args.batch * 2, gen, args.device)
            loss, logits = loss_of(net, final, x, y, ans)
            grads = torch.autograd.grad(loss, [final[n] for n in born])
            outer.zero_grad(set_to_none=True)
            torch.autograd.backward([born[n] for n in born], grads)  # first-order MAML through the genome
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            outer.step()
        else:  # control: the same lives, ordinary training of one network that is never reset
            current = dict(net.named_parameters())
            final = life(net, current, rules, args, gen)
            with torch.no_grad():
                for n, w in current.items():
                    w.copy_(final[n])
            x, y, ans = batch(rules, args.batch * 2, gen, args.device)
            loss, logits = loss_of(net, dict(net.named_parameters()), x, y, ans)
            outer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            outer.step()
        if k % 20 == 0 or k == 1:
            log.append(dict(life=k, end_of_life_loss=float(loss), end_of_life_exact=exact(logits, y, ans),
                            seconds=time.perf_counter() - start_time))
            print(f"{args.mode} life {k}: loss {float(loss):.3f}, exact on all {args.rules} rules "
                  f"{log[-1]['end_of_life_exact']:.3f} ({log[-1]['seconds']:.0f}s)", flush=True)
    if genome is not None:
        with torch.no_grad():
            for n, w in net.named_parameters():
                w.copy_(genome.express()[n])
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in net.state_dict().items()}, out)
    steps = args.lives * (args.rules * args.inner_steps + 1)
    out.with_suffix(".json").write_text(json.dumps(dict(
        args=vars(args), log=log, gradient_steps=steps,
        stored_parameters=mm.parameters(genome) if genome is not None else mm.parameters(net)), indent=2))


if __name__ == "__main__":
    main()
