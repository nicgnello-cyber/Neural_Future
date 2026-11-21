"""Budgeted wake/sleep updates and measurements shared by every experimental arm."""
import math
import random
from contextlib import nullcontext

import torch
import torch.nn.functional as F

from .data import batch_at, stratified_indices


BOUNDS = {"lr": (0.00005, 0.003), "tau": (0.015, 1.15), "replay": (0.1, 0.85),
          "kd": (0.035, 0.9), "temperature": (1., 5.)}


def offspring(parent, strategy, rng):
    if strategy == "fixed":
        return parent.copy()
    child = {}
    for key, (low, high) in BOUNDS.items():
        if strategy == "random":
            value = math.exp(rng.uniform(math.log(low), math.log(high)))
        else:
            value = parent[key] * math.exp(rng.uniform(-0.45, 0.45))
        child[key] = min(high, max(low, value))
    return child


def forward(model, x, lm, checkpoint=False):
    return model(x, all_positions=lm, checkpoint_blocks=checkpoint)


@torch.no_grad()
def evaluate(model, data, tasks, split, args):
    model.eval()
    metrics = {}
    for task in tasks:
        ds = data[task][split]
        total = correct = rare_total = rare_correct = 0
        loss = rare_loss = 0.
        rare_ids = torch.tensor(args.rare_ids[task], device=args.device)
        for start in range(0, len(ds), args.batch):
            x, y = batch_at(ds, list(range(start, min(start + args.batch, len(ds)))))
            y = y.to(args.device).reshape(-1)
            logits = forward(model, x.to(args.device), args.lm).float().reshape(len(y), -1)
            losses = F.cross_entropy(logits, y, reduction="none")
            matches = logits.argmax(-1) == y
            rare = torch.isin(y, rare_ids)
            loss += losses.sum().item()
            correct += matches.sum().item()
            rare_total += rare.sum().item()
            rare_correct += matches[rare].sum().item()
            rare_loss += losses[rare].sum().item()
            total += (y != -100).sum().item()
        nll = loss / total
        metrics[task] = dict(nll=nll, accuracy=correct / total, targets=total,
                             score=-nll if args.lm else correct / total)
        metrics[task]["rare_targets"] = rare_total
        metrics[task]["rare_score"] = ((-rare_loss if args.lm else rare_correct) / rare_total
                                       if rare_total else None)
        if args.lm:
            metrics[task]["byte_perplexity"] = math.exp(min(nll, 700))
    return metrics


def probe_batches(data, tasks, args, seed):
    for task in tasks:
        ds = data[task]["train"]
        indices = stratified_indices(ds, args.probe, seed)
        for start in range(0, len(indices), args.batch):
            x, y = batch_at(ds, indices[start:start + args.batch])
            yield x.to(args.device), (y != -100).to(args.device) if args.lm else None


@torch.no_grad()
def teacher_cache(model, data, old, args, seed):
    """Bounded replay memory per protected domain, cached in batches on CPU."""
    memory = {}
    model.eval()
    for task in old:
        ds = data[task]["train"]
        indices = stratified_indices(ds, args.memory, seed)
        logits = []
        for start in range(0, len(indices), args.batch):
            x, _ = batch_at(ds, indices[start:start + args.batch])
            logits.append(forward(model, x.to(args.device), args.lm).cpu())
        memory[task] = (indices, torch.cat(logits))
    return memory


def train_phase(model, data, current, args, optimizer, genes, steps, seed, memory=None, current_teacher=None):
    rng = random.Random(seed)
    effective = args.batch * args.accum
    old = list(memory or {})
    replay = genes["replay"] if old else 0
    counts = {task: 0 for task in [*old, current]}
    target_counts = counts.copy()
    loss_sum = kd_sum = 0.
    seen_targets = replay_targets = input_tokens = teacher_cursor = updates = 0
    # Gradient scaling is needed only for FP16 CUDA training.
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)
    model.train()
    for step in range(steps):
        # Cumulative rounding also works with micro-batch one.
        n_old = round((step + 1) * effective * replay) - round(step * effective * replay)
        rows = []
        for _ in range(n_old):
            task = old[teacher_cursor % len(old)]
            teacher_cursor += 1
            indices, cached = memory[task]
            i = rng.randrange(len(indices))
            rows.append((task, *data[task]["train"][indices[i]], cached[i]))
        ds = data[current]["train"]
        for _ in range(effective - n_old):
            if current_teacher is None:
                rows.append((current, *ds[rng.randrange(len(ds))], None))
            else:
                indices, cached = current_teacher
                i = rng.randrange(len(indices))
                rows.append((current, *ds[indices[i]], cached[i]))
        # Old rows precede current rows, including across accumulation boundaries.
        targets = sum(int((y != -100).sum()) for _, _, y, _ in rows)
        kd_targets = sum(int((y != -100).sum()) for _, _, y, teacher in rows if teacher is not None)
        optimizer.zero_grad(set_to_none=True)
        for start in range(0, effective, args.batch):
            group = rows[start:start + args.batch]
            for task, x_row, y_row, _ in group:
                counts[task] += 1
                target_counts[task] += int((y_row != -100).sum())
                input_tokens += x_row.numel()
            x = torch.stack([r[1] for r in group]).to(args.device)
            y = torch.stack([r[2] for r in group]).to(args.device)
            with torch.autocast("cuda", dtype=torch.float16) if args.amp else nullcontext():
                logits = forward(model, x, args.lm, args.checkpoint_blocks)
            logits = logits.float()
            ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
            loss = ce / targets
            loss_sum += ce.detach().item()
            cached = [r[3] for r in group if r[3] is not None]
            if cached and genes["kd"] > 0:
                mask = y[:len(cached)] != -100
                teacher = torch.stack(cached).to(args.device)[mask]
                temp = genes["temperature"]
                student = logits[:len(cached)][mask] / temp
                kl = F.kl_div(F.log_softmax(student, -1), F.softmax(teacher / temp, -1),
                              reduction="sum") * temp**2
                loss = loss + genes["kd"] * kl / kd_targets
                kd_sum += kl.detach().item()
            scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=not args.amp)
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        updates += int(scaler.get_scale() >= scale)
        seen_targets += targets
        replay_targets += kd_targets
    return dict(steps=steps, optimizer_updates=updates, examples=counts, targets=target_counts,
                input_tokens=input_tokens, distilled_targets=replay_targets, nll=loss_sum / max(1, seen_targets),
                distillation_kl=kd_sum / max(1, replay_targets))

