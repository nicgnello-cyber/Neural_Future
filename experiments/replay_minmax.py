"""Paired pure-replay experiment. Run from the project root with python -m experiments.replay_minmax."""
import argparse
import copy
import json
from pathlib import Path
from statistics import mean

import torch
from torch.nn import functional as F

from neurosleep.data import load_toy
from neurosleep.model import TinyTransformer

SEEDS = [42, 43, 44, 45, 46]
SPLIT_SEED = 2026
BATCH = 32
STEPS = 160
LR = 0.001
CONFIG = dict(width=64, depth=2, heads=4, max_seq=32, vocab_size=14)


def train_step(model, optimizer, tensors, indices):
    x, y = tensors
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(x[indices]), y[indices])
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()


@torch.no_grad()
def accuracy(model, dataset):
    model.eval()
    x, y = dataset.tensors
    return (model(x).argmax(-1) == y).sum().item() / len(y)


def save_model(model, path):
    torch.save(dict(model=model.state_dict(), config=CONFIG), path)


def pretrain(data, train, folder, seed):
    torch.manual_seed(seed)
    model = TinyTransformer(**CONFIG)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    best = -1
    val = data["old"]["val"]
    for step in range(1, 601):
        indices = torch.randint(len(train["old"][1]), (BATCH,))
        train_step(model, optimizer, train["old"], indices)
        if step % 25 == 0:
            score = accuracy(model, val)
            if score > best:
                best = score
                best_step = step
                save_model(model, folder / "base.pt")
            if score >= 0.90:
                break
    model.load_state_dict(torch.load(folder / "base.pt", weights_only=True)["model"])
    return model, dict(checkpoint_step=best_step, performed_steps=step, validation=best)


def experiment(output):
    torch.set_num_threads(2)
    output.mkdir(parents=True, exist_ok=False)
    data, _, _ = load_toy(SPLIT_SEED, extended=True)
    tasks = ("old", "new")
    train = {t: tuple(torch.cat(parts) for parts in zip(data[t]["train"].tensors, data[t]["dev"].tensors))
             for t in tasks}
    # Training and test samples include both orderings, always in the same split.
    rows = []
    for seed in SEEDS:
        folder = output / str(seed)
        folder.mkdir()
        base, baseline = pretrain(data, train, folder, seed)
        generator = torch.Generator().manual_seed(2000 + seed)
        batches = torch.randint(len(train["new"][1]), (STEPS, BATCH), generator=generator)
        assert torch.equal(train["new"][0][:, 1:], train["old"][0][:, 1:])
        for arm in ("max_only", "replay"):
            model = copy.deepcopy(base)
            optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
            for step, indices in enumerate(batches, 1):
                task = "old" if arm == "replay" and step % 4 == 0 else "new"
                train_step(model, optimizer, train[task], indices)
            save_model(model, folder / f"{arm}.pt")
        rows.append(dict(seed=seed, pretrain=baseline))
        print(f"Seed {seed}: base step {baseline['checkpoint_step']}, validation {baseline['validation']:.1%}; both arms finished", flush=True)

    for row in rows:
        for arm in ("base", "max_only", "replay"):
            checkpoint = torch.load(output / str(row["seed"]) / f"{arm}.pt", weights_only=True)
            model = TinyTransformer(**CONFIG)
            model.load_state_dict(checkpoint["model"])
            row[arm] = {name: accuracy(model, data[t]["test"]) for name, t in zip(("min","max"), tasks)}
        for arm in ("max_only", "replay"):
            row[arm]["min_drop"] = row["base"]["min"] - row[arm]["min"]
    summary = {arm: {k: mean(row[arm][k] for row in rows) for k in rows[0][arm]}
               for arm in ("base","max_only","replay")}
    test_x = data["old"]["test"].tensors[0]
    results = dict(seeds=SEEDS, split_seed=SPLIT_SEED, steps_per_arm=STEPS, batch=BATCH, lr=LR,
                   replay_every=4, test_pairs=test_x[:,[1,3]].tolist(), torch_version=str(torch.__version__),
                   params=sum(p.numel() for p in model.parameters()), by_seed=rows, mean=summary)
    (output / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/minmax-replay"))
    experiment(parser.parse_args().output)
