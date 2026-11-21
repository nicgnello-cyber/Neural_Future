"""Compare the saved paired replay control with one prespecified distillation setting."""
import copy
import json
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F
from experiments.replay_minmax import BATCH, CONFIG, LR, SEEDS, SPLIT_SEED, STEPS, accuracy, load_toy, save_model, train_step, TinyTransformer


def run():
    torch.set_num_threads(2)
    prior = Path("runs/minmax-replay")
    out = Path("runs/minmax-distillation")
    out.mkdir(exist_ok=False)
    data, _, _ = load_toy(SPLIT_SEED, extended=True)
    train = {t: tuple(torch.cat(parts) for parts in zip(data[t]["train"].tensors, data[t]["dev"].tensors))
             for t in ("old", "new")}
    temperature, weight = 2.0, 0.25
    rows = []
    for seed in SEEDS:
        model = TinyTransformer(**CONFIG)
        model.load_state_dict(torch.load(prior / str(seed) / "base.pt", weights_only=True)["model"])
        model.eval()
        with torch.no_grad():
            teacher = F.softmax(model(train["old"][0]) / temperature, dim=-1)
        control = copy.deepcopy(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
        control_optimizer = torch.optim.AdamW(control.parameters(), lr=LR)
        generator = torch.Generator().manual_seed(2000 + seed)
        batches = torch.randint(len(train["new"][1]), (STEPS, BATCH), generator=generator)
        for step, idx in enumerate(batches, 1):
            task = "old" if step % 4 == 0 else "new"
            train_step(control, control_optimizer, train[task], idx)
            if task == "new":
                train_step(model, optimizer, train[task], idx)
                continue
            x, y = train["old"]
            model.train()
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[idx])
            kl = F.kl_div(F.log_softmax(logits / temperature, dim=-1), teacher[idx], reduction="batchmean")
            loss = F.cross_entropy(logits, y[idx]) + weight * temperature**2 * kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        saved = torch.load(prior / str(seed) / "replay.pt", weights_only=True)["model"]
        assert all(torch.equal(saved[k], v) for k,v in control.state_dict().items())
        save_model(model, out / f"seed-{seed}.pt")
        row = {"seed":seed}
        for name, net in (("replay", control), ("distill", model)):
            row[name] = {k:accuracy(net, data[t]["test"]) for k,t in (("min","old"),("max","new"))}
        rows.append(row)
    summary = {arm:{k:mean(r[arm][k] for r in rows) for k in ("min","max")} for arm in ("replay","distill")}
    results = dict(temperature=temperature, weight=weight, split_seed=SPLIT_SEED, by_seed=rows, mean=summary)
    (out/"results.json").write_text(json.dumps(results,indent=2), encoding="utf-8")
    print(json.dumps(results))

if __name__ == "__main__":
    run()
