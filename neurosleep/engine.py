"""Generation-boundary checkpoints and resource-accounted continual learning."""
import hashlib
import json
import os
import random
import time
from contextlib import contextmanager
from pathlib import Path

import torch

from .data import TEXT_VOCAB, load_text, load_toy, rare_targets
from .learning import evaluate, offspring, probe_batches, teacher_cache, train_phase
from .model import TinyTransformer, VOCAB_SIZE, recycle_dormant, resize_mlp


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cpu_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def atomic(path, writer):
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        writer(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def lock_run(folder):
    """OS releases this lock after crashes, including on Windows."""
    with (folder / ".run.lock").open("a+b") as guard:
        guard.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Another process is using {folder}") from exc
        yield


def publish(folder, state):
    champion = state["lines"][0]
    atomic(folder / "champion.pt", lambda p: torch.save(
        {**champion, "config": state["config"], "generation": champion["born"],
         "fingerprint": state["fingerprint"]}, p))
    atomic(folder / "history.jsonl", lambda p: p.write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in state["history"]), encoding="utf-8"))


def save(folder, state):
    atomic(folder / "state.pt", lambda p: torch.save(state, p))
    publish(folder, state)


def score(metrics, tasks):
    return sum(metrics[t]["score"] for t in tasks) / len(tasks)


def forgetting(peaks, metrics, tasks):
    return {t: max(0., peaks[t] - metrics[t]["score"]) for t in tasks}


def model_for(config, device, weights=None, lm=False):
    model = TinyTransformer(**config)
    if weights is not None:
        model.load_state_dict(weights)
    elif lm:
        torch.nn.init.normal_(model.token.weight, std=0.02)
        torch.nn.init.normal_(model.pos.weight, std=0.02)
    return model.to(device)


def parameter_count(config):
    w = config["width"]
    return (config["vocab_size"] + config["max_seq"]) * w + 2*w + config["depth"] * (12*w*w + 13*w)


def initial_state(args, data, config, settings, fingerprint, manifest):
    set_seed(args.seed)
    weights = None
    if args.init_checkpoint:
        source = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
        # The original toy MVP omitted its default vocabulary and context size.
        source_config = {"vocab_size": VOCAB_SIZE, "max_seq": 32, **source["config"]}
        if source_config != config:
            raise ValueError("Initial checkpoint architecture or vocabulary does not match")
        weights = source["model"]
    model = model_for(config, args.device, weights, args.lm)
    first = next(iter(data))
    genes = dict(lr=args.initial_lr, tau=0.65, replay=0.5, kd=0.25, temperature=args.temperature)
    opt = torch.optim.AdamW(model.parameters(), lr=args.initial_lr)
    start = time.perf_counter()
    budget = train_phase(model, data, first, args, opt, genes, args.initial_steps, args.seed)
    val = evaluate(model, data, [first], "val", args)
    line = dict(id="g0", born=0, model=cpu_state(model), genes=genes, val=val,
                peaks={first: val[first]["score"]})
    baseline = dict(generation=0, event="initial", val=val, train=budget,
                    elapsed_seconds=time.perf_counter()-start)
    return dict(version=1, generation=0, config=config, settings=settings, fingerprint=fingerprint,
                manifest=manifest, lines=[line], history=[baseline])


def profile_step(args, data, config):
    folder = Path(args.output)
    folder.mkdir(parents=True, exist_ok=True)
    with lock_run(folder):
        path = folder / "profile.json"
        if path.exists():
            raise FileExistsError(f"Profile exists in {folder}. Choose a fresh --output")
        set_seed(args.seed)
        if args.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model = model_for(config, args.device, lm=args.lm)
        opt = torch.optim.AdamW(model.parameters(), lr=args.initial_lr)
        start = time.perf_counter()
        train = train_phase(model, data, next(iter(data)), args, opt, {}, 1, args.seed)
        if args.device == "cuda":
            torch.cuda.synchronize()
        result = dict(config=config, parameters=parameter_count(config), train=train,
                      device=torch.cuda.get_device_name() if args.device=="cuda" else "CPU",
                      elapsed_seconds=time.perf_counter()-start, amp=args.amp, accum=args.accum,
                      batch=args.batch, checkpoint_blocks=args.checkpoint_blocks,
                      peak_allocated_bytes=torch.cuda.max_memory_allocated() if args.device=="cuda" else 0,
                      peak_reserved_bytes=torch.cuda.max_memory_reserved() if args.device=="cuda" else 0)
        atomic(path, lambda p:p.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8"))
        print(json.dumps(result),flush=True)
        return result


def candidate(args, config, data, old, current, parent, generation, index):
    # Same sampling seed at a given trial in each matched arm.
    seed = args.seed + generation * 1000003 + index
    set_seed(seed)
    genes = offspring(parent["genes"], args.strategy, random.Random(seed))
    model = model_for(config, args.device, parent["model"])
    seen = [*old, current]
    start = time.perf_counter()
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    replay = args.method in ("replay", "combined")
    recycle = args.method in ("recycle", "combined")
    memory = teacher_cache(model, data, old, args, seed) if replay and args.sleep_steps else {}
    before = evaluate(model, data, [current], "dev", args)[current]["score"]
    hidden = model.blocks[0].fc1.out_features
    if args.growth is not None:
        resize_mlp(model, round(hidden * args.growth))
    wake_parameters = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=genes["lr"])
    wake = train_phase(model, data, current, args, opt, genes, args.awake_steps, seed)
    after = evaluate(model, data, seen, "dev", args)
    mode = args.reset if recycle else "none"
    reset = recycle_dormant(model, probe_batches(data, seen, args, seed), genes["tau"],
                            args.recycle_fraction, mode)
    ablated = evaluate(model, data, seen, "dev", args) if reset["recycled"] else after
    # Recreate optimizer for all arms at the wake/sleep boundary.
    del opt
    current_teacher = None
    if args.growth is not None:
        current_teacher = teacher_cache(model, data, [current], args, seed)[current]
        resize_mlp(model, hidden)
    if sum(p.numel() for p in model.parameters()) != parameter_count(config):
        raise RuntimeError("Candidate exceeds its final parameter budget")
    opt = torch.optim.AdamW(model.parameters(), lr=genes["lr"])
    sleep = train_phase(model, data, current, args, opt, genes, args.sleep_steps, seed+2000000000,
                        memory, current_teacher)
    val = evaluate(model, data, seen, "val", args)
    parent_loss = forgetting(parent["peaks"], val, old)
    peaks = {t: max(parent["peaks"].get(t, float("-inf")), val[t]["score"]) for t in seen}
    cid = f"g{generation}.c{index}"
    line = dict(id=cid, born=generation, genes=genes, model=cpu_state(model), val=val, peaks=peaks)
    caches = list(memory.values()) + ([current_teacher] if current_teacher is not None else [])
    record = dict(event="candidate", generation=generation, candidate=index, id=cid, parent=parent["id"],
                  seed=seed, genes=genes, task=current, val=val, wake=wake, sleep=sleep, recycled=reset,
                  wake_parameters=wake_parameters, final_parameters=parameter_count(config),
                  teacher_windows=sum(len(idx) for idx, _ in caches),
                  teacher_cache_bytes=sum(cache.numel()*cache.element_size() for _, cache in caches),
                  forgetting=parent_loss, dev_before_wake=before, dev_after_wake=after,
                  plasticity=after[current]["score"]-before,
                  reset_effect={t: ablated[t]["score"]-after[t]["score"] for t in seen},
                  rare_reset_effect={t: (ablated[t]["rare_score"]-after[t]["rare_score"]
                                         if after[t]["rare_targets"] else None) for t in seen},
                  elapsed_seconds=time.perf_counter()-start, peak_vram_bytes=(
                      torch.cuda.max_memory_allocated() if args.device=="cuda" else 0))
    return line, record


def generation_step(args, data, state, gen):
    tasks = list(data)
    # Consecutive generations can revisit the same newly introduced domain.
    stage = 1 + (gen-1) * (len(tasks)-1) // args.generations
    old, current = tasks[:stage], tasks[stage]
    seen = tasks[:stage+1]
    lines = state["lines"]
    for parent in lines:
        if current not in parent["val"]:
            model = model_for(state["config"], args.device, parent["model"])
            parent["val"].update(evaluate(model, data, [current], "val", args))
            del model
    incumbent = lines[0]
    base = score(incumbent["val"], seen)
    pool = list(lines)
    fixed = incumbent
    # Validation thresholds always use the champion/parent, never the current runner-up.
    for i in range(args.population):
        parent = fixed if args.strategy == "fixed" else lines[i % len(lines)]
        child, log = candidate(args, state["config"], data, old, current, parent, gen, i)
        loss = forgetting(incumbent["peaks"], child["val"], old)
        log["champion_forgetting"] = loss
        valid = max([*log["forgetting"].values(), *loss.values()]) <= args.max_forgetting
        gain = score(child["val"], seen) - score(parent["val"], seen)
        log.update(valid=valid, parent_gain=gain)
        state["history"].append(log)
        if args.strategy == "fixed":
            fixed = child
        elif valid and gain > args.min_gain:
            pool.append(child)
        print(f"{child['id']} task={current} score={score(child['val'],seen):.4f} "
              f"plasticity={log['plasticity']:+.4f} recycled={log['recycled']['recycled']}", flush=True)
    if args.strategy == "fixed":
        winners = [fixed]
    else:
        ranked = sorted(pool, key=lambda line: score(line["val"], seen), reverse=True)
        eligible = [line for line in ranked if score(line["val"], seen) > base + args.min_gain
                    and max(forgetting(incumbent["peaks"], line["val"], old).values()) <= args.max_forgetting]
        best = eligible[0] if eligible else incumbent
        winners = [best] + [line for line in ranked if line["id"] != best["id"]][:args.lineages-1]
    # An introduced task becomes protected even if all candidates rolled back.
    for line in winners:
        for t in seen:
            line["peaks"][t] = max(line["peaks"].get(t, line["val"][t]["score"]), line["val"][t]["score"])
    for t in incumbent["peaks"]:
        winners[0]["peaks"][t] = max(winners[0]["peaks"][t], incumbent["peaks"][t])
    state["lines"] = winners
    state["generation"] = gen
    decision = "advance" if args.strategy=="fixed" else ("accept" if winners[0]["id"]!=incumbent["id"] else "rollback")
    state["history"].append(dict(event="decision", generation=gen, decision=decision,
                                accepted=decision!="rollback", champion=winners[0]["val"],
                                lineages=[line["id"] for line in winners]))
    print(f"{decision.upper()} {winners[0]['id']}", flush=True)


def run(args):
    args.device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device
    args.lm = args.benchmark == "text"
    config = dict(width=args.width, depth=args.depth, heads=args.heads, max_seq=args.context,
                  vocab_size=TEXT_VOCAB if args.lm else VOCAB_SIZE)
    count = parameter_count(config)
    print(f"device={args.device}, parameters={count:,}, benchmark={args.benchmark}", flush=True)
    if args.profile_only:
        return {"parameters": count}
    if args.amp and args.device != "cuda":
        raise ValueError("--amp needs CUDA")
    if args.device=="cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable in this Python environment")
    torch.set_num_threads(args.threads)
    data, fingerprint, manifest = (load_text(args.corpus, args.context, args.split_seed) if args.lm
                                    else load_toy(args.split_seed, args.extended))
    if args.profile_step:
        return profile_step(args, data, config)
    if args.generations < len(data)-1:
        raise ValueError("Use at least one generation per new task/domain")
    args.rare_ids = {t: rare_targets(splits["train"]) for t,splits in data.items()}
    excluded = {"output","resume","stop_after","profile_only","profile_step","compare","seeds","corpus","init_checkpoint"}
    settings = {k:v for k,v in vars(args).items() if k not in excluded}
    if args.init_checkpoint:
        h = hashlib.sha256()
        with open(args.init_checkpoint, "rb") as f:
            for block in iter(lambda: f.read(1024*1024), b""):
                h.update(block)
        settings["initial_checkpoint_sha256"] = h.hexdigest()
    folder = Path(args.output)
    folder.mkdir(parents=True, exist_ok=True)
    with lock_run(folder):
        path = folder / "state.pt"
        if args.resume:
            state = torch.load(path, map_location="cpu", weights_only=True)
            if (state["version"] != 1 or state["settings"] != settings or
                    state["fingerprint"] != fingerprint or state["config"] != config):
                raise ValueError("Resume requires the original data, settings and architecture")
            publish(folder, state)
        else:
            if any((folder / f).exists() for f in ("state.pt","history.jsonl","champion.pt","result.json")):
                raise FileExistsError(f"Run already exists in {folder}. Use --resume or a fresh --output")
            state = initial_state(args, data, config, settings, fingerprint, manifest)
            save(folder, state)
        end = min(args.generations, args.stop_after if args.stop_after is not None else args.generations)
        for gen in range(state["generation"]+1, end+1):
            generation_step(args, data, state, gen)
            save(folder, state)
        if state["generation"] < args.generations:
            return
        result_path = folder / "result.json"
        if result_path.exists():
            return json.loads(result_path.read_text(encoding="utf-8"))
        model = model_for(config, args.device, state["lines"][0]["model"])
        held_out = evaluate(model, data, list(data), "test", args)
        phases = [state["history"][0]["train"]]
        for row in state["history"]:
            if row["event"]=="candidate":
                phases.extend([row["wake"],row["sleep"]])
        result = dict(held_out=held_out, mean_score=score(held_out,list(data)), parameters=count,
                      champion=state["lines"][0]["id"], fingerprint=fingerprint, manifest=manifest,
                      settings=settings, torch_version=str(torch.__version__),
                      device_name=torch.cuda.get_device_name() if args.device=="cuda" else "CPU",
                      training_steps=sum(p["steps"] for p in phases),
                      optimizer_updates=sum(p["optimizer_updates"] for p in phases),
                      training_input_tokens=sum(p["input_tokens"] for p in phases),
                      training_targets=sum(sum(p["targets"].values()) for p in phases),
                      peak_candidate_vram_bytes=max((r.get("peak_vram_bytes",0) for r in state["history"]), default=0))
        atomic(result_path, lambda p:p.write_text(json.dumps(result,indent=2,allow_nan=False), encoding="utf-8"))
        print("FINAL HELD-OUT", held_out, flush=True)
        return result

