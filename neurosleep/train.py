"""Training pipelines for NeuroSleep:
1. train_joint:       From-scratch joint benchmark across Steps 1-3 (ceiling & architecture ablations).
2. train_neurosleep:  Clean sequential curriculum (Step 1 -> Step 2 -> Step 3) with mixed verified replay
                      and masked teacher distillation (no embedding-row surgery).
3. run_base8_transfer: Conceptual transfer test to Base-8 vs fresh control of identical architecture.
"""
from __future__ import annotations

import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

from neurosleep.exam import evaluate_base8, evaluate_probes, evaluate_task_suite, full_exam
from neurosleep.models import MathNet, ModelConfig, collate
from neurosleep.tasks import (
    ALL_TASKS, STEP1_TASKS, STEP2_TASKS, STEP3_TASKS, STEP4_TASKS, STEP5_TASKS, STEP6_TASKS,
    STEP7_TASKS, STEP8_TASKS, STEP9_TASKS, TaskConfig, active_tasks, sample_batch,
)
from neurosleep.vocab import VOCAB_SIZE

LONG_TASKS = ("count", "count_on", "show", "show_on")
COMPACT_TASKS = tuple(t for t in ALL_TASKS if t not in LONG_TASKS)

# Balanced task weights so arithmetic and cross-modal tasks get rich signal
DEFAULT_TASK_WEIGHTS: dict[str, float] = {
    "count": 1.2,
    "count_on": 2.2,
    "show": 1.2,
    "show_on": 2.4,
    "next": 1.6,
    "prev": 1.6,
    "next_objects": 1.0,
    "cmp_objects": 0.9,
    "cmp_digits": 1.8,
    "cmp_mixed": 1.3,
    "match": 1.1,
    "cifra": 1.1,
    "valore": 1.1,
    "componi": 1.0,
    "componi_scambio": 1.2,
    "aggiungi": 1.8,
    "somma": 5.5,
    "somma_mista": 1.2,
    "sottrai": 7.5,
    "sottrai_mista": 1.2,
    "cmp_signed": 1.8,
    "moltiplica": 8.0,
    "moltiplica_mista": 1.2,
    "dividi": 8.0,
    "dividi_mista": 1.2,
    "logica": 3.8,
    "appartiene": 1.6,
    "cardinalita": 1.8,
    "unione": 2.4,
    "intersezione": 2.8,
    "differenza": 3.0,
    "sottoinsieme": 1.8,
    "valuta": 3.2,
    "risolvi": 3.6,
    "deduci": 3.4,
    "ordina": 3.4,
    "mcd": 3.0,
}


class LengthBucketSampler:
    """Zero-quality-loss length bucketing: samples `pool_mult * batch_size` examples from the exact
    target task distribution, sorts by total sequence length (len(q) + len(a)), splits into
    `pool_mult` length-homogeneous batches, and yields them in shuffled order.

    Eliminates ~50-65% wasted padding inside Shift-Attention recurrences with zero distribution shift.
    """

    def __init__(self, rng: random.Random, batch_size: int, tasks: tuple[str, ...],
                 cfg: TaskConfig, split: str = "train",
                 weights: dict[str, float] | None = None,
                 base: int = 10, pool_mult: int = 4):
        self.rng = rng
        self.batch_size = batch_size
        self.tasks = tasks
        self.cfg = cfg
        self.split = split
        self.weights = weights
        self.base = base
        self.pool_mult = max(1, pool_mult)
        self._queue: list[list[tuple[list[int], list[int]]]] = []

    def next_batch(self) -> list[tuple[list[int], list[int]]]:
        if not self._queue:
            pool = sample_batch(
                self.rng, self.batch_size * self.pool_mult, self.tasks,
                self.cfg, split=self.split, weights=self.weights, base=self.base,
            )
            pool.sort(key=lambda qa: len(qa[0]) + len(qa[1]))
            chunks = [pool[i:i + self.batch_size] for i in range(0, len(pool), self.batch_size)]
            self.rng.shuffle(chunks)
            self._queue.extend(chunks)
        return self._queue.pop()


def _seq_loss(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Mean per-example cross-entropy over answer tokens (equal weight per exercise, regardless of length)."""
    per_tok = F.cross_entropy(logits.float().transpose(1, 2), y, ignore_index=-100, reduction="none")
    counts = y.ne(-100).sum(dim=1).clamp_min(1)
    return (per_tok.sum(dim=1) / counts).mean()


def _kd_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor,
             y: torch.Tensor, temperature: float = 2.0) -> torch.Tensor:
    """Distillation strictly on positions where the frozen teacher predicts the ground-truth token."""
    mask = y != -100
    s = student_logits[mask].float()
    t = teacher_logits[mask].float()
    if t.size(-1) < s.size(-1):
        pad = torch.full((t.size(0), s.size(-1) - t.size(-1)), -1e4, dtype=t.dtype, device=t.device)
        t = torch.cat((t, pad), dim=-1)
    valid = (t.argmax(dim=-1) == y[mask]).float()
    kl = F.kl_div(
        F.log_softmax(s / temperature, dim=-1),
        F.softmax(t / temperature, dim=-1),
        reduction="none",
    ).sum(dim=-1)
    return (temperature ** 2) * (kl * valid).sum() / valid.sum().clamp_min(1.0)


def expand_model_vocab(model: MathNet, new_vocab_size: int) -> MathNet:
    """Expand a checkpoint's embedding & LM head to `new_vocab_size` (preserving all weights for IDs < old_V)."""
    old_v = model.cfg.vocab_size
    if new_vocab_size <= old_v:
        return model
    dev = next(model.parameters()).device
    d = model.cfg.to_dict()
    d["vocab_size"] = new_vocab_size
    new_model = MathNet(ModelConfig.from_dict(d)).to(dev)
    old_sd = model.state_dict()
    new_sd = new_model.state_dict()
    with torch.no_grad():
        for k, v in old_sd.items():
            if k in ("tok.weight", "head.weight"):
                new_sd[k][:old_v].copy_(v)
                new_sd[k][old_v:].normal_(mean=0.0, std=0.02)
            else:
                new_sd[k].copy_(v)
    new_model.load_state_dict(new_sd)
    return new_model


def save_checkpoint(path: Path, model: MathNet, task_cfg: TaskConfig, extra: dict[str, Any] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        model_cfg=model.cfg.to_dict(),
        task_cfg=task_cfg.__dict__,
        state_dict=model.state_dict(),
    )
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_checkpoint(path: Path, device: str | torch.device = "cpu") -> tuple[MathNet, TaskConfig, dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    mcfg = ModelConfig.from_dict(payload["model_cfg"])
    tcfg = TaskConfig(**payload["task_cfg"])
    model = MathNet(mcfg).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, tcfg, payload


def _cosine_lr(step: int, total_steps: int, base_lr: float, warmup: int) -> float:
    if step <= warmup:
        return base_lr * (step / max(warmup, 1))
    progress = (step - warmup) / max(total_steps - warmup, 1)
    return base_lr * (0.08 + 0.46 * (1.0 + math.cos(math.pi * progress)))


def train_joint(out_dir: Path, model_cfg: ModelConfig, task_cfg: TaskConfig,
                steps: int = 5000, batch_size: int = 96, lr: float = 1e-3,
                warmup: int = 250, seed: int = 1, device: str | None = None,
                run_exam: bool = True, log_every: int = 500) -> dict[str, Any]:
    """Train a fresh model jointly on all Steps 1-3 tasks with full pre/post probe and exam."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = dev.startswith("cuda")

    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)

    model = MathNet(model_cfg).to(dev)
    params = model.count_parameters()
    untrained_probes = evaluate_probes(model, task_cfg, dev)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    curve: list[dict[str, float]] = []
    t0 = time.perf_counter()

    tasks_all = active_tasks(task_cfg)
    long_set = set(LONG_TASKS) | ({"cmp_objects", "cmp_mixed"} if task_cfg.cmp_mixed_scratchpad else set())
    long_bucket = tuple(t for t in tasks_all if t in long_set)
    compact_bucket = tuple(t for t in tasks_all if t not in long_set)
    compact_sampler = LengthBucketSampler(rng, batch_size, compact_bucket, task_cfg, weights=DEFAULT_TASK_WEIGHTS)
    long_bs = max(32, batch_size // 2)
    long_sampler = LengthBucketSampler(rng, long_bs, long_bucket, task_cfg, weights=DEFAULT_TASK_WEIGHTS)
    model.train()
    for step in range(1, steps + 1):
        cur_lr = _cosine_lr(step, steps, lr, warmup)
        for g in opt.param_groups:
            g["lr"] = cur_lr

        # Pool-sorted length-homogeneous batches eliminate ~55% padding waste with zero distribution shift!
        is_long = (step % 4 == 0)
        pairs = long_sampler.next_batch() if is_long else compact_sampler.next_batch()
        x, y, pfx = collate(pairs, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            logits = model(x, prefix_lens=pfx)
        loss = _seq_loss(logits, y)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % log_every == 0 or step == steps:
            elapsed = time.perf_counter() - t0
            curve.append(dict(step=step, loss=float(loss.item()), lr=cur_lr, seconds=round(elapsed, 1)))
            print(f"[joint {model_cfg.arch}/{task_cfg.mode} s={seed}] step {step}/{steps} "
                  f"loss={loss.item():.4f} ({elapsed:.0f}s)", flush=True)

    train_seconds = time.perf_counter() - t0
    save_checkpoint(out_dir / "model.pt", model, task_cfg, extra=dict(
        regime="joint", seed=seed, steps=steps, params=params, train_seconds=train_seconds,
    ))

    report: dict[str, Any] = dict(
        regime="joint",
        seed=seed,
        steps=steps,
        params=params,
        train_seconds=round(train_seconds, 1),
        model_cfg=model_cfg.to_dict(),
        task_cfg=task_cfg.__dict__,
        untrained_probes=dict(
            best_same_op_r2=untrained_probes["best_same_op_obj_to_dig_r2"],
            best_cross_cmd_r2=untrained_probes["best_cross_cmd_obj_to_dig_r2"],
        ),
        curve=curve,
    )
    if run_exam:
        exam = full_exam(model, task_cfg, dev)
        report["exam"] = exam
        s = exam["summary"]
        d = task_cfg.max_digits
        print(f"  -> EXAM seen={s['seen_mean']:.3f} | {d}+{d}={s['somma_seen_max_both']:.3f} "
              f"{d+1}+{d+1}={s['somma_ood_p1_both']:.3f} 8+8={s['somma_8d_both']:.3f} "
              f"12+12={s['somma_12d_both']:.3f} 16+16={s['somma_16d_both']:.3f} "
              f"20+20={s['somma_20d_both']:.3f} (20+7={s['somma_20_7_both']:.3f}) | "
              f"next20={s['next_20d']:.3f} prev20={s['prev_20d']:.3f} agg20={s['aggiungi_20d']:.3f} "
              f"pv20={s['pv_20d']:.3f} cmp20={s['cmp_20d']:.3f} | cnt21-40={s['count_21_40']:.3f} "
              f"cnt41-60={s['count_41_60']:.3f} shw21-40={s['show_21_40']:.3f} | "
              f"laws={s['laws_mean']:.3f} probe={s['probe_same_op_r2']:.2f}", flush=True)
        if task_cfg.include_step4:
            print(f"     STEP4 sottrai {d}-{d}={s['sottrai_seen_max_both']:.3f} 8-8={s['sottrai_8d_both']:.3f} "
                  f"12-12={s['sottrai_12d_both']:.3f} 16-16={s['sottrai_16d_both']:.3f} "
                  f"20-20={s['sottrai_20d_both']:.3f} (20-7={s['sottrai_20_7_both']:.3f}) | "
                  f"cmp_signed 12d={s['cmp_signed_12d']:.3f} 20d={s['cmp_signed_20d']:.3f}", flush=True)

    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report




def train_neurosleep(out_dir: Path, model_cfg: ModelConfig, task_cfg: TaskConfig,
                     stage_steps: tuple[int, int, int] = (2500, 2500, 3500),
                     batch_size: int = 96, lr: float = 9e-4, seed: int = 1,
                     replay_ratio: float = 0.4, kd_weight: float = 1.5,
                     device: str | None = None) -> dict[str, Any]:
    """Sequential NeuroSleep learning (Step 1 -> Step 2 -> Step 3) with mixed verified replay + distillation.

    Every batch in stages 2 & 3 mixes fresh examples of the new stage with verified replay examples
    of all previous stages, plus masked KD from the frozen previous-stage champion.
    No embedding-row surgery, no task-specific routing, shared optimizer dynamics.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = dev.startswith("cuda")

    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)

    model = MathNet(model_cfg).to(dev)
    params = model.count_parameters()
    stages = [
        ("gradino1_numero", STEP1_TASKS, stage_steps[0], lr),
        ("gradino2_posizioni", STEP2_TASKS, stage_steps[1], lr * 0.65),
        ("gradino3_somma", STEP3_TASKS, stage_steps[2], lr * 0.5),
    ]

    past_tasks: list[str] = []
    stage_logs: list[dict[str, Any]] = []
    t_total = time.perf_counter()

    for stage_idx, (stage_name, cur_tasks, n_steps, stage_lr) in enumerate(stages):
        teacher = copy.deepcopy(model).eval().requires_grad_(False) if past_tasks else None
        if teacher is not None:
            for mod in teacher.modules():
                if isinstance(mod, torch.nn.RNNBase):
                    mod.flatten_parameters()
        opt = torch.optim.AdamW(model.parameters(), lr=stage_lr, weight_decay=0.01)
        warmup = max(100, n_steps // 12)
        t0 = time.perf_counter()
        model.train()

        for step in range(1, n_steps + 1):
            cur_lr = _cosine_lr(step, n_steps, stage_lr, warmup)
            for g in opt.param_groups:
                g["lr"] = cur_lr

            if not past_tasks:
                pairs = sample_batch(rng, batch_size, cur_tasks, task_cfg, split="train", weights=DEFAULT_TASK_WEIGHTS)
                x, y, pfx = collate(pairs, dev)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                    logits = model(x, prefix_lens=pfx)
                loss = _seq_loss(logits, y)
            else:
                n_rep = int(round(batch_size * replay_ratio))
                n_new = batch_size - n_rep
                new_pairs = sample_batch(rng, n_new, cur_tasks, task_cfg, split="train", weights=DEFAULT_TASK_WEIGHTS)
                rep_pairs = sample_batch(rng, n_rep, tuple(past_tasks), task_cfg, split="train", weights=DEFAULT_TASK_WEIGHTS)
                x_new, y_new, pfx_new = collate(new_pairs, dev)
                x_rep, y_rep, pfx_rep = collate(rep_pairs, dev)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                    logits_new = model(x_new, prefix_lens=pfx_new)
                    logits_rep = model(x_rep, prefix_lens=pfx_rep)
                    with torch.no_grad():
                        t_logits_rep = teacher(x_rep, prefix_lens=pfx_rep)  # type: ignore[misc]
                loss_new = _seq_loss(logits_new, y_new)
                loss_rep = _seq_loss(logits_rep, y_rep)
                loss_kd = _kd_loss(logits_rep, t_logits_rep, y_rep)
                loss = (1.0 - replay_ratio) * loss_new + replay_ratio * loss_rep + kd_weight * loss_kd

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if step % 500 == 0 or step == n_steps:
                print(f"[neurosleep {stage_name} s={seed}] step {step}/{n_steps} "
                      f"loss={loss.item():.4f} ({time.perf_counter() - t0:.0f}s)", flush=True)

        past_tasks.extend(cur_tasks)
        save_checkpoint(out_dir / f"{stage_name}.pt", model, task_cfg, extra=dict(
            regime="neurosleep", stage=stage_name, seed=seed, params=params,
        ))
        stage_logs.append(dict(stage=stage_name, steps=n_steps, seconds=round(time.perf_counter() - t0, 1)))

    save_checkpoint(out_dir / "model.pt", model, task_cfg, extra=dict(
        regime="neurosleep", seed=seed, stage_steps=list(stage_steps), params=params,
    ))
    exam = full_exam(model, task_cfg, dev)
    s = exam["summary"]
    print(f"  -> NEUROSLEEP EXAM seen={s['seen_mean']:.3f} | 5+5={s['somma_seen_max_both']:.3f} "
          f"6+6={s['somma_ood_p1_both']:.3f} 12+12={s['somma_12d_both']:.3f} "
          f"20+20={s['somma_20d_both']:.3f} | next20={s['next_20d']:.3f} "
          f"prev20={s['prev_20d']:.3f} pv20={s['pv_20d']:.3f} "
          f"cnt21-40={s['count_21_40']:.3f} | laws={s['laws_mean']:.3f} | "
          f"probe={s['probe_same_op_r2']:.2f}", flush=True)
    report = dict(
        regime="neurosleep",
        seed=seed,
        params=params,
        total_seconds=round(time.perf_counter() - t_total, 1),
        model_cfg=model_cfg.to_dict(),
        task_cfg=task_cfg.__dict__,
        stages=stage_logs,
        exam=exam,
    )
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report




def run_base8_transfer(trained_ckpt: Path, out_dir: Path, steps: int = 800,
                       batch_size: int = 64, lr: float = 5e-4, seed: int = 77,
                       device: str | None = None) -> dict[str, Any]:
    """Conceptual transfer test: adapt trained decimal model vs fresh control to Base-8 (1-2d -> 3-4d OOD)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = dev.startswith("cuda")

    base_model, tcfg, _ = load_checkpoint(trained_ckpt, device=dev)
    b8_cfg = TaskConfig(mode=tcfg.mode, max_count=tcfg.max_count, max_digits=2, place_digits=2, aloud_count=tcfg.aloud_count)

    arms = {}
    for arm_name in ("pretrained_decimal", "fresh_control"):
        torch.manual_seed(seed)
        if use_cuda:
            torch.cuda.manual_seed_all(seed)
        rng = random.Random(seed)
        if arm_name == "pretrained_decimal":
            model = copy.deepcopy(base_model).to(dev)
        else:
            model = MathNet(base_model.cfg).to(dev)

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        history = []
        model.train()
        for step in range(1, steps + 1):
            cur_lr = _cosine_lr(step, steps, lr, warmup=80)
            for g in opt.param_groups:
                g["lr"] = cur_lr
            # Train ONLY on 1-2 digit base-8 addition & successor
            pairs = sample_batch(rng, batch_size, ("somma", "next"), b8_cfg, split="train",
                                 weights={"somma": 2.5, "next": 1.0}, base=8)
            x, y, pfx = collate(pairs, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                logits = model(x, prefix_lens=pfx)
            loss = _seq_loss(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if step in (200, 400, steps):
                ev = evaluate_base8(model, b8_cfg, dev, n_cases=48)
                history.append(dict(step=step, scores={k: round(v["acc"], 3) for k, v in ev.items()}))
                print(f"[base8 {arm_name}] step {step}: {history[-1]['scores']}", flush=True)
                model.train()
        arms[arm_name] = history

    result = dict(trained_ckpt=str(trained_ckpt), steps=steps, seed=seed, arms=arms)
    (out_dir / "base8_transfer.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def train_continual_step4(base_ckpt: Path, out_dir: Path, steps: int = 4000,
                          batch_size: int = 96, lr: float = 8e-4,
                          replay_ratio: float = 0.45, kd_start: float = 1.2,
                          kd_end: float = 0.15, long_every: int = 3,
                          seed: int = 1, device: str | None = None) -> dict[str, Any]:
    """Continual NeuroSleep Step 4: add subtraction & negatives onto an existing Steps 1-3 champion.

    Freezes the Steps 1-3 champion as teacher, mixes fresh Step 4 examples with length-bucketed
    Steps 1-3 verified replay + cosine-annealed masked teacher KD (high early to protect existing
    pointers, lower late so subtraction & negatives converge cleanly without forgetting).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = dev.startswith("cuda")

    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)

    model, base_tcfg, _ = load_checkpoint(base_ckpt, device=dev)
    teacher = copy.deepcopy(model).eval().requires_grad_(False)
    for mod in list(model.modules()) + list(teacher.modules()):
        if isinstance(mod, torch.nn.RNNBase):
            mod.flatten_parameters()

    step4_tcfg = TaskConfig(
        mode=base_tcfg.mode,
        max_count=base_tcfg.max_count,
        max_digits=base_tcfg.max_digits,
        place_digits=base_tcfg.place_digits,
        aloud_count=base_tcfg.aloud_count,
        include_step4=True,
        cmp_scratchpad=base_tcfg.cmp_scratchpad,
        cmp_mixed_scratchpad=base_tcfg.cmp_mixed_scratchpad,
    )
    params = model.count_parameters()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=use_cuda)
    warmup = max(120, steps // 12)
    t0 = time.perf_counter()
    curve: list[dict[str, float]] = []

    long_set = set(LONG_TASKS) | ({"cmp_objects", "cmp_mixed"} if base_tcfg.cmp_mixed_scratchpad else set())
    past_long = tuple(t for t in active_tasks(base_tcfg) if t in long_set)
    past_compact = tuple(t for t in active_tasks(base_tcfg) if t not in long_set)
    n_new = max(32, batch_size - int(round(batch_size * replay_ratio)))
    n_rep_c = max(16, int(round(batch_size * replay_ratio)))
    n_rep_l = max(16, int(round((batch_size // 2) * replay_ratio)))
    new_sampler = LengthBucketSampler(rng, n_new, STEP4_TASKS, step4_tcfg, weights=DEFAULT_TASK_WEIGHTS)
    rep_c_sampler = LengthBucketSampler(rng, n_rep_c, past_compact, base_tcfg, weights=DEFAULT_TASK_WEIGHTS)
    rep_l_sampler = LengthBucketSampler(rng, n_rep_l, past_long, base_tcfg, weights=DEFAULT_TASK_WEIGHTS)

    model.train()
    for step in range(1, steps + 1):
        cur_lr = _cosine_lr(step, steps, lr, warmup)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        # Cosine-annealed KD weight: strong early protection -> relaxed late plasticity for Step 4 convergence
        prog = (step - 1) / max(steps - 1, 1)
        cur_kd = kd_end + 0.5 * (kd_start - kd_end) * (1.0 + math.cos(math.pi * prog))

        is_long_rep = (step % long_every == 0)
        new_pairs = new_sampler.next_batch()
        rep_pairs = rep_l_sampler.next_batch() if is_long_rep else rep_c_sampler.next_batch()
        x_new, y_new, pfx_new = collate(new_pairs, dev)
        x_rep, y_rep, pfx_rep = collate(rep_pairs, dev)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            logits_new = model(x_new, prefix_lens=pfx_new)
            logits_rep = model(x_rep, prefix_lens=pfx_rep)
            with torch.no_grad():
                t_logits_rep = teacher(x_rep, prefix_lens=pfx_rep)

        loss_new = _seq_loss(logits_new, y_new)
        loss_rep = _seq_loss(logits_rep, y_rep)
        loss_kd = _kd_loss(logits_rep, t_logits_rep, y_rep)
        loss = (1.0 - replay_ratio) * loss_new + replay_ratio * loss_rep + cur_kd * loss_kd

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 500 == 0 or step == steps:
            elapsed = time.perf_counter() - t0
            curve.append(dict(step=step, loss=float(loss.item()), loss_new=float(loss_new.item()),
                              loss_rep=float(loss_rep.item()), loss_kd=float(loss_kd.item()),
                              kd_w=round(cur_kd, 3), seconds=round(elapsed, 1)))
            print(f"[neurosleep step4 s={seed}] step {step}/{steps} loss={loss.item():.4f} "
                  f"(new={loss_new.item():.4f} rep={loss_rep.item():.4f} kd={loss_kd.item():.4f} kw={cur_kd:.2f}) ({elapsed:.0f}s)",
                  flush=True)

    train_seconds = time.perf_counter() - t0
    save_checkpoint(out_dir / "model.pt", model, step4_tcfg, extra=dict(
        regime="neurosleep_step4", base_ckpt=str(base_ckpt), seed=seed, steps=steps, params=params,
        train_seconds=train_seconds,
    ))
    exam = full_exam(model, step4_tcfg, dev)
    s = exam["summary"]
    d = step4_tcfg.max_digits
    print(f"  -> STEP4 NEUROSLEEP EXAM seen={s['seen_mean']:.3f} | {d}+{d}={s['somma_seen_max_both']:.3f} "
          f"8+8={s['somma_8d_both']:.3f} 12+12={s['somma_12d_both']:.3f} "
          f"16+16={s['somma_16d_both']:.3f} 20+20={s['somma_20d_both']:.3f} | "
          f"sub {d}-{d}={s['sottrai_seen_max_both']:.3f} 8-8={s['sottrai_8d_both']:.3f} "
          f"12-12={s['sottrai_12d_both']:.3f} 16-16={s['sottrai_16d_both']:.3f} "
          f"20-20={s['sottrai_20d_both']:.3f} | next20={s['next_20d']:.3f} pv20={s['pv_20d']:.3f} "
          f"cnt21-40={s['count_21_40']:.3f} | laws={s['laws_mean']:.3f}", flush=True)
    report = dict(
        regime="neurosleep_step4",
        base_ckpt=str(base_ckpt),
        seed=seed,
        steps=steps,
        params=params,
        train_seconds=round(train_seconds, 1),
        model_cfg=model.cfg.to_dict(),
        task_cfg=step4_tcfg.__dict__,
        curve=curve,
        exam=exam,
    )
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report




def train_continual_step5(base_ckpt: Path, out_dir: Path, steps: int = 4500,
                          batch_size: int = 96, lr: float = 9e-4,
                          replay_ratio: float = 0.45, kd_start: float = 1.2,
                          kd_end: float = 0.12, long_every: int = 3,
                          seed: int = 1, device: str | None = None) -> dict[str, Any]:
    """Continual NeuroSleep Step 5: add multiplication onto a unified Steps 1-4 champion.

    Expands the embedding/head cleanly if the base checkpoint predates the 'moltiplica' token,
    freezes the Steps 1-4 champion as teacher, and trains ALL weights freely with Step 5 examples
    + verified length-bucketed replay over all 21 Steps 1-4 tasks + cosine-annealed masked KD.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = dev.startswith("cuda")

    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)

    base_model, base_tcfg, _ = load_checkpoint(base_ckpt, device=dev)
    teacher = copy.deepcopy(base_model).eval().requires_grad_(False)
    model = expand_model_vocab(base_model, VOCAB_SIZE)
    for mod in list(model.modules()) + list(teacher.modules()):
        if isinstance(mod, torch.nn.RNNBase):
            mod.flatten_parameters()

    step5_tcfg = TaskConfig(
        mode=base_tcfg.mode,
        max_count=base_tcfg.max_count,
        max_digits=base_tcfg.max_digits,
        place_digits=base_tcfg.place_digits,
        aloud_count=base_tcfg.aloud_count,
        include_step4=True,
        cmp_scratchpad=base_tcfg.cmp_scratchpad,
        include_step5=True,
        cmp_mixed_scratchpad=base_tcfg.cmp_mixed_scratchpad,
    )
    long_set = set(LONG_TASKS) | ({"cmp_objects", "cmp_mixed"} if base_tcfg.cmp_mixed_scratchpad else set())
    past_long = tuple(t for t in active_tasks(base_tcfg) if t in long_set)
    past_compact = tuple(t for t in active_tasks(base_tcfg) if t not in long_set)
    params = model.count_parameters()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=use_cuda)
    warmup = max(150, steps // 12)
    t0 = time.perf_counter()
    curve: list[dict[str, float]] = []

    n_new = max(32, batch_size - int(round(batch_size * replay_ratio)))
    n_rep_c = max(16, int(round(batch_size * replay_ratio)))
    n_rep_l = max(16, int(round((batch_size // 2) * replay_ratio)))
    new_sampler = LengthBucketSampler(rng, n_new, STEP5_TASKS, step5_tcfg, weights=DEFAULT_TASK_WEIGHTS)
    rep_c_sampler = LengthBucketSampler(rng, n_rep_c, past_compact, base_tcfg, weights=DEFAULT_TASK_WEIGHTS)
    rep_l_sampler = LengthBucketSampler(rng, n_rep_l, past_long, base_tcfg, weights=DEFAULT_TASK_WEIGHTS)

    model.train()
    for step in range(1, steps + 1):
        cur_lr = _cosine_lr(step, steps, lr, warmup)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        prog = (step - 1) / max(steps - 1, 1)
        cur_kd = kd_end + 0.5 * (kd_start - kd_end) * (1.0 + math.cos(math.pi * prog))

        is_long_rep = (step % long_every == 0)
        new_pairs = new_sampler.next_batch()
        rep_pairs = rep_l_sampler.next_batch() if is_long_rep else rep_c_sampler.next_batch()
        x_new, y_new, pfx_new = collate(new_pairs, dev)
        x_rep, y_rep, pfx_rep = collate(rep_pairs, dev)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            logits_new = model(x_new, prefix_lens=pfx_new)
            logits_rep = model(x_rep, prefix_lens=pfx_rep)
            with torch.no_grad():
                t_logits_rep = teacher(x_rep, prefix_lens=pfx_rep)

        loss_new = _seq_loss(logits_new, y_new)
        loss_rep = _seq_loss(logits_rep, y_rep)
        loss_kd = _kd_loss(logits_rep, t_logits_rep, y_rep)
        loss = (1.0 - replay_ratio) * loss_new + replay_ratio * loss_rep + cur_kd * loss_kd

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 500 == 0 or step == steps:
            elapsed = time.perf_counter() - t0
            curve.append(dict(step=step, loss=float(loss.item()), loss_new=float(loss_new.item()),
                              loss_rep=float(loss_rep.item()), loss_kd=float(loss_kd.item()),
                              kd_w=round(cur_kd, 3), seconds=round(elapsed, 1)))
            print(f"[neurosleep step5 s={seed}] step {step}/{steps} loss={loss.item():.4f} "
                  f"(new={loss_new.item():.4f} rep={loss_rep.item():.4f} kd={loss_kd.item():.4f} kw={cur_kd:.2f}) ({elapsed:.0f}s)",
                  flush=True)

    train_seconds = time.perf_counter() - t0
    save_checkpoint(out_dir / "model.pt", model, step5_tcfg, extra=dict(
        regime="neurosleep_step5", base_ckpt=str(base_ckpt), seed=seed, steps=steps, params=params,
        train_seconds=train_seconds,
    ))
    exam = full_exam(model, step5_tcfg, dev)
    s = exam["summary"]
    d = step5_tcfg.max_digits
    print(f"  -> STEP5 NEUROSLEEP EXAM seen={s['seen_mean']:.3f} | 12+12={s['somma_12d_both']:.3f} "
          f"16+16={s['somma_16d_both']:.3f} 20+20={s['somma_20d_both']:.3f} | "
          f"sub {d}-{d}={s['sottrai_seen_max_both']:.3f} 8-8={s['sottrai_8d_both']:.3f} 12-12={s['sottrai_12d_both']:.3f} | "
          f"mul 7x1={s['mul_7x1']:.3f} 8x1={s['mul_8x1']:.3f} 12x1={s['mul_12x1']:.3f} "
          f"16x1={s['mul_16x1']:.3f} 20x1={s['mul_20x1']:.3f} | "
          f"4x2={s['mul_4x2']:.3f} 6x2={s['mul_6x2']:.3f} 8x2={s['mul_8x2']:.3f} "
          f"3x3={s['mul_3x3']:.3f} 4x3={s['mul_4x3']:.3f} 4x4={s['mul_4x4']:.3f} | "
          f"next20={s['next_20d']:.3f} cnt21-40={s['count_21_40']:.3f} | laws={s['laws_mean']:.3f}", flush=True)
    report = dict(
        regime="neurosleep_step5",
        base_ckpt=str(base_ckpt),
        seed=seed,
        steps=steps,
        params=params,
        train_seconds=round(train_seconds, 1),
        model_cfg=model.cfg.to_dict(),
        task_cfg=step5_tcfg.__dict__,
        curve=curve,
        exam=exam,
    )
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report




def train_continual_step6(base_ckpt: Path, out_dir: Path, steps: int = 4000,
                          batch_size: int = 96, lr: float = 9e-4,
                          replay_ratio: float = 0.45, kd_start: float = 1.2,
                          kd_end: float = 0.12, long_every: int = 3,
                          seed: int = 1, device: str | None = None) -> dict[str, Any]:
    """Continual NeuroSleep Step 6: add Euclidean division onto a Steps 1-5 champion (25 tasks total)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = dev.startswith("cuda")

    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)

    base_model, base_tcfg, _ = load_checkpoint(base_ckpt, device=dev)
    teacher = copy.deepcopy(base_model).eval().requires_grad_(False)
    model = expand_model_vocab(base_model, VOCAB_SIZE)
    for mod in list(model.modules()) + list(teacher.modules()):
        if isinstance(mod, torch.nn.RNNBase):
            mod.flatten_parameters()

    step6_tcfg = TaskConfig(
        mode=base_tcfg.mode,
        max_count=base_tcfg.max_count,
        max_digits=base_tcfg.max_digits,
        place_digits=base_tcfg.place_digits,
        aloud_count=base_tcfg.aloud_count,
        include_step4=True,
        cmp_scratchpad=base_tcfg.cmp_scratchpad,
        include_step5=True,
        include_step6=True,
        cmp_mixed_scratchpad=base_tcfg.cmp_mixed_scratchpad,
    )
    long_set = set(LONG_TASKS) | ({"cmp_objects", "cmp_mixed"} if base_tcfg.cmp_mixed_scratchpad else set())
    past_long = tuple(t for t in active_tasks(base_tcfg) if t in long_set)
    past_compact = tuple(t for t in active_tasks(base_tcfg) if t not in long_set)
    params = model.count_parameters()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=use_cuda)
    warmup = max(150, steps // 12)
    t0 = time.perf_counter()
    curve: list[dict[str, float]] = []

    n_new = max(32, batch_size - int(round(batch_size * replay_ratio)))
    n_rep_c = max(16, int(round(batch_size * replay_ratio)))
    n_rep_l = max(16, int(round((batch_size // 2) * replay_ratio)))
    new_sampler = LengthBucketSampler(rng, n_new, STEP6_TASKS, step6_tcfg, weights=DEFAULT_TASK_WEIGHTS)
    rep_c_sampler = LengthBucketSampler(rng, n_rep_c, past_compact, base_tcfg, weights=DEFAULT_TASK_WEIGHTS)
    rep_l_sampler = LengthBucketSampler(rng, n_rep_l, past_long, base_tcfg, weights=DEFAULT_TASK_WEIGHTS)

    model.train()
    for step in range(1, steps + 1):
        cur_lr = _cosine_lr(step, steps, lr, warmup)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        prog = (step - 1) / max(steps - 1, 1)
        cur_kd = kd_end + 0.5 * (kd_start - kd_end) * (1.0 + math.cos(math.pi * prog))

        is_long_rep = (step % long_every == 0)
        new_pairs = new_sampler.next_batch()
        rep_pairs = rep_l_sampler.next_batch() if is_long_rep else rep_c_sampler.next_batch()
        x_new, y_new, pfx_new = collate(new_pairs, dev)
        x_rep, y_rep, pfx_rep = collate(rep_pairs, dev)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            logits_new = model(x_new, prefix_lens=pfx_new)
            logits_rep = model(x_rep, prefix_lens=pfx_rep)
            with torch.no_grad():
                t_logits_rep = teacher(x_rep, prefix_lens=pfx_rep)

        loss_new = _seq_loss(logits_new, y_new)
        loss_rep = _seq_loss(logits_rep, y_rep)
        loss_kd = _kd_loss(logits_rep, t_logits_rep, y_rep)
        loss = (1.0 - replay_ratio) * loss_new + replay_ratio * loss_rep + cur_kd * loss_kd

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 500 == 0 or step == steps:
            elapsed = time.perf_counter() - t0
            curve.append(dict(step=step, loss=float(loss.item()), loss_new=float(loss_new.item()),
                              loss_rep=float(loss_rep.item()), loss_kd=float(loss_kd.item()),
                              kd_w=round(cur_kd, 3), seconds=round(elapsed, 1)))
            print(f"[neurosleep step6 s={seed}] step {step}/{steps} loss={loss.item():.4f} "
                  f"(new={loss_new.item():.4f} rep={loss_rep.item():.4f} kd={loss_kd.item():.4f} kw={cur_kd:.2f}) ({elapsed:.0f}s)",
                  flush=True)

    train_seconds = time.perf_counter() - t0
    save_checkpoint(out_dir / "model.pt", model, step6_tcfg, extra=dict(
        regime="neurosleep_step6", base_ckpt=str(base_ckpt), seed=seed, steps=steps, params=params,
        train_seconds=train_seconds,
    ))
    exam = full_exam(model, step6_tcfg, dev)
    s = exam["summary"]
    d = step6_tcfg.max_digits
    print(f"  -> STEP6 NEUROSLEEP EXAM seen={s['seen_mean']:.3f} | 12+12={s['somma_12d_both']:.3f} "
          f"16+16={s['somma_16d_both']:.3f} 20+20={s['somma_20d_both']:.3f} | "
          f"sub {d}-{d}={s['sottrai_seen_max_both']:.3f} 8-8={s['sottrai_8d_both']:.3f} 12-12={s['sottrai_12d_both']:.3f} | "
          f"mul 8x1={s['mul_8x1']:.3f} 12x1={s['mul_12x1']:.3f} 20x1={s['mul_20x1']:.3f} 6x2={s['mul_6x2']:.3f} 4x3={s['mul_4x3']:.3f} 4x4={s['mul_4x4']:.3f} | "
          f"div 7/1={s['div_7_1']:.3f} 8/1={s['div_8_1']:.3f} 12/1={s['div_12_1']:.3f} 16/1={s['div_16_1']:.3f} 20/1={s['div_20_1']:.3f} "
          f"4/2={s['div_4_2']:.3f} 6/2={s['div_6_2']:.3f} 8/2={s['div_8_2']:.3f} | "
          f"next20={s['next_20d']:.3f} cnt21-40={s['count_21_40']:.3f} | laws={s['laws_mean']:.3f}", flush=True)
    report = dict(
        regime="neurosleep_step6",
        base_ckpt=str(base_ckpt),
        seed=seed,
        steps=steps,
        params=params,
        train_seconds=round(train_seconds, 1),
        model_cfg=model.cfg.to_dict(),
        task_cfg=step6_tcfg.__dict__,
        curve=curve,
        exam=exam,
    )
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report



def train_continual_step7(base_ckpt: Path, out_dir: Path, steps: int = 4500,
                          batch_size: int = 96, lr: float = 8e-4,
                          replay_ratio: float = 0.45, kd_start: float = 1.2,
                          kd_end: float = 0.12, long_every: int = 3,
                          seed: int = 1, device: str | None = None) -> dict[str, Any]:
    """Continual NeuroSleep Step 7: add Boolean logic & set theory onto a Steps 1-6 champion (32 tasks total)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = dev.startswith("cuda")

    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)

    base_model, base_tcfg, _ = load_checkpoint(base_ckpt, device=dev)
    teacher = copy.deepcopy(base_model).eval().requires_grad_(False)
    model = expand_model_vocab(base_model, VOCAB_SIZE)
    for mod in list(model.modules()) + list(teacher.modules()):
        if isinstance(mod, torch.nn.RNNBase):
            mod.flatten_parameters()

    step7_tcfg = TaskConfig(
        mode=base_tcfg.mode,
        max_count=base_tcfg.max_count,
        max_digits=base_tcfg.max_digits,
        place_digits=base_tcfg.place_digits,
        aloud_count=base_tcfg.aloud_count,
        include_step4=True,
        cmp_scratchpad=base_tcfg.cmp_scratchpad,
        include_step5=True,
        include_step6=True,
        include_step7=True,
        cmp_mixed_scratchpad=base_tcfg.cmp_mixed_scratchpad,
    )
    long_set = set(LONG_TASKS) | ({"cmp_objects", "cmp_mixed"} if base_tcfg.cmp_mixed_scratchpad else set())
    past_long = tuple(t for t in active_tasks(base_tcfg) if t in long_set)
    past_compact = tuple(t for t in active_tasks(base_tcfg) if t not in long_set)
    params = model.count_parameters()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=use_cuda)
    warmup = max(150, steps // 12)
    t0 = time.perf_counter()
    curve: list[dict[str, float]] = []

    n_new = max(32, batch_size - int(round(batch_size * replay_ratio)))
    n_rep_c = max(16, int(round(batch_size * replay_ratio)))
    n_rep_l = max(16, int(round((batch_size // 2) * replay_ratio)))
    new_sampler = LengthBucketSampler(rng, n_new, STEP7_TASKS, step7_tcfg, weights=DEFAULT_TASK_WEIGHTS)
    rep_c_sampler = LengthBucketSampler(rng, n_rep_c, past_compact, base_tcfg, weights=DEFAULT_TASK_WEIGHTS)
    rep_l_sampler = LengthBucketSampler(rng, n_rep_l, past_long, base_tcfg, weights=DEFAULT_TASK_WEIGHTS)

    model.train()
    for step in range(1, steps + 1):
        cur_lr = _cosine_lr(step, steps, lr, warmup)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        prog = (step - 1) / max(steps - 1, 1)
        cur_kd = kd_end + 0.5 * (kd_start - kd_end) * (1.0 + math.cos(math.pi * prog))

        is_long_rep = (step % long_every == 0)
        new_pairs = new_sampler.next_batch()
        rep_pairs = rep_l_sampler.next_batch() if is_long_rep else rep_c_sampler.next_batch()
        x_new, y_new, pfx_new = collate(new_pairs, dev)
        x_rep, y_rep, pfx_rep = collate(rep_pairs, dev)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            logits_new = model(x_new, prefix_lens=pfx_new)
            logits_rep = model(x_rep, prefix_lens=pfx_rep)
            with torch.no_grad():
                t_logits_rep = teacher(x_rep, prefix_lens=pfx_rep)

        loss_new = _seq_loss(logits_new, y_new)
        loss_rep = _seq_loss(logits_rep, y_rep)
        loss_kd = _kd_loss(logits_rep, t_logits_rep, y_rep)
        loss = (1.0 - replay_ratio) * loss_new + replay_ratio * loss_rep + cur_kd * loss_kd

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 500 == 0 or step == steps:
            elapsed = time.perf_counter() - t0
            curve.append(dict(step=step, loss=float(loss.item()), loss_new=float(loss_new.item()),
                              loss_rep=float(loss_rep.item()), loss_kd=float(loss_kd.item()),
                              kd_w=round(cur_kd, 3), seconds=round(elapsed, 1)))
            print(f"[neurosleep step7 s={seed}] step {step}/{steps} loss={loss.item():.4f} "
                  f"(new={loss_new.item():.4f} rep={loss_rep.item():.4f} kd={loss_kd.item():.4f} kw={cur_kd:.2f}) ({elapsed:.0f}s)",
                  flush=True)

    train_seconds = time.perf_counter() - t0
    save_checkpoint(out_dir / "model.pt", model, step7_tcfg, extra=dict(
        regime="neurosleep_step7", base_ckpt=str(base_ckpt), seed=seed, steps=steps, params=params,
        train_seconds=train_seconds,
    ))
    exam = full_exam(model, step7_tcfg, dev)
    s = exam["summary"]
    print(f"  -> STEP7 NEUROSLEEP EXAM seen={s['seen_mean']:.3f} | 12+12={s['somma_12d_both']:.3f} "
          f"16+16={s['somma_16d_both']:.3f} 20+20={s['somma_20d_both']:.3f} | "
          f"sub 8-8={s['sottrai_8d_both']:.3f} | mul 8x1={s['mul_8x1']:.3f} 12x1={s['mul_12x1']:.3f} | "
          f"div 8/1={s['div_8_1']:.3f} | "
          f"logic 5-6={s['logic_5_6']:.3f} 7-9={s['logic_7_9']:.3f} | "
          f"mem12-20={s['member_12_20']:.3f} card21-32={s['card_21_32']:.3f} | "
          f"U={s['union_8_12']:.3f} I={s['inter_8_12']:.3f} D={s['diff_8_12']:.3f} Sub={s['subset_8_12']:.3f} | "
          f"laws={s['laws_mean']:.3f}", flush=True)
    report = dict(
        regime="neurosleep_step7",
        base_ckpt=str(base_ckpt),
        seed=seed,
        steps=steps,
        params=params,
        train_seconds=round(train_seconds, 1),
        model_cfg=model.cfg.to_dict(),
        task_cfg=step7_tcfg.__dict__,
        curve=curve,
        exam=exam,
    )
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report



def train_consolidate_step7(base_ckpt: Path, out_dir: Path, steps: int = 2500,
                            batch_size: int = 96, lr: float = 6e-4,
                            replay_ratio: float = 0.45, kd_start: float = 1.0,
                            kd_end: float = 0.10, long_every: int = 3,
                            seed: int = 1, device: str | None = None) -> dict[str, Any]:
    """Fase A — Targeted NeuroSleep consolidation on Steps 1-7 weak spots (cardinalita 0..20,
    appartiene comparator trace, 2-digit dividi LSB subtraction, sottrai, intersezione, differenza, logica)
    while distilling all unchanged past tasks from the frozen Step 7 teacher.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = dev.startswith("cuda")

    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)

    model, base_tcfg, _ = load_checkpoint(base_ckpt, device=dev)
    teacher = copy.deepcopy(model).eval().requires_grad_(False)
    for mod in list(model.modules()) + list(teacher.modules()):
        if isinstance(mod, torch.nn.RNNBase):
            mod.flatten_parameters()

    # Focus tasks (upgraded traces or highest-leverage weak spots — NOT distilled from old teacher!)
    focus_tasks = ("cardinalita", "appartiene", "dividi", "sottrai", "intersezione", "differenza", "logica")
    focus_weights = {
        "cardinalita": 2.4,
        "appartiene": 2.4,
        "dividi": 3.0,
        "sottrai": 2.2,
        "intersezione": 2.2,
        "differenza": 2.4,
        "logica": 1.8,
    }
    upgraded_no_kd = {"cardinalita", "appartiene", "dividi"}
    long_set = set(LONG_TASKS) | ({"cmp_objects", "cmp_mixed"} if base_tcfg.cmp_mixed_scratchpad else set())
    past_long = tuple(t for t in active_tasks(base_tcfg) if t in long_set)
    past_compact = tuple(t for t in active_tasks(base_tcfg) if t not in long_set and t not in upgraded_no_kd)

    params = model.count_parameters()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=use_cuda)
    warmup = max(100, steps // 12)
    t0 = time.perf_counter()
    curve: list[dict[str, float]] = []

    n_new = max(32, batch_size - int(round(batch_size * replay_ratio)))
    n_rep_c = max(16, int(round(batch_size * replay_ratio)))
    n_rep_l = max(16, int(round((batch_size // 2) * replay_ratio)))
    focus_sampler = LengthBucketSampler(rng, n_new, focus_tasks, base_tcfg, weights=focus_weights)
    rep_c_sampler = LengthBucketSampler(rng, n_rep_c, past_compact, base_tcfg, weights=DEFAULT_TASK_WEIGHTS)
    rep_l_sampler = LengthBucketSampler(rng, n_rep_l, past_long, base_tcfg, weights=DEFAULT_TASK_WEIGHTS)

    model.train()
    for step in range(1, steps + 1):
        cur_lr = _cosine_lr(step, steps, lr, warmup)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        prog = (step - 1) / max(steps - 1, 1)
        cur_kd = kd_end + 0.5 * (kd_start - kd_end) * (1.0 + math.cos(math.pi * prog))

        is_long_rep = (step % long_every == 0)
        new_pairs = focus_sampler.next_batch()
        rep_pairs = rep_l_sampler.next_batch() if is_long_rep else rep_c_sampler.next_batch()
        x_new, y_new, pfx_new = collate(new_pairs, dev)
        x_rep, y_rep, pfx_rep = collate(rep_pairs, dev)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            logits_new = model(x_new, prefix_lens=pfx_new)
            logits_rep = model(x_rep, prefix_lens=pfx_rep)
            with torch.no_grad():
                t_logits_rep = teacher(x_rep, prefix_lens=pfx_rep)

        loss_new = _seq_loss(logits_new, y_new)
        loss_rep = _seq_loss(logits_rep, y_rep)
        loss_kd = _kd_loss(logits_rep, t_logits_rep, y_rep)
        loss = (1.0 - replay_ratio) * loss_new + replay_ratio * loss_rep + cur_kd * loss_kd

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 500 == 0 or step == steps:
            elapsed = time.perf_counter() - t0
            curve.append(dict(step=step, loss=float(loss.item()), loss_new=float(loss_new.item()),
                              loss_rep=float(loss_rep.item()), loss_kd=float(loss_kd.item()),
                              kd_w=round(cur_kd, 3), seconds=round(elapsed, 1)))
            print(f"[consolidate step7 s={seed}] step {step}/{steps} loss={loss.item():.4f} "
                  f"(focus={loss_new.item():.4f} rep={loss_rep.item():.4f} kd={loss_kd.item():.4f} kw={cur_kd:.2f}) ({elapsed:.0f}s)",
                  flush=True)

    train_seconds = time.perf_counter() - t0
    save_checkpoint(out_dir / "model.pt", model, base_tcfg, extra=dict(
        regime="consolidate_step7", base_ckpt=str(base_ckpt), seed=seed, steps=steps, params=params,
        train_seconds=train_seconds,
    ))
    exam = full_exam(model, base_tcfg, dev)
    s = exam["summary"]
    print(f"  -> CONSOLIDATE STEP7 EXAM seen={s['seen_mean']:.3f} | 12+12={s['somma_12d_both']:.3f} "
          f"sub8-8={s['sottrai_8d_both']:.3f} | mul20x1={s['mul_20x1']:.3f} | "
          f"div8/1={s['div_8_1']:.3f} div4/2={s['div_4_2']:.3f} | "
          f"logic7-9={s['logic_7_9']:.3f} | mem12-20={s['member_12_20']:.3f} card21-32={s['card_21_32']:.3f} | "
          f"U={s['union_8_12']:.3f} I={s['inter_8_12']:.3f} D={s['diff_8_12']:.3f} | laws={s['laws_mean']:.3f}",
          flush=True)
    report = dict(
        regime="consolidate_step7",
        base_ckpt=str(base_ckpt),
        seed=seed,
        steps=steps,
        params=params,
        train_seconds=round(train_seconds, 1),
        model_cfg=model.cfg.to_dict(),
        task_cfg=base_tcfg.__dict__,
        curve=curve,
        exam=exam,
    )
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report



def train_continual_step8(base_ckpt: Path, out_dir: Path, steps: int = 4000,
                          batch_size: int = 96, lr: float = 8e-4,
                          replay_ratio: float = 0.45, kd_start: float = 1.2,
                          kd_end: float = 0.12, long_every: int = 3,
                          seed: int = 1, device: str | None = None) -> dict[str, Any]:
    """Continual NeuroSleep Step 8: add Symbolic Variables, Linear Algebra (valuta, risolvi)
    and Multi-Hop Deduction (deduci) onto a Steps 1-7 champion (35 tasks total, VOCAB_SIZE=81).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = dev.startswith("cuda")

    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)

    base_model, base_tcfg, _ = load_checkpoint(base_ckpt, device=dev)
    teacher = copy.deepcopy(base_model).eval().requires_grad_(False)
    model = expand_model_vocab(base_model, VOCAB_SIZE)
    for mod in list(model.modules()) + list(teacher.modules()):
        if isinstance(mod, torch.nn.RNNBase):
            mod.flatten_parameters()

    step8_tcfg = TaskConfig(
        mode=base_tcfg.mode,
        max_count=base_tcfg.max_count,
        max_digits=base_tcfg.max_digits,
        place_digits=base_tcfg.place_digits,
        aloud_count=base_tcfg.aloud_count,
        include_step4=True,
        cmp_scratchpad=base_tcfg.cmp_scratchpad,
        include_step5=True,
        include_step6=True,
        include_step7=True,
        include_step8=True,
        cmp_mixed_scratchpad=base_tcfg.cmp_mixed_scratchpad,
    )
    long_set = set(LONG_TASKS) | ({"cmp_objects", "cmp_mixed"} if base_tcfg.cmp_mixed_scratchpad else set())
    past_long = tuple(t for t in active_tasks(base_tcfg) if t in long_set)
    past_compact = tuple(t for t in active_tasks(base_tcfg) if t not in long_set)
    params = model.count_parameters()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=use_cuda)
    warmup = max(150, steps // 12)
    t0 = time.perf_counter()
    curve: list[dict[str, float]] = []

    n_new = max(32, batch_size - int(round(batch_size * replay_ratio)))
    n_rep_c = max(16, int(round(batch_size * replay_ratio)))
    n_rep_l = max(16, int(round((batch_size // 2) * replay_ratio)))
    new_sampler = LengthBucketSampler(rng, n_new, STEP8_TASKS, step8_tcfg, weights=DEFAULT_TASK_WEIGHTS)
    rep_c_sampler = LengthBucketSampler(rng, n_rep_c, past_compact, base_tcfg, weights=DEFAULT_TASK_WEIGHTS)
    rep_l_sampler = LengthBucketSampler(rng, n_rep_l, past_long, base_tcfg, weights=DEFAULT_TASK_WEIGHTS)

    model.train()
    for step in range(1, steps + 1):
        cur_lr = _cosine_lr(step, steps, lr, warmup)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        prog = (step - 1) / max(steps - 1, 1)
        cur_kd = kd_end + 0.5 * (kd_start - kd_end) * (1.0 + math.cos(math.pi * prog))

        is_long_rep = (step % long_every == 0)
        new_pairs = new_sampler.next_batch()
        rep_pairs = rep_l_sampler.next_batch() if is_long_rep else rep_c_sampler.next_batch()
        x_new, y_new, pfx_new = collate(new_pairs, dev)
        x_rep, y_rep, pfx_rep = collate(rep_pairs, dev)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            logits_new = model(x_new, prefix_lens=pfx_new)
            logits_rep = model(x_rep, prefix_lens=pfx_rep)
            with torch.no_grad():
                t_logits_rep = teacher(x_rep, prefix_lens=pfx_rep)

        loss_new = _seq_loss(logits_new, y_new)
        loss_rep = _seq_loss(logits_rep, y_rep)
        loss_kd = _kd_loss(logits_rep, t_logits_rep, y_rep)
        loss = (1.0 - replay_ratio) * loss_new + replay_ratio * loss_rep + cur_kd * loss_kd

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 500 == 0 or step == steps:
            elapsed = time.perf_counter() - t0
            curve.append(dict(step=step, loss=float(loss.item()), loss_new=float(loss_new.item()),
                              loss_rep=float(loss_rep.item()), loss_kd=float(loss_kd.item()),
                              kd_w=round(cur_kd, 3), seconds=round(elapsed, 1)))
            print(f"[neurosleep step8 s={seed}] step {step}/{steps} loss={loss.item():.4f} "
                  f"(new={loss_new.item():.4f} rep={loss_rep.item():.4f} kd={loss_kd.item():.4f} kw={cur_kd:.2f}) ({elapsed:.0f}s)",
                  flush=True)

    train_seconds = time.perf_counter() - t0
    save_checkpoint(out_dir / "model.pt", model, step8_tcfg, extra=dict(
        regime="neurosleep_step8", base_ckpt=str(base_ckpt), seed=seed, steps=steps, params=params,
        train_seconds=train_seconds,
    ))
    exam = full_exam(model, step8_tcfg, dev)
    s = exam["summary"]
    print(f"  -> STEP8 NEUROSLEEP EXAM seen={s['seen_mean']:.3f} | 12+12={s['somma_12d_both']:.3f} "
          f"mul20x1={s['mul_20x1']:.3f} | logic7-9={s['logic_7_9']:.3f} card21-32={s['card_21_32']:.3f} | "
          f"valuta6-8d={s['valuta_6_8d']:.3f} risolvi6-8d={s['risolvi_6_8d']:.3f} | "
          f"deduci6-8={s['deduci_6_8']:.3f} deduci9-10={s['deduci_9_10']:.3f} | laws={s['laws_mean']:.3f}",
          flush=True)
    report = dict(
        regime="neurosleep_step8",
        base_ckpt=str(base_ckpt),
        seed=seed,
        steps=steps,
        params=params,
        train_seconds=round(train_seconds, 1),
        model_cfg=model.cfg.to_dict(),
        task_cfg=step8_tcfg.__dict__,
        curve=curve,
        exam=exam,
    )
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report



def train_continual_step9(base_ckpt: Path, out_dir: Path, steps: int = 4500,
                          batch_size: int = 96, lr: float = 8e-4,
                          replay_ratio: float = 0.45, kd_start: float = 1.2,
                          kd_end: float = 0.12, long_every: int = 3,
                          seed: int = 1, device: str | None = None) -> dict[str, Any]:
    """Continual NeuroSleep Step 9: add List Sorting (`ordina`) & Recursive Euclidean GCD (`mcd`)
    + Subroutine Composition upgrade on `valuta`/`risolvi` + 0..99 universe on `cardinalita`/`appartiene`
    + 5-hop `deduci` onto a Steps 1-8 champion (37 tasks total, VOCAB_SIZE=83).

    Distills ONLY unchanged past tasks from the frozen Step 8 teacher so upgraded subroutine traces
    converge freely without teacher conflict.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = dev.startswith("cuda")

    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)

    base_model, base_tcfg, _ = load_checkpoint(base_ckpt, device=dev)
    teacher = copy.deepcopy(base_model).eval().requires_grad_(False)
    model = expand_model_vocab(base_model, VOCAB_SIZE)
    for mod in list(model.modules()) + list(teacher.modules()):
        if isinstance(mod, torch.nn.RNNBase):
            mod.flatten_parameters()

    step9_tcfg = TaskConfig(
        mode=base_tcfg.mode,
        max_count=base_tcfg.max_count,
        max_digits=base_tcfg.max_digits,
        place_digits=base_tcfg.place_digits,
        aloud_count=base_tcfg.aloud_count,
        include_step4=True,
        cmp_scratchpad=base_tcfg.cmp_scratchpad,
        include_step5=True,
        include_step6=True,
        include_step7=True,
        include_step8=True,
        include_step9=True,
        max_alg_digits=5,
        max_deduce_hops=5,
        max_sort_size=6,
        cmp_mixed_scratchpad=base_tcfg.cmp_mixed_scratchpad,
    )
    # New Step 9 tasks + upgraded subroutine/universe tasks (NOT distilled from old Step 8 teacher!)
    focus_tasks = ("ordina", "mcd", "valuta", "risolvi", "deduci", "cardinalita", "appartiene")
    focus_weights = {
        "ordina": 3.4,
        "mcd": 3.0,
        "valuta": 3.0,
        "risolvi": 3.2,
        "deduci": 2.4,
        "cardinalita": 2.0,
        "appartiene": 1.6,
    }
    upgraded_no_kd = {"valuta", "risolvi", "deduci", "cardinalita", "appartiene"}
    long_set = set(LONG_TASKS) | ({"cmp_objects", "cmp_mixed"} if base_tcfg.cmp_mixed_scratchpad else set())
    past_long = tuple(t for t in active_tasks(base_tcfg) if t in long_set)
    past_compact = tuple(t for t in active_tasks(base_tcfg) if t not in long_set and t not in upgraded_no_kd)

    params = model.count_parameters()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=use_cuda)
    warmup = max(150, steps // 12)
    t0 = time.perf_counter()
    curve: list[dict[str, float]] = []

    n_new = max(32, batch_size - int(round(batch_size * replay_ratio)))
    n_rep_c = max(16, int(round(batch_size * replay_ratio)))
    n_rep_l = max(16, int(round((batch_size // 2) * replay_ratio)))
    new_sampler = LengthBucketSampler(rng, n_new, focus_tasks, step9_tcfg, weights=focus_weights)
    rep_c_sampler = LengthBucketSampler(rng, n_rep_c, past_compact, base_tcfg, weights=DEFAULT_TASK_WEIGHTS)
    rep_l_sampler = LengthBucketSampler(rng, n_rep_l, past_long, base_tcfg, weights=DEFAULT_TASK_WEIGHTS)

    model.train()
    for step in range(1, steps + 1):
        cur_lr = _cosine_lr(step, steps, lr, warmup)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        prog = (step - 1) / max(steps - 1, 1)
        cur_kd = kd_end + 0.5 * (kd_start - kd_end) * (1.0 + math.cos(math.pi * prog))

        is_long_rep = (step % long_every == 0)
        new_pairs = new_sampler.next_batch()
        rep_pairs = rep_l_sampler.next_batch() if is_long_rep else rep_c_sampler.next_batch()
        x_new, y_new, pfx_new = collate(new_pairs, dev)
        x_rep, y_rep, pfx_rep = collate(rep_pairs, dev)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            logits_new = model(x_new, prefix_lens=pfx_new)
            logits_rep = model(x_rep, prefix_lens=pfx_rep)
            with torch.no_grad():
                t_logits_rep = teacher(x_rep, prefix_lens=pfx_rep)

        loss_new = _seq_loss(logits_new, y_new)
        loss_rep = _seq_loss(logits_rep, y_rep)
        loss_kd = _kd_loss(logits_rep, t_logits_rep, y_rep)
        loss = (1.0 - replay_ratio) * loss_new + replay_ratio * loss_rep + cur_kd * loss_kd

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 500 == 0 or step == steps:
            elapsed = time.perf_counter() - t0
            curve.append(dict(step=step, loss=float(loss.item()), loss_new=float(loss_new.item()),
                              loss_rep=float(loss_rep.item()), loss_kd=float(loss_kd.item()),
                              kd_w=round(cur_kd, 3), seconds=round(elapsed, 1)))
            print(f"[neurosleep step9 s={seed}] step {step}/{steps} loss={loss.item():.4f} "
                  f"(new={loss_new.item():.4f} rep={loss_rep.item():.4f} kd={loss_kd.item():.4f} kw={cur_kd:.2f}) ({elapsed:.0f}s)",
                  flush=True)

    train_seconds = time.perf_counter() - t0
    save_checkpoint(out_dir / "model.pt", model, step9_tcfg, extra=dict(
        regime="neurosleep_step9", base_ckpt=str(base_ckpt), seed=seed, steps=steps, params=params,
        train_seconds=train_seconds,
    ))
    exam = full_exam(model, step9_tcfg, dev)
    s = exam["summary"]
    print(f"  -> STEP9 NEUROSLEEP EXAM seen={s['seen_mean']:.3f} | 12+12={s['somma_12d_both']:.3f} "
          f"mul20x1={s['mul_20x1']:.3f} 4x4={s['mul_4x4']:.3f} | logic7-9={s['logic_7_9']:.3f} "
          f"card21-32={s['card_21_32']:.3f} | valuta6-8d={s['valuta_6_8d']:.3f} risolvi6-8d={s['risolvi_6_8d']:.3f} | "
          f"deduci6-8={s['deduci_6_8']:.3f} 9-10={s['deduci_9_10']:.3f} | "
          f"ordina7-10={s['ordina_7_10']:.3f} mcd3d={s['mcd_3d_ood']:.3f} | laws={s['laws_mean']:.3f}",
          flush=True)
    report = dict(
        regime="neurosleep_step9",
        base_ckpt=str(base_ckpt),
        seed=seed,
        steps=steps,
        params=params,
        train_seconds=round(train_seconds, 1),
        model_cfg=model.cfg.to_dict(),
        task_cfg=step9_tcfg.__dict__,
        curve=curve,
        exam=exam,
    )
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


class GrokfastEMA:
    """Vectorized multi-tensor Grokfast-EMA slow-gradient amplifier (Lee et al., 2024).

    100% task-agnostic: maintains an exponential moving average of gradients via fused
    `torch._foreach_*` CUDA kernels (<0.2 ms/step overhead!) and adds `lamb * ema` back
    into `p.grad` to accelerate the grokking transition from memorization to algorithmic circuits.
    """

    def __init__(self, model: MathNet, alpha: float = 0.98, lamb: float = 1.5):
        self.alpha = float(alpha)
        self.lamb = float(lamb)
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.ema: list[torch.Tensor] | None = None

    @torch.no_grad()
    def step(self) -> None:
        if self.lamb <= 0.0:
            return
        grads = [p.grad for p in self.params]
        if any(g is None for g in grads):
            # Fallback if some parameter received no gradient on this step
            if self.ema is None:
                self.ema = [torch.zeros_like(p) for p in self.params]
            for e, g in zip(self.ema, grads):
                if g is not None:
                    e.mul_(self.alpha).add_(g, alpha=1.0 - self.alpha)
                    g.add_(e, alpha=self.lamb)
            return
        if self.ema is None:
            self.ema = [g.detach().clone() for g in grads]
        else:
            torch._foreach_mul_(self.ema, self.alpha)
            torch._foreach_add_(self.ema, grads, alpha=1.0 - self.alpha)
        torch._foreach_add_(grads, self.ema, alpha=self.lamb)


def make_grok_optimizer(model: MathNet, lr: float, weight_decay: float = 0.08,
                        use_cuda: bool = False) -> torch.optim.AdamW:
    """Selective decoupled AdamW for grokking: applies strong weight decay ONLY to 2D+
    linear/recurrent projection weights, keeping embeddings, LayerNorms, and biases un-decayed.
    """
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and not name.startswith("tok.") and not name.startswith("head."):
            decay.append(p)
        else:
            no_decay.append(p)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, fused=use_cuda)


class AdaptiveReplayController:
    """Fast single-batched Error-driven NeuroSleep replay controller: probes held-out `dev` accuracy
    across all replay tasks in ONE length-grouped batched `generate()` call (~5-8x faster!)
    and dynamically boosts sampling weights on any slipping task.
    """

    def __init__(self, base_weights: dict[str, float], boost: float = 3.0, n_probe: int = 8):
        self.base_weights = dict(base_weights)
        self.boost = boost
        self.n_probe = n_probe
        self.history: list[dict[str, Any]] = []

    def update(self, model: MathNet, sampler: LengthBucketSampler, cfg: TaskConfig,
               device: str, step: int,
               extra_samplers: tuple[LengthBucketSampler, ...] = ()) -> dict[str, float]:
        from neurosleep.models import generate
        from neurosleep.tasks import make_example
        from neurosleep.vocab import extract_final

        all_samplers = (sampler,) + tuple(extra_samplers)
        probe_tasks = tuple(dict.fromkeys(t for sp in all_samplers for t in sp.tasks))

        was_training = model.training
        model.eval()
        probe_rng = random.Random(7000 + step)
        all_qs: list[list[int]] = []
        all_meta: list[tuple[str, list[int] | None]] = []
        max_gold = 32
        for t in probe_tasks:
            for _ in range(self.n_probe):
                try:
                    q, gold = make_example(t, probe_rng, cfg, split="dev")
                except RuntimeError:
                    q, gold = make_example(t, probe_rng, cfg, split="train")
                all_qs.append(q)
                all_meta.append((t, extract_final(gold)))
                if len(gold) > max_gold:
                    max_gold = len(gold)
        preds = generate(model, all_qs, device, max_new=min(max_gold + 24, 260), chunk=128)
        model.train(was_training)

        hits: dict[str, int] = {t: 0 for t in probe_tasks}
        counts: dict[str, int] = {t: 0 for t in probe_tasks}
        for (t, exp), p in zip(all_meta, preds):
            counts[t] += 1
            if exp is not None and extract_final(p) == exp:
                hits[t] += 1

        updated: dict[str, float] = dict(self.base_weights)
        weak: list[tuple[str, float, float]] = []
        for t in probe_tasks:
            acc = hits[t] / max(counts[t], 1)
            bw = self.base_weights.get(t, 1.0)
            nw = round(bw * (1.0 + self.boost * (1.0 - acc)), 3)
            updated[t] = nw
            if acc < 1.0:
                weak.append((t, round(acc, 3), nw))
        for sp in all_samplers:
            sp.weights = updated
            sp._queue.clear()
        weak.sort(key=lambda r: r[1])
        self.history.append(dict(step=step, weak=weak[:5]))
        if weak:
            top_s = ", ".join(f"{t}={acc:.0%}(w={nw:.1f})" for t, acc, nw in weak[:4])
            print(f"  [adaptive-sleep step {step}] boosted replay -> {top_s}", flush=True)
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        return updated


def train_continual_step10(base_ckpt: Path, out_dir: Path, steps: int = 3800,
                           batch_size: int = 96, lr: float = 7e-4,
                           replay_ratio: float = 0.45, kd_start: float = 1.1,
                           kd_end: float = 0.10, long_every: int = 3,
                           adapt_every: int = 600, seed: int = 1,
                           device: str | None = None) -> dict[str, Any]:
    """Strada 1 (Step 10): Continual NeuroSleep with Adaptive Error-Driven Replay upgrading:
    - `logica` to O(N) parallel innermost-layer reduction + 40% sensitivity-1 anti-shortcut trees
    - `deduci` to Horn clauses (`a e b implica c`) + adversarial DAGs
    - `risolvi` to 2-sided linear equations (`a*x +/- b ~ c*x +/- d`) via subroutine composition
    - `mcd` to hybrid subtractive-Euclidean steps (zero 2-digit modulo guessing)
    while distilling ONLY unchanged tasks from the frozen Step 9 teacher!
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = dev.startswith("cuda")

    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)

    model, base_tcfg, _ = load_checkpoint(base_ckpt, device=dev)
    teacher = copy.deepcopy(model).eval().requires_grad_(False)
    for mod in list(model.modules()) + list(teacher.modules()):
        if isinstance(mod, torch.nn.RNNBase):
            mod.flatten_parameters()

    step10_tcfg = TaskConfig(
        mode=base_tcfg.mode,
        max_count=base_tcfg.max_count,
        max_digits=base_tcfg.max_digits,
        place_digits=base_tcfg.place_digits,
        aloud_count=base_tcfg.aloud_count,
        include_step4=True,
        cmp_scratchpad=base_tcfg.cmp_scratchpad,
        include_step5=True,
        include_step6=True,
        include_step7=True,
        include_step8=True,
        include_step9=True,
        max_alg_digits=5,
        max_deduce_hops=5,
        max_sort_size=6,
        cmp_mixed_scratchpad=base_tcfg.cmp_mixed_scratchpad,
    )
    focus_tasks = ("logica", "deduci", "risolvi", "mcd", "valuta", "ordina")
    focus_weights = {
        "logica": 3.6,
        "deduci": 3.2,
        "risolvi": 3.2,
        "mcd": 3.0,
        "valuta": 1.6,
        "ordina": 1.6,
    }
    upgraded_no_kd = {"logica", "deduci", "risolvi", "mcd"}
    long_set = set(LONG_TASKS) | ({"cmp_objects", "cmp_mixed"} if base_tcfg.cmp_mixed_scratchpad else set())
    past_long = tuple(t for t in active_tasks(step10_tcfg) if t in long_set)
    past_compact = tuple(t for t in active_tasks(step10_tcfg) if t not in long_set and t not in upgraded_no_kd)

    params = model.count_parameters()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=use_cuda)
    warmup = max(150, steps // 12)
    t0 = time.perf_counter()
    curve: list[dict[str, float]] = []

    # 2x gradient accumulation + sequential new/rep backward keeps effective bs=96
    # while cutting peak VRAM ~4x (<1.3 GB) so 4 GB RTX 3050 NEVER spills to Windows shared RAM!
    grad_accum = 2 if batch_size >= 64 else 1
    micro_bs = max(16, batch_size // grad_accum)
    n_new = max(16, micro_bs - int(round(micro_bs * replay_ratio)))
    n_rep_c = max(12, int(round(micro_bs * replay_ratio)))
    n_rep_l = max(12, int(round((micro_bs // 2) * replay_ratio)))
    new_sampler = LengthBucketSampler(rng, n_new, focus_tasks, step10_tcfg, weights=focus_weights)
    rep_c_sampler = LengthBucketSampler(rng, n_rep_c, past_compact, step10_tcfg, weights=DEFAULT_TASK_WEIGHTS)
    rep_l_sampler = LengthBucketSampler(rng, n_rep_l, past_long, step10_tcfg, weights=DEFAULT_TASK_WEIGHTS)
    adaptive = AdaptiveReplayController(DEFAULT_TASK_WEIGHTS, boost=3.0, n_probe=8)

    model.train()
    for step in range(1, steps + 1):
        cur_lr = _cosine_lr(step, steps, lr, warmup)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        prog = (step - 1) / max(steps - 1, 1)
        cur_kd = kd_end + 0.5 * (kd_start - kd_end) * (1.0 + math.cos(math.pi * prog))

        if adapt_every > 0 and step % adapt_every == 0 and step < steps:
            adaptive.update(model, rep_c_sampler, step10_tcfg, dev, step)

        is_long_rep = (step % long_every == 0)
        opt.zero_grad(set_to_none=True)
        tot_l, tot_new, tot_rep, tot_kd = 0.0, 0.0, 0.0, 0.0
        for _ in range(grad_accum):
            new_pairs = new_sampler.next_batch()
            x_new, y_new, pfx_new = collate(new_pairs, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                logits_new = model(x_new, prefix_lens=pfx_new)
            loss_new = _seq_loss(logits_new, y_new)
            l_new_scaled = ((1.0 - replay_ratio) * loss_new) / grad_accum
            l_new_scaled.backward()
            tot_new += float(loss_new.item()) / grad_accum
            tot_l += float(l_new_scaled.item())
            del logits_new, loss_new, l_new_scaled, x_new, y_new, pfx_new

            rep_pairs = rep_l_sampler.next_batch() if is_long_rep else rep_c_sampler.next_batch()
            x_rep, y_rep, pfx_rep = collate(rep_pairs, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                logits_rep = model(x_rep, prefix_lens=pfx_rep)
                with torch.no_grad():
                    t_logits_rep = teacher(x_rep, prefix_lens=pfx_rep)
            loss_rep = _seq_loss(logits_rep, y_rep)
            loss_kd = _kd_loss(logits_rep, t_logits_rep, y_rep)
            l_rep_scaled = (replay_ratio * loss_rep + cur_kd * loss_kd) / grad_accum
            l_rep_scaled.backward()
            tot_rep += float(loss_rep.item()) / grad_accum
            tot_kd += float(loss_kd.item()) / grad_accum
            tot_l += float(l_rep_scaled.item())
            del logits_rep, t_logits_rep, loss_rep, loss_kd, l_rep_scaled, x_rep, y_rep, pfx_rep

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 500 == 0 or step == steps:
            elapsed = time.perf_counter() - t0
            curve.append(dict(step=step, loss=tot_l, loss_new=tot_new,
                              loss_rep=tot_rep, loss_kd=tot_kd,
                              kd_w=round(cur_kd, 3), seconds=round(elapsed, 1)))
            print(f"[neurosleep step10 s={seed}] step {step}/{steps} loss={tot_l:.4f} "
                  f"(new={tot_new:.4f} rep={tot_rep:.4f} kd={tot_kd:.4f} kw={cur_kd:.2f}) ({elapsed:.0f}s)",
                  flush=True)

    train_seconds = time.perf_counter() - t0
    save_checkpoint(out_dir / "model.pt", model, step10_tcfg, extra=dict(
        regime="neurosleep_step10", base_ckpt=str(base_ckpt), seed=seed, steps=steps, params=params,
        train_seconds=train_seconds,
    ))
    exam = full_exam(model, step10_tcfg, dev)
    s = exam["summary"]
    print(f"  -> STEP10 NEUROSLEEP EXAM seen={s['seen_mean']:.3f} | 12+12={s['somma_12d_both']:.3f} "
          f"mul20x1={s['mul_20x1']:.3f} | logic7-9={s['logic_7_9']:.3f}(tr={s['logic_7_9_trace']:.3f}) "
          f"sens1={s['logic_adv_sens1']:.3f}(tr={s['logic_adv_sens1_trace']:.3f}) | "
          f"horn={s['deduci_horn_ood']:.3f}(tr={s['deduci_horn_trace']:.3f}) | "
          f"risolvi2={s['risolvi_2sided_ood']:.3f} mcd3d={s['mcd_3d_ood']:.3f} | laws={s['laws_mean']:.3f}",
          flush=True)
    report = dict(
        regime="neurosleep_step10",
        base_ckpt=str(base_ckpt),
        seed=seed,
        steps=steps,
        params=params,
        train_seconds=round(train_seconds, 1),
        model_cfg=model.cfg.to_dict(),
        task_cfg=step10_tcfg.__dict__,
        curve=curve,
        adaptive_history=adaptive.history,
        exam=exam,
    )
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def train_v5_curriculum(out_dir: Path, stage1_steps: int = 6500, stage2_steps: int = 5500,
                        batch_size: int = 96, lr: float = 9e-4, long_every: int = 3,
                        adapt_every: int = 750, seed: int = 1,
                        device: str | None = None,
                        stage1_ckpt: Path | None = None,
                        resume_stage2: Path | None = None,
                        save_every: int = 500) -> dict[str, Any]:
    """Strada 2: Clean 2-Stage Unified Curriculum for `Prefix-Pointer v5` (~3.6M params,
    width=192, depth=6, heads=12, 3 Shift+DualBookmark layers at Blocks 0/2/4 = 36 pointer heads):
      - Stage 1 (Arithmetic Foundation): All 25 tasks of Gradini 1-6 from scratch (`VOCAB_SIZE=83` ready!),
        or skipped when `stage1_ckpt` is provided.
      - Stage 2 (Symbolic Reasoning + Adaptive NeuroSleep): Adds all 12 tasks of Gradini 7-9
        (O(N) logic + sens-1, sets 0..99, subroutine valuta/risolvi 1&2-sided, Horn deduci, ordina, hybrid mcd)
        with 45% adaptive error-driven replay + cosine teacher KD (1.2 -> 0.12) across all 37 tasks,
        saving resumable checkpoints every `save_every` steps!
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = dev.startswith("cuda")

    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)

    mcfg = ModelConfig(arch="prefix_pointer_v5", width=192, depth=6, heads=12, pos="alibi", recurrent=True, vocab_size=VOCAB_SIZE)
    s1_tcfg = TaskConfig(
        mode="lsb", max_digits=7, place_digits=7, include_step4=True, cmp_scratchpad=True,
        include_step5=True, include_step6=True, cmp_mixed_scratchpad=False,
    )
    s2_tcfg = TaskConfig(
        mode="lsb", max_digits=7, place_digits=7, include_step4=True, cmp_scratchpad=True,
        include_step5=True, include_step6=True, include_step7=True, include_step8=True,
        include_step9=True, max_alg_digits=5, max_deduce_hops=5, max_sort_size=6,
        cmp_mixed_scratchpad=False,
    )

    grad_accum = 2 if batch_size >= 64 else 1
    micro_bs = max(16, batch_size // grad_accum)
    s1_tasks = active_tasks(s1_tcfg)
    long_set = set(LONG_TASKS)
    s1_long = tuple(t for t in s1_tasks if t in long_set)
    s1_compact = tuple(t for t in s1_tasks if t not in long_set)
    t0 = time.perf_counter()
    s1_curve: list[dict[str, float]] = []

    if stage1_ckpt is not None:
        model, _, _ = load_checkpoint(stage1_ckpt, device=dev)
        params = model.count_parameters()
        rep_p = stage1_ckpt.parent / "report.json"
        if rep_p.exists():
            try:
                s1_curve = json.loads(rep_p.read_text(encoding="utf-8")).get("curve", [])
            except Exception:
                s1_curve = []
        print(f"[v5-curriculum s={seed}] Loaded Stage 1 ckpt={stage1_ckpt} (params={params:,}), skipping directly to Stage 2!", flush=True)
    else:
        model = MathNet(mcfg).to(dev)
        params = model.count_parameters()
        print(f"[v5-curriculum s={seed}] Prefix-Pointer v5 params={params:,} (w=192, d=6, h=12, 3x DualBookmark Shift)", flush=True)

        # --- STAGE 1: Arithmetic Foundation (25 tasks, Steps 1-6) ---
        opt1 = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=use_cuda)
        c_sampler = LengthBucketSampler(rng, micro_bs, s1_compact, s1_tcfg, weights=DEFAULT_TASK_WEIGHTS)
        l_sampler = LengthBucketSampler(rng, max(16, micro_bs // 2), s1_long, s1_tcfg, weights=DEFAULT_TASK_WEIGHTS)

        model.train()
        for step in range(1, stage1_steps + 1):
            cur_lr = _cosine_lr(step, stage1_steps, lr, max(200, stage1_steps // 12))
            for g in opt1.param_groups:
                g["lr"] = cur_lr
            opt1.zero_grad(set_to_none=True)
            step_loss = 0.0
            is_long = (step % long_every == 0)
            for _ in range(grad_accum):
                pairs = l_sampler.next_batch() if is_long else c_sampler.next_batch()
                x, y, pfx = collate(pairs, dev)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                    logits = model(x, prefix_lens=pfx)
                loss = _seq_loss(logits, y) / grad_accum
                loss.backward()
                step_loss += float(loss.item())
                del logits, loss, x, y, pfx
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt1.step()
            if step % 500 == 0 or step == stage1_steps:
                el = time.perf_counter() - t0
                s1_curve.append(dict(step=step, loss=step_loss, seconds=round(el, 1)))
                print(f"[v5 stage1 s={seed}] step {step}/{stage1_steps} loss={step_loss:.4f} ({el:.0f}s)", flush=True)

        s1_dir = out_dir / "stage1_arith"
        s1_dir.mkdir(parents=True, exist_ok=True)
        save_checkpoint(s1_dir / "model.pt", model, s1_tcfg, extra=dict(regime="v5_stage1", seed=seed, steps=stage1_steps, params=params))
        s1_exam = full_exam(model, s1_tcfg, dev)
        (s1_dir / "report.json").write_text(json.dumps(dict(regime="v5_stage1", params=params, curve=s1_curve, exam=s1_exam), indent=2), encoding="utf-8")
        print(f"  -> V5 STAGE1 ARITH seen={s1_exam['summary']['seen_mean']:.3f} | 12+12={s1_exam['summary']['somma_12d_both']:.3f} "
              f"20+20={s1_exam['summary']['somma_20d_both']:.3f} mul20x1={s1_exam['summary']['mul_20x1']:.3f} "
              f"4x4={s1_exam['summary']['mul_4x4']:.3f} laws={s1_exam['summary']['laws_mean']:.3f}", flush=True)

    # --- STAGE 2: Adaptive NeuroSleep adding Steps 7-9 (37 tasks total) ---
    if use_cuda:
        torch.cuda.empty_cache()
    teacher = copy.deepcopy(model).eval().requires_grad_(False)
    for mod in list(model.modules()) + list(teacher.modules()):
        if isinstance(mod, torch.nn.RNNBase):
            mod.flatten_parameters()

    sym_tasks = STEP7_TASKS + STEP8_TASKS + STEP9_TASKS
    opt2 = torch.optim.AdamW(model.parameters(), lr=lr * 0.85, weight_decay=0.01, fused=use_cuda)
    replay_ratio = 0.45
    # 2x gradient accumulation in Stage 2 (micro_bs=48 x 2 = exact effective bs=96: 26 new + 22 rep per micro-batch)
    # Verified optimal on RTX 3050 4GB: 4.58 s/step, 2.33 GB alloc / 2.44 GB reserved even on worst-case mcd (len=137)!
    grad_accum_s2 = 2 if batch_size >= 64 else 1
    micro_bs_s2 = max(16, batch_size // grad_accum_s2)
    n_new = max(12, micro_bs_s2 - int(round(micro_bs_s2 * replay_ratio)))
    n_rep_c = max(10, int(round(micro_bs_s2 * replay_ratio)))
    n_rep_l = max(8, int(round((micro_bs_s2 // 2) * replay_ratio)))
    new_sampler = LengthBucketSampler(rng, n_new, sym_tasks, s2_tcfg, weights=DEFAULT_TASK_WEIGHTS)
    rep_c_sampler = LengthBucketSampler(rng, n_rep_c, s1_compact, s1_tcfg, weights=DEFAULT_TASK_WEIGHTS)
    rep_l_sampler = LengthBucketSampler(rng, n_rep_l, s1_long, s1_tcfg, weights=DEFAULT_TASK_WEIGHTS)
    adaptive = AdaptiveReplayController(DEFAULT_TASK_WEIGHTS, boost=3.0, n_probe=8)

    start_step = 1
    s2_curve: list[dict[str, float]] = []
    if resume_stage2 is not None and resume_stage2.exists():
        ck = torch.load(resume_stage2, map_location=dev)
        model.load_state_dict(ck["model"])
        if "opt" in ck:
            opt2.load_state_dict(ck["opt"])
        start_step = int(ck.get("step", 0)) + 1
        s2_curve = list(ck.get("s2_curve", []))
        adaptive.history = list(ck.get("adaptive_history", []))
        if "rep_weights" in ck:
            rep_c_sampler.weights = dict(ck["rep_weights"])
        print(f"[v5 stage2 s={seed}] Resumed Stage 2 from {resume_stage2} at step {start_step}/{stage2_steps}!", flush=True)

    t2 = time.perf_counter()
    model.train()
    for step in range(start_step, stage2_steps + 1):
        cur_lr = _cosine_lr(step, stage2_steps, lr * 0.85, max(150, stage2_steps // 12))
        for g in opt2.param_groups:
            g["lr"] = cur_lr
        prog = (step - 1) / max(stage2_steps - 1, 1)
        cur_kd = 0.12 + 0.5 * (1.2 - 0.12) * (1.0 + math.cos(math.pi * prog))

        if adapt_every > 0 and step % adapt_every == 0 and step < stage2_steps:
            adaptive.update(model, rep_c_sampler, s1_tcfg, dev, step)

        is_long_rep = (step % long_every == 0)
        opt2.zero_grad(set_to_none=True)
        tot_l, tot_new, tot_rep, tot_kd = 0.0, 0.0, 0.0, 0.0
        for _ in range(grad_accum_s2):
            new_pairs = new_sampler.next_batch()
            x_new, y_new, pfx_new = collate(new_pairs, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                logits_new = model(x_new, prefix_lens=pfx_new)
            loss_new = _seq_loss(logits_new, y_new)
            l_new_scaled = ((1.0 - replay_ratio) * loss_new) / grad_accum_s2
            l_new_scaled.backward()
            tot_new += float(loss_new.item()) / grad_accum_s2
            tot_l += float(l_new_scaled.item())
            del logits_new, loss_new, l_new_scaled, x_new, y_new, pfx_new

            rep_pairs = rep_l_sampler.next_batch() if is_long_rep else rep_c_sampler.next_batch()
            x_rep, y_rep, pfx_rep = collate(rep_pairs, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                logits_rep = model(x_rep, prefix_lens=pfx_rep)
                with torch.no_grad():
                    t_logits_rep = teacher(x_rep, prefix_lens=pfx_rep)
            loss_rep = _seq_loss(logits_rep, y_rep)
            loss_kd = _kd_loss(logits_rep, t_logits_rep, y_rep)
            l_rep_scaled = (replay_ratio * loss_rep + cur_kd * loss_kd) / grad_accum_s2
            l_rep_scaled.backward()
            tot_rep += float(loss_rep.item()) / grad_accum_s2
            tot_kd += float(loss_kd.item()) / grad_accum_s2
            tot_l += float(l_rep_scaled.item())
            del logits_rep, t_logits_rep, loss_rep, loss_kd, l_rep_scaled, x_rep, y_rep, pfx_rep

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt2.step()
        if use_cuda and step % 50 == 0:
            torch.cuda.empty_cache()

        if step % 250 == 0 or step == stage2_steps:
            el = time.perf_counter() - t2
            s2_curve.append(dict(step=step, loss=tot_l, loss_new=tot_new,
                                 loss_rep=tot_rep, loss_kd=tot_kd,
                                 kd_w=round(cur_kd, 3), seconds=round(el, 1)))
            print(f"[v5 stage2 s={seed}] step {step}/{stage2_steps} loss={tot_l:.4f} "
                  f"(new={tot_new:.4f} rep={tot_rep:.4f} kd={tot_kd:.4f} kw={cur_kd:.2f}) ({el:.0f}s)",
                  flush=True)
        if save_every > 0 and step % save_every == 0 and step < stage2_steps:
            torch.save(dict(
                model=model.state_dict(), opt=opt2.state_dict(), step=step,
                s2_curve=s2_curve, adaptive_history=adaptive.history,
                rep_weights=dict(rep_c_sampler.weights),
            ), out_dir / "stage2_latest.pt")
            print(f"  [checkpoint] saved {out_dir / 'stage2_latest.pt'} at step {step}", flush=True)

    total_seconds = time.perf_counter() - t0
    save_checkpoint(out_dir / "model.pt", model, s2_tcfg, extra=dict(
        regime="v5_unified_all", seed=seed, stage1_steps=stage1_steps, stage2_steps=stage2_steps,
        params=params, train_seconds=total_seconds,
    ))
    exam = full_exam(model, s2_tcfg, dev)
    s = exam["summary"]
    print(f"  -> V5 UNIFIED EXAM seen={s['seen_mean']:.3f} | 12+12={s['somma_12d_both']:.3f} 20+20={s['somma_20d_both']:.3f} | "
          f"mul20x1={s['mul_20x1']:.3f} 4x4={s['mul_4x4']:.3f} | sens1={s['logic_adv_sens1']:.3f}(tr={s['logic_adv_sens1_trace']:.3f}) | "
          f"horn={s['deduci_horn_ood']:.3f}(tr={s['deduci_horn_trace']:.3f}) | laws={s['laws_mean']:.3f}", flush=True)
    report = dict(
        regime="v5_unified_all",
        seed=seed,
        stage1_steps=stage1_steps,
        stage2_steps=stage2_steps,
        params=params,
        train_seconds=round(total_seconds, 1),
        model_cfg=model.cfg.to_dict(),
        task_cfg=s2_tcfg.__dict__,
        stage1_curve=s1_curve,
        stage2_curve=s2_curve,
        adaptive_history=adaptive.history,
        exam=exam,
    )
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def train_distill_v4_to_v5(teacher_ckpt: Path, out_dir: Path,
                           student_ckpt: Path | None = None,
                           steps: int = 6000, batch_size: int = 96, lr: float = 7e-4,
                           kd_start: float = 1.0, kd_end: float = 0.15,
                           long_every: int = 3, adapt_every: int = 750,
                           save_every: int = 1000, seed: int = 1,
                           device: str | None = None) -> dict[str, Any]:
    """Cross-Architecture NeuroSleep Knowledge Distillation:
    Transfers the 10-stage crystallized algorithms of `v4 Step 10` (1.91M, 97.7% seen, 86.8% laws)
    into the larger 3x Dual-Bookmark `Prefix-Pointer v5` (3.60M) across all 37 tasks:
      - 35 tasks (all arithmetic, sets, valuta, risolvi, ordina, mcd): CE + cosine KD from v4 Teacher.
      - `logica` & `deduci`: pure CE (zero KD) so v5 preserves & extends its superior Dual-Bookmark
        nested-tree traces and learns symmetric 50/50 Horn-clause premise ordering!
      - Adaptive Error-Driven Replay probes all compact tasks every `adapt_every` steps.
      - Powered by fused CUDA Shift-Bookmark kernel + Flash SDPA + Fused AdamW (~0.29 s/step!).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = dev.startswith("cuda")

    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)

    teacher, tcfg, _ = load_checkpoint(teacher_ckpt, device=dev)
    teacher.eval().requires_grad_(False)

    if student_ckpt is not None and student_ckpt.exists():
        model, _, _ = load_checkpoint(student_ckpt, device=dev)
        print(f"[distill v4->v5 s={seed}] Loaded warm v5 student from {student_ckpt}", flush=True)
    else:
        mcfg = ModelConfig(arch="prefix_pointer_v5", width=192, depth=6, heads=12, pos="alibi", recurrent=True, vocab_size=VOCAB_SIZE)
        model = MathNet(mcfg).to(dev)
        print(f"[distill v4->v5 s={seed}] Initialized fresh v5 student", flush=True)

    for mod in list(model.modules()) + list(teacher.modules()):
        if isinstance(mod, torch.nn.RNNBase):
            mod.flatten_parameters()

    params = model.count_parameters()
    print(f"[distill v4->v5 s={seed}] Teacher={teacher.cfg.arch} ({teacher.count_parameters():,}) -> "
          f"Student={model.cfg.arch} ({params:,}) | steps={steps} bs={batch_size} lr={lr}", flush=True)

    all_tasks = active_tasks(tcfg)
    long_set = set(LONG_TASKS) | ({"cmp_objects", "cmp_mixed"} if tcfg.cmp_mixed_scratchpad else set())
    pure_ce_tasks = ("logica", "deduci")
    pure_ce_set = set(pure_ce_tasks)
    kd_long = tuple(t for t in all_tasks if t in long_set)
    kd_compact = tuple(t for t in all_tasks if t not in long_set and t not in pure_ce_set)

    # Boost key OOD arithmetic & algebra tasks so v5 inherits v4's full 20d/4x4/subroutine mastery
    distill_weights = dict(DEFAULT_TASK_WEIGHTS)
    for k, v in (
        ("somma", 3.5), ("sottrai", 3.2), ("moltiplica", 4.5), ("dividi", 4.5),
        ("valuta", 3.2), ("risolvi", 3.4), ("ordina", 2.8), ("mcd", 2.8),
        ("unione", 2.2), ("intersezione", 2.4), ("differenza", 2.4), ("sottoinsieme", 2.2),
    ):
        distill_weights[k] = max(distill_weights.get(k, 1.0), v)
    pure_ce_weights = {"logica": 1.15, "deduci": 1.0}

    # grad_accum=3 (micro_bs=32 x 3 = exact effective bs=96: 24 KD + 8 pure-CE per micro-batch)
    # Keeps peak VRAM < 2.1 GB on RTX 3050 4GB even on worst-case mcd (len=137) -> zero WDDM paging!
    grad_accum = 3 if batch_size >= 64 else 1
    micro_bs = max(16, batch_size // grad_accum)
    n_ce = max(4, micro_bs // 4)          # 8 x 3 = 24 logica/deduci per step
    n_kd_c = max(12, micro_bs - n_ce)     # 24 x 3 = 72 KD compact per step (total = 96!)
    n_kd_l = max(8, (micro_bs - n_ce) // 2)

    kd_c_sampler = LengthBucketSampler(rng, n_kd_c, kd_compact, tcfg, weights=distill_weights)
    kd_l_sampler = LengthBucketSampler(rng, n_kd_l, kd_long, tcfg, weights=distill_weights)
    ce_sampler = LengthBucketSampler(rng, n_ce, pure_ce_tasks, tcfg, weights=pure_ce_weights)
    adaptive = AdaptiveReplayController(distill_weights, boost=3.0, n_probe=8)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=use_cuda)
    warmup = max(200, steps // 15)
    t0 = time.perf_counter()
    curve: list[dict[str, float]] = []

    model.train()
    for step in range(1, steps + 1):
        cur_lr = _cosine_lr(step, steps, lr, warmup)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        prog = (step - 1) / max(steps - 1, 1)
        cur_kd = kd_end + 0.5 * (kd_start - kd_end) * (1.0 + math.cos(math.pi * prog))

        if adapt_every > 0 and step % adapt_every == 0 and step < steps:
            adaptive.update(model, kd_c_sampler, tcfg, dev, step)

        is_long = (step % long_every == 0)
        opt.zero_grad(set_to_none=True)
        tot_l, tot_ce_kd, tot_kl, tot_pure = 0.0, 0.0, 0.0, 0.0
        for _ in range(grad_accum):
            # 1. Cross-arch KD batch (35 tasks from v4 Step 10 teacher)
            kd_pairs = kd_l_sampler.next_batch() if is_long else kd_c_sampler.next_batch()
            xk, yk, pfxk = collate(kd_pairs, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                lo_k = model(xk, prefix_lens=pfxk)
                with torch.no_grad():
                    t_lo_k = teacher(xk, prefix_lens=pfxk)
            l_ce = _seq_loss(lo_k, yk)
            l_kl = _kd_loss(lo_k, t_lo_k, yk)
            l_k_scaled = (0.75 * (l_ce + cur_kd * l_kl)) / grad_accum
            l_k_scaled.backward()
            tot_ce_kd += float(l_ce.item()) / grad_accum
            tot_kl += float(l_kl.item()) / grad_accum
            tot_l += float(l_k_scaled.item())
            del lo_k, t_lo_k, l_ce, l_kl, l_k_scaled, xk, yk, pfxk

            # 2. Pure-CE batch (`logica` O(N)+sens1 & symmetric Horn `deduci`)
            ce_pairs = ce_sampler.next_batch()
            xc, yc, pfxc = collate(ce_pairs, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                lo_c = model(xc, prefix_lens=pfxc)
            l_p = _seq_loss(lo_c, yc)
            l_p_scaled = (0.25 * l_p) / grad_accum
            l_p_scaled.backward()
            tot_pure += float(l_p.item()) / grad_accum
            tot_l += float(l_p_scaled.item())
            del lo_c, l_p, l_p_scaled, xc, yc, pfxc

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if use_cuda and step % 100 == 0:
            torch.cuda.empty_cache()

        if step % 500 == 0 or step == steps:
            el = time.perf_counter() - t0
            curve.append(dict(step=step, loss=tot_l, loss_ce=tot_ce_kd, loss_kl=tot_kl,
                              loss_pure=tot_pure, kd_w=round(cur_kd, 3), seconds=round(el, 1)))
            print(f"[distill v4->v5 s={seed}] step {step}/{steps} loss={tot_l:.4f} "
                  f"(ce={tot_ce_kd:.4f} kl={tot_kl:.4f} pure={tot_pure:.4f} kw={cur_kd:.2f}) ({el:.0f}s)",
                  flush=True)
        if save_every > 0 and step % save_every == 0 and step < steps:
            save_checkpoint(out_dir / "distill_latest.pt", model, tcfg, extra=dict(
                regime="v5_distilled_step10", step=step, params=params,
            ))
            print(f"  [checkpoint] saved {out_dir / 'distill_latest.pt'} at step {step}", flush=True)

    train_seconds = time.perf_counter() - t0
    save_checkpoint(out_dir / "model.pt", model, tcfg, extra=dict(
        regime="v5_distilled_step10", teacher_ckpt=str(teacher_ckpt),
        student_ckpt=str(student_ckpt) if student_ckpt else None,
        seed=seed, steps=steps, params=params, train_seconds=train_seconds,
    ))
    exam = full_exam(model, tcfg, dev)
    s = exam["summary"]
    print(f"  -> V5 DISTILLED EXAM seen={s['seen_mean']:.3f} | 12+12={s['somma_12d_both']:.3f} 16+16={s['somma_16d_both']:.3f} "
          f"20+20={s['somma_20d_both']:.3f} | mul20x1={s['mul_20x1']:.3f} 4x4={s['mul_4x4']:.3f} | "
          f"logic5-6={s['logic_5_6']:.3f} sens1={s['logic_adv_sens1']:.3f}(tr={s['logic_adv_sens1_trace']:.3f}) | "
          f"horn={s['deduci_horn_ood']:.3f}(tr={s['deduci_horn_trace']:.3f}) | "
          f"risolvi2={s['risolvi_2sided_ood']:.3f} mcd3d={s['mcd_3d_ood']:.3f} | laws={s['laws_mean']:.3f}", flush=True)
    report = dict(
        regime="v5_distilled_step10",
        teacher_ckpt=str(teacher_ckpt),
        student_ckpt=str(student_ckpt) if student_ckpt else None,
        seed=seed,
        steps=steps,
        params=params,
        train_seconds=round(train_seconds, 1),
        model_cfg=model.cfg.to_dict(),
        task_cfg=tcfg.__dict__,
        curve=curve,
        adaptive_history=adaptive.history,
        exam=exam,
    )
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
