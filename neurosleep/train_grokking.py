"""Optimized Grokking + Adaptive NeuroSleep training runners for Prefix-Pointer v5 (3.60M):
  - `train_v5_grokking_3stage`: Clean 3-stage Grokking curriculum (Stage A Steps 1-3 -> Stage B Steps 4-6
    -> Stage C Steps 7-10) using Selective Decoupled Weight Decay (wd=0.08 on 2D linear weights),
    Vectorized Grokfast-EMA, Fused CUDA Shift-Bookmark, Flash SDPA, Fused AdamW, and fast batched
    Adaptive Error-Driven Replay!
  - `train_continual_step_advanced`: Continual Grokking NeuroSleep for Gradino 11 (Extended Math),
    Gradino 12 (Nested Expressions, Inequalities, 2x2 Systems), and Gradino 13 (Modus Tollens,
    Contradiction, Mini-SAT/DPLL with Backtracking, Tautology).
  - `run_v5_full_roadmap`: Crash/shutdown-proof orchestrator running Parte 1 -> Step 11 -> Step 12 -> Step 13
    with automatic stage skipping when `model.pt` + `report.json` already exist on disk!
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

from neurosleep.exam import full_exam
from neurosleep.models import MathNet, ModelConfig, collate
from neurosleep.tasks import (
    ALL_TASKS, STEP4_TASKS, STEP5_TASKS, STEP6_TASKS, STEP7_TASKS, STEP8_TASKS, STEP9_TASKS,
    TaskConfig, active_tasks,
)
from neurosleep.tasks_advanced import STEP11_TASKS, STEP12_TASKS, STEP13_TASKS
from neurosleep.tasks_compositional import STEP15_TASKS
from neurosleep.tasks_fol import STEP14_TASKS
from neurosleep.train import (
    DEFAULT_TASK_WEIGHTS, LONG_TASKS, AdaptiveReplayController, GrokfastEMA,
    LengthBucketSampler, _cosine_lr, _kd_loss, _seq_loss, expand_model_vocab,
    load_checkpoint, make_grok_optimizer, save_checkpoint,
)
from neurosleep.vocab import VOCAB_SIZE

ADVANCED_TASK_WEIGHTS: dict[str, float] = {
    **DEFAULT_TASK_WEIGHTS,
    "somma": 5.5,
    "count": 4.5,
    "decimale": 2.8,
    "frazione": 3.0,
    "potenza": 1.6,
    "radice": 2.0,
    "modulo": 2.0,
    "calcola": 3.2,
    "disequazione": 2.2,
    "sistema": 3.2,
    "deduci_neg": 3.0,
    "soddisfa": 3.6,
    "tautologia": 2.4,
    "quantifica": 3.2,
    "filtra": 3.0,
    "sillogismo": 3.4,
}


def _flatten_rnns(*models: MathNet) -> None:
    for m in models:
        for mod in m.modules():
            if isinstance(mod, torch.nn.RNNBase):
                mod.flatten_parameters()


class ModelEMA:
    """Vectorized Exponential Moving Average of model weights (`torch._foreach_lerp_`, <0.5 ms/step, ~32 MB VRAM).
    Uses a smooth warmup ramp `min(decay, (1 + n) / (10 + n))` so early random weights decay away cleanly.
    """

    def __init__(self, model: MathNet, decay: float = 0.999):
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow: list[torch.Tensor] = [p.detach().clone().float() for p in model.parameters()]

    @torch.no_grad()
    def update(self, model: MathNet) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        params = [p.detach() for p in model.parameters()]
        if params and params[0].dtype == torch.float32:
            torch._foreach_lerp_(self.shadow, params, 1.0 - d)
        else:
            for s, p in zip(self.shadow, params):
                s.lerp_(p.float(), 1.0 - d)

    @torch.no_grad()
    def copy_to(self, model: MathNet) -> None:
        for s, p in zip(self.shadow, model.parameters()):
            p.copy_(s.to(dtype=p.dtype))


def _select_ema_or_raw_on_dev(model: MathNet, ema: ModelEMA, tcfg: TaskConfig,
                              device: str, n_probe: int = 6, seed: int = 9001) -> dict[str, Any]:
    """Held-out `split='dev'` shootout between raw final weights and EMA weights; installs winner in-place."""
    from neurosleep.models import generate
    from neurosleep.tasks import make_example
    from neurosleep.vocab import extract_final

    tasks = active_tasks(tcfg)
    rng = random.Random(seed)
    qs: list[list[int]] = []
    golds: list[list[int] | None] = []
    max_g = 32
    for t in tasks:
        for _ in range(n_probe):
            try:
                q, g = make_example(t, rng, tcfg, split="dev")
            except RuntimeError:
                q, g = make_example(t, rng, tcfg, split="train")
            qs.append(q)
            golds.append(extract_final(g))
            if len(g) > max_g:
                max_g = len(g)
    budget = min(max_g + 24, 260)

    def _eval_acc() -> float:
        model.eval()
        preds = generate(model, qs, device, max_new=budget, chunk=128)
        ok = sum(exp is not None and extract_final(p) == exp for exp, p in zip(golds, preds))
        return ok / max(len(golds), 1)

    raw_acc = _eval_acc()
    raw_backup = [p.detach().cpu().clone() for p in model.parameters()]
    ema.copy_to(model)
    ema_acc = _eval_acc()
    if ema_acc >= raw_acc:
        selected = "ema"
    else:
        with torch.no_grad():
            for src, p in zip(raw_backup, model.parameters()):
                p.copy_(src.to(device=p.device, dtype=p.dtype))
        selected = "raw"
    del raw_backup
    return dict(raw_dev_acc=round(raw_acc, 4), ema_dev_acc=round(ema_acc, 4), selected=selected)


def _continual_grok_loop(
    model: MathNet,
    teacher: MathNet,
    new_tasks: tuple[str, ...],
    past_compact: tuple[str, ...],
    past_long: tuple[str, ...],
    new_tcfg: TaskConfig,
    past_tcfg: TaskConfig,
    out_dir: Path,
    tag: str,
    steps: int,
    batch_size: int,
    lr: float,
    wd: float,
    grok_alpha: float,
    grok_lamb: float,
    replay_ratio: float,
    kd_start: float,
    kd_end: float,
    long_every: int,
    adapt_every: int,
    save_every: int,
    seed: int,
    dev: str,
    new_weights: dict[str, float] | None = None,
    rep_weights: dict[str, float] | None = None,
    ema: ModelEMA | None = None,
) -> tuple[list[dict[str, float]], list[dict[str, Any]], float]:
    """Shared ultra-fast continual NeuroSleep + Grokfast loop (effective bs=96, <2.4 GB VRAM)."""
    use_cuda = dev.startswith("cuda")
    rng = random.Random(seed)
    if model.cfg.width >= 256 and batch_size >= 64:
        grad_accum = 3
    elif batch_size >= 64:
        grad_accum = 2
    else:
        grad_accum = 1
    micro_bs = max(16, batch_size // grad_accum)
    n_new = max(12, micro_bs - int(round(micro_bs * replay_ratio)))
    n_rep_c = max(10, int(round(micro_bs * replay_ratio)))
    n_rep_l = max(8, int(round((micro_bs // 2) * replay_ratio)))

    nw = new_weights or ADVANCED_TASK_WEIGHTS
    rw = rep_weights or ADVANCED_TASK_WEIGHTS
    new_sampler = LengthBucketSampler(rng, n_new, new_tasks, new_tcfg, weights=nw)
    rep_c_sampler = LengthBucketSampler(rng, n_rep_c, past_compact, past_tcfg, weights=rw)
    rep_l_sampler = LengthBucketSampler(rng, n_rep_l, past_long, past_tcfg, weights=rw)
    adaptive = AdaptiveReplayController(rw, boost=2.0, n_probe=8)

    opt = make_grok_optimizer(model, lr=lr, weight_decay=wd, use_cuda=use_cuda)
    grok = GrokfastEMA(model, alpha=grok_alpha, lamb=grok_lamb)
    warmup = max(200, steps // 12)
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
            adaptive.update(model, rep_c_sampler, past_tcfg, dev, step, extra_samplers=(rep_l_sampler,))

        is_long = (step % long_every == 0)
        opt.zero_grad(set_to_none=True)
        tot_l, tot_new, tot_rep, tot_kd = 0.0, 0.0, 0.0, 0.0
        for _ in range(grad_accum):
            new_pairs = new_sampler.next_batch()
            x_new, y_new, pfx_new = collate(new_pairs, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                logits_new = model(x_new, prefix_lens=pfx_new)
            loss_new = _seq_loss(logits_new, y_new)
            l_ns = ((1.0 - replay_ratio) * loss_new) / grad_accum
            l_ns.backward()
            tot_new += float(loss_new.item()) / grad_accum
            tot_l += float(l_ns.item())
            del logits_new, loss_new, l_ns, x_new, y_new, pfx_new

            rep_pairs = rep_l_sampler.next_batch() if is_long else rep_c_sampler.next_batch()
            x_rep, y_rep, pfx_rep = collate(rep_pairs, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                logits_rep = model(x_rep, prefix_lens=pfx_rep)
                with torch.no_grad():
                    t_logits_rep = teacher(x_rep, prefix_lens=pfx_rep)
            loss_rep = _seq_loss(logits_rep, y_rep)
            loss_kd = _kd_loss(logits_rep, t_logits_rep, y_rep)
            l_rs = (replay_ratio * loss_rep + cur_kd * loss_kd) / grad_accum
            l_rs.backward()
            tot_rep += float(loss_rep.item()) / grad_accum
            tot_kd += float(loss_kd.item()) / grad_accum
            tot_l += float(l_rs.item())
            del logits_rep, t_logits_rep, loss_rep, loss_kd, l_rs, x_rep, y_rep, pfx_rep

        if step >= steps // 3:
            grok.step()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if ema is not None:
            ema.update(model)
        if use_cuda and step % 100 == 0:
            torch.cuda.empty_cache()

        if step % 500 == 0 or step == steps:
            el = time.perf_counter() - t0
            curve.append(dict(step=step, loss=tot_l, loss_new=tot_new,
                              loss_rep=tot_rep, loss_kd=tot_kd,
                              kd_w=round(cur_kd, 3), seconds=round(el, 1)))
            print(f"[{tag} s={seed}] step {step}/{steps} loss={tot_l:.4f} "
                  f"(new={tot_new:.4f} rep={tot_rep:.4f} kd={tot_kd:.4f} kw={cur_kd:.2f}) ({el:.0f}s)",
                  flush=True)
        if save_every > 0 and step % save_every == 0 and step < steps:
            save_checkpoint(out_dir / "ckpt_latest.pt", model, new_tcfg, extra=dict(
                regime=tag, step=step, seed=seed,
            ))
    return curve, adaptive.history, time.perf_counter() - t0


def train_v5_grokking_3stage(
    out_dir: Path,
    stageA_steps: int = 6500,
    stageB_steps: int = 5000,
    stageC_steps: int = 5500,
    batch_size: int = 96,
    lr: float = 8e-4,
    wd: float = 0.04,
    grok_alpha: float = 0.98,
    grok_lamb: float = 0.35,
    long_every: int = 3,
    adapt_every: int = 1200,
    save_every: int = 1000,
    seed: int = 1,
    device: str | None = None,
) -> dict[str, Any]:
    """Parte 1: 3-Stage Grokking Curriculum for `Prefix-Pointer v5` (3.60M, VOCAB_SIZE=99 ready!):
      - Stage A (Steps 1-3, 18 tasks): Pure grokking of somma 16-20d, conta 41-60, confronta 20d, place-value.
      - Stage B (Steps 4-6, +sottrai/moltiplica/dividi = 25 tasks): Grokking arithmetic with KD from Stage A.
      - Stage C (Steps 7-10, +all 12 symbolic tasks = 37 tasks): Grokking logic/sets/algebra/deduci/ordina/mcd
        with KD from Stage B protecting all 25 grokked arithmetic tasks!
    Automatically skips any completed stage whose `model.pt` + `report.json` already exist on disk.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = dev.startswith("cuda")

    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)

    mcfg = ModelConfig(
        arch="prefix_pointer_v5", width=192, depth=6, heads=12, pos="alibi",
        recurrent=True, vocab_size=VOCAB_SIZE,
    )
    tcfg_A = TaskConfig(mode="lsb", max_digits=7, place_digits=7, cmp_scratchpad=True, cmp_mixed_scratchpad=False)
    tcfg_B = TaskConfig(
        mode="lsb", max_digits=7, place_digits=7, cmp_scratchpad=True, cmp_mixed_scratchpad=False,
        include_step4=True, include_step5=True, include_step6=True,
    )
    tcfg_C = TaskConfig(
        mode="lsb", max_digits=7, place_digits=7, cmp_scratchpad=True, cmp_mixed_scratchpad=False,
        include_step4=True, include_step5=True, include_step6=True, include_step7=True,
        include_step8=True, include_step9=True, max_alg_digits=5, max_deduce_hops=5, max_sort_size=6,
    )

    dir_A = out_dir / "stageA_s13"
    dir_B = out_dir / "stageB_s46"
    long_set = set(LONG_TASKS)

    # --- STAGE A: Pure Steps 1-3 Grokking (18 tasks from scratch) ---
    if (dir_A / "model.pt").exists() and (dir_A / "report.json").exists():
        model, _, _ = load_checkpoint(dir_A / "model.pt", device=dev)
        params = model.count_parameters()
        print(f"[v5-grok] Stage A already complete -> loaded {dir_A / 'model.pt'} ({params:,} params)", flush=True)
    else:
        dir_A.mkdir(parents=True, exist_ok=True)
        model = MathNet(mcfg).to(dev)
        _flatten_rnns(model)
        params = model.count_parameters()
        print(f"[v5-grok Stage A s={seed}] params={params:,} vocab={VOCAB_SIZE} wd={wd} grok=({grok_alpha},{grok_lamb})", flush=True)

        rng_A = random.Random(seed)
        grad_accum = 2 if batch_size >= 64 else 1
        micro_bs = max(16, batch_size // grad_accum)
        sA_tasks = active_tasks(tcfg_A)
        sA_long = tuple(t for t in sA_tasks if t in long_set)
        sA_compact = tuple(t for t in sA_tasks if t not in long_set)
        c_sampler = LengthBucketSampler(rng_A, micro_bs, sA_compact, tcfg_A, weights=DEFAULT_TASK_WEIGHTS)
        l_sampler = LengthBucketSampler(rng_A, max(16, micro_bs // 2), sA_long, tcfg_A, weights=DEFAULT_TASK_WEIGHTS)
        optA = make_grok_optimizer(model, lr=lr, weight_decay=wd, use_cuda=use_cuda)
        grokA = GrokfastEMA(model, alpha=grok_alpha, lamb=grok_lamb)
        t0 = time.perf_counter()
        curveA: list[dict[str, float]] = []

        model.train()
        for step in range(1, stageA_steps + 1):
            cur_lr = _cosine_lr(step, stageA_steps, lr, max(200, stageA_steps // 12))
            for g in optA.param_groups:
                g["lr"] = cur_lr
            optA.zero_grad(set_to_none=True)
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
            if step >= stageA_steps // 3:
                grokA.step()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optA.step()
            if use_cuda and step % 150 == 0:
                torch.cuda.empty_cache()
            if step % 500 == 0 or step == stageA_steps:
                el = time.perf_counter() - t0
                curveA.append(dict(step=step, loss=step_loss, seconds=round(el, 1)))
                print(f"[v5-grok Stage A s={seed}] step {step}/{stageA_steps} loss={step_loss:.4f} ({el:.0f}s)", flush=True)
            if save_every > 0 and step % save_every == 0 and step < stageA_steps:
                save_checkpoint(dir_A / "ckpt_latest.pt", model, tcfg_A, extra=dict(regime="v5_grok_A", step=step))

        secA = time.perf_counter() - t0
        save_checkpoint(dir_A / "model.pt", model, tcfg_A, extra=dict(
            regime="v5_grok_A", seed=seed, steps=stageA_steps, params=params, train_seconds=secA,
        ))
        examA = full_exam(model, tcfg_A, dev)
        sA = examA["summary"]
        print(f"  -> STAGE A EXAM seen={sA['seen_mean']:.3f} | 12+12={sA['somma_12d_both']:.3f} "
              f"16+16={sA['somma_16d_both']:.3f} 20+20={sA['somma_20d_both']:.3f} "
              f"cmp20={sA['cmp_20d']:.3f} cnt41-60={sA['count_41_60']:.3f} laws={sA['laws_mean']:.3f}", flush=True)
        (dir_A / "report.json").write_text(json.dumps(dict(
            regime="v5_grok_A", params=params, train_seconds=round(secA, 1), curve=curveA, exam=examA,
        ), indent=2), encoding="utf-8")

    # --- STAGE B: Arithmetic Steps 4-6 Grokking (+sottrai, moltiplica, dividi = 25 tasks) ---
    if (dir_B / "model.pt").exists() and (dir_B / "report.json").exists():
        model, _, _ = load_checkpoint(dir_B / "model.pt", device=dev)
        print(f"[v5-grok] Stage B already complete -> loaded {dir_B / 'model.pt'}", flush=True)
    else:
        dir_B.mkdir(parents=True, exist_ok=True)
        if use_cuda:
            torch.cuda.empty_cache()
        teacher_A = copy.deepcopy(model).eval().requires_grad_(False)
        _flatten_rnns(model, teacher_A)
        new_B = STEP4_TASKS + STEP5_TASKS + STEP6_TASKS
        past_A = active_tasks(tcfg_A)
        past_A_long = tuple(t for t in past_A if t in long_set)
        past_A_compact = tuple(t for t in past_A if t not in long_set)
        curveB, histB, secB = _continual_grok_loop(
            model, teacher_A, new_B, past_A_compact, past_A_long, tcfg_B, tcfg_A,
            dir_B, "v5-grok Stage B", stageB_steps, batch_size, lr * 0.85, wd,
            grok_alpha, 0.0, 0.45, 1.2, 0.15, long_every, adapt_every,
            save_every, seed + 10, dev,
        )
        del teacher_A
        save_checkpoint(dir_B / "model.pt", model, tcfg_B, extra=dict(
            regime="v5_grok_B", seed=seed, steps=stageB_steps, params=params, train_seconds=secB,
        ))
        examB = full_exam(model, tcfg_B, dev)
        sB = examB["summary"]
        print(f"  -> STAGE B EXAM seen={sB['seen_mean']:.3f} | 16+16={sB['somma_16d_both']:.3f} "
              f"20+20={sB['somma_20d_both']:.3f} sub8={sB['sottrai_8d_both']:.3f} "
              f"mul20x1={sB['mul_20x1']:.3f} 4x4={sB['mul_4x4']:.3f} div7={sB['div_7_1']:.3f} "
              f"laws={sB['laws_mean']:.3f}", flush=True)
        (dir_B / "report.json").write_text(json.dumps(dict(
            regime="v5_grok_B", params=params, train_seconds=round(secB, 1),
            curve=curveB, adaptive_history=histB, exam=examB,
        ), indent=2), encoding="utf-8")

    # --- STAGE C: Symbolic Steps 7-10 Grokking (all 37 tasks, protecting Stage B arithmetic!) ---
    if use_cuda:
        torch.cuda.empty_cache()
    teacher_B = copy.deepcopy(model).eval().requires_grad_(False)
    _flatten_rnns(model, teacher_B)
    new_C = STEP7_TASKS + STEP8_TASKS + STEP9_TASKS
    past_B = active_tasks(tcfg_B)
    past_B_long = tuple(t for t in past_B if t in long_set)
    past_B_compact = tuple(t for t in past_B if t not in long_set)
    curveC, histC, secC = _continual_grok_loop(
        model, teacher_B, new_C, past_B_compact, past_B_long, tcfg_C, tcfg_B,
        out_dir, "v5-grok Stage C", stageC_steps, batch_size, lr * 0.75, wd,
        grok_alpha, 0.0, 0.45, 1.2, 0.12, long_every, adapt_every,
        save_every, seed + 20, dev,
    )
    del teacher_B
    save_checkpoint(out_dir / "model.pt", model, tcfg_C, extra=dict(
        regime="v5_grok_3stage", seed=seed, steps=(stageA_steps, stageB_steps, stageC_steps),
        params=params, train_seconds=secC,
    ))
    examC = full_exam(model, tcfg_C, dev)
    sC = examC["summary"]
    print(f"  -> V5 GROKKING 3-STAGE FINAL seen={sC['seen_mean']:.3f} | 16+16={sC['somma_16d_both']:.3f} "
          f"20+20={sC['somma_20d_both']:.3f} mul20x1={sC['mul_20x1']:.3f} 4x4={sC['mul_4x4']:.3f} | "
          f"logic5-6={sC['logic_5_6']:.3f} sens1={sC['logic_adv_sens1']:.3f}(tr={sC['logic_adv_sens1_trace']:.3f}) | "
          f"ded9-10={sC['deduci_9_10']:.3f} horn={sC['deduci_horn_ood']:.3f} | "
          f"risolvi2={sC['risolvi_2sided_ood']:.3f} mcd3d={sC['mcd_3d_ood']:.3f} | laws={sC['laws_mean']:.3f}",
          flush=True)
    report = dict(
        regime="v5_grok_3stage", seed=seed, params=params, train_seconds=round(secC, 1),
        model_cfg=model.cfg.to_dict(), task_cfg=tcfg_C.__dict__,
        curve=curveC, adaptive_history=histC, exam=examC,
    )
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


POLISH_FOCUS_WEIGHTS: dict[str, float] = {
    "dividi": 4.5,
    "moltiplica": 4.2,
    "deduci": 4.2,
    "risolvi": 3.6,
    "mcd": 3.5,
    "valuta": 3.0,
    "sottrai": 2.6,
    "ordina": 2.2,
    "dividi_mista": 2.0,
    "appartiene": 1.6,
}

REPAIR_STEP13_WEIGHTS: dict[str, float] = {
    "radice": 4.8,
    "calcola": 4.2,
    "moltiplica": 4.2,
    "dividi": 4.2,
    "soddisfa": 3.6,
    "potenza": 3.2,
    "tautologia": 2.8,
    "count": 2.2,
    "ordina": 2.2,
    "sottrai": 2.0,
    "deduci": 2.0,
}


def train_v5_polish(
    base_ckpt: Path,
    out_dir: Path,
    steps: int = 2600,
    batch_size: int = 96,
    lr: float = 4.5e-4,
    wd: float = 0.04,
    kd_start: float = 1.1,
    kd_end: float = 0.25,
    replay_ratio: float = 0.45,
    long_every: int = 3,
    adapt_every: int = 1300,
    save_every: int = 1000,
    seed: int = 1,
    device: str | None = None,
    preset: str = "polish",
) -> dict[str, Any]:
    """Focused Polish / Repair stage on `Prefix-Pointer v5` (37 or 48 tasks):
    Concentrates 55% of each batch (pure CE, no KD bias) on the selected focus primitives,
    while protecting all remaining mastered tasks with 45% replay + Teacher KD from `base_ckpt`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = dev.startswith("cuda")

    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)

    model, tcfg, _ = load_checkpoint(base_ckpt, device=dev)
    teacher = copy.deepcopy(model).eval().requires_grad_(False)
    _flatten_rnns(model, teacher)
    params = model.count_parameters()

    focus_weights = REPAIR_STEP13_WEIGHTS if preset == "repair13" else POLISH_FOCUS_WEIGHTS
    all_t = active_tasks(tcfg)
    focus_tasks = tuple(t for t in focus_weights if t in all_t)
    focus_set = set(focus_tasks)
    long_set = set(LONG_TASKS)
    protect_all = tuple(t for t in all_t if t not in focus_set)
    protect_long = tuple(t for t in protect_all if t in long_set)
    protect_compact = tuple(t for t in protect_all if t not in long_set)

    tag = "v5_repair13" if preset == "repair13" else "v5_polish"
    print(f"[{tag} s={seed}] base={base_ckpt} params={params:,} focus={len(focus_tasks)} "
          f"protect={len(protect_all)} steps={steps} lr={lr} wd={wd}", flush=True)

    curve, hist, sec = _continual_grok_loop(
        model, teacher, focus_tasks, protect_compact, protect_long, tcfg, tcfg,
        out_dir, tag, steps, batch_size, lr, wd, 0.98, 0.0,
        replay_ratio, kd_start, kd_end, long_every, adapt_every, save_every,
        seed + (131 if preset == "repair13" else 99), dev, new_weights=focus_weights,
    )
    del teacher
    if use_cuda:
        torch.cuda.empty_cache()

    save_checkpoint(out_dir / "model.pt", model, tcfg, extra=dict(
        regime=tag, base_ckpt=str(base_ckpt), seed=seed, steps=steps, params=params, train_seconds=sec,
    ))
    ckpt_tmp = out_dir / "ckpt_latest.pt"
    if ckpt_tmp.exists():
        ckpt_tmp.unlink()

    exam = full_exam(model, tcfg, dev)
    s = exam["summary"]
    print(f"  -> V5 POLISH EXAM seen={s['seen_mean']:.3f} | 12+12={s['somma_12d_both']:.3f} "
          f"16+16={s['somma_16d_both']:.3f} 20+20={s['somma_20d_both']:.3f} | "
          f"sub8={s['sottrai_8d_both']:.3f} mul3x3={s['mul_3x3']:.3f} 4x4={s['mul_4x4']:.3f} "
          f"div7={s['div_7_1']:.3f} | logic5-6={s['logic_5_6']:.3f} sens1={s['logic_adv_sens1']:.3f} | "
          f"ded9-10={s['deduci_9_10']:.3f} horn={s['deduci_horn_ood']:.3f} | "
          f"risolvi2={s['risolvi_2sided_ood']:.3f} mcd3d={s['mcd_3d_ood']:.3f} | laws={s['laws_mean']:.3f}",
          flush=True)
    report = dict(
        regime=tag, base_ckpt=str(base_ckpt), seed=seed, steps=steps, params=params,
        train_seconds=round(sec, 1), model_cfg=model.cfg.to_dict(), task_cfg=tcfg.__dict__,
        curve=curve, adaptive_history=hist, exam=exam,
    )
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


UNIFIED_48_WEIGHTS: dict[str, float] = {
    **ADVANCED_TASK_WEIGHTS,
    "somma": 8.0,
    "sottrai": 4.8,
    "count": 6.5,
    "moltiplica": 7.0,
    "dividi": 6.5,
    "dividi_mista": 2.0,
    "logica": 3.0,
    "appartiene": 2.2,
    "unione": 2.6,
    "intersezione": 2.6,
    "differenza": 2.6,
    "sottoinsieme": 2.8,
    "valuta": 2.8,
    "risolvi": 3.2,
    "deduci": 3.2,
    "ordina": 3.2,
    "mcd": 3.0,
    "decimale": 2.8,
    "frazione": 3.0,
    "potenza": 5.5,
    "radice": 5.5,
    "modulo": 2.5,
    "calcola": 4.2,
    "disequazione": 2.4,
    "sistema": 2.8,
    "deduci_neg": 2.6,
    "soddisfa": 4.2,
    "tautologia": 5.5,
}


def train_v5_consolidate_all48(
    base_ckpt: Path,
    out_dir: Path,
    steps: int = 6000,
    batch_size: int = 96,
    lr: float = 4e-4,
    wd: float = 0.015,
    long_every: int = 4,
    adapt_every: int = 1000,
    save_every: int = 1000,
    seed: int = 1,
    device: str | None = None,
) -> dict[str, Any]:
    """Unified All-48 Balanced Consolidation (zero KD tug-of-war, gentle wd=0.015, ~1.7x faster!).
    Trains ALL active tasks (all 48 tasks) jointly with ground-truth CE + Adaptive Error-Driven
    Sampling over the entire task suite so upgraded traces (`potenza` countdown, `tautologia`
    truth-table, `calcola` single-redex LSB, `radice` `=` subroutine, `dividi` LSB `rev(prod)`)
    converge cleanly WITHOUT eroding long-range OOD circuits (`somma 20+20`, `count 41-60`, `mul 4x4`)!
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = dev.startswith("cuda")

    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)

    model, tcfg, _ = load_checkpoint(base_ckpt, device=dev)
    _flatten_rnns(model)
    params = model.count_parameters()

    all_t = active_tasks(tcfg)
    long_set = set(LONG_TASKS)
    t_long = tuple(t for t in all_t if t in long_set)
    t_compact = tuple(t for t in all_t if t not in long_set)

    rng = random.Random(seed + 2026)
    grad_accum = 2 if batch_size >= 64 else 1
    micro_bs = max(16, batch_size // grad_accum)
    c_sampler = LengthBucketSampler(rng, micro_bs, t_compact, tcfg, weights=UNIFIED_48_WEIGHTS)
    l_sampler = LengthBucketSampler(rng, max(16, micro_bs // 2), t_long, tcfg, weights=UNIFIED_48_WEIGHTS)
    adaptive = AdaptiveReplayController(UNIFIED_48_WEIGHTS, boost=2.0, n_probe=8)

    opt = make_grok_optimizer(model, lr=lr, weight_decay=wd, use_cuda=use_cuda)
    warmup = max(250, steps // 20)
    t0 = time.perf_counter()
    curve: list[dict[str, float]] = []
    tag = "v5_all48_unified"
    print(f"[{tag} s={seed}] base={base_ckpt} params={params:,} tasks={len(all_t)} "
          f"(compact={len(t_compact)} long={len(t_long)}) steps={steps} lr={lr} wd={wd}", flush=True)

    model.train()
    for step in range(1, steps + 1):
        cur_lr = _cosine_lr(step, steps, lr, warmup)
        for g in opt.param_groups:
            g["lr"] = cur_lr

        if adapt_every > 0 and step % adapt_every == 0 and step < steps:
            adaptive.update(model, c_sampler, tcfg, dev, step)

        is_long = (step % long_every == 0)
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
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
        opt.step()
        if use_cuda and step % 100 == 0:
            torch.cuda.empty_cache()

        if step % 500 == 0 or step == steps:
            el = time.perf_counter() - t0
            curve.append(dict(step=step, loss=step_loss, lr=round(cur_lr, 6), seconds=round(el, 1)))
            print(f"[{tag} s={seed}] step {step}/{steps} loss={step_loss:.4f} lr={cur_lr:.2e} ({el:.0f}s)", flush=True)
        if save_every > 0 and step % save_every == 0 and step < steps:
            save_checkpoint(out_dir / "ckpt_latest.pt", model, tcfg, extra=dict(
                regime=tag, step=step, seed=seed,
            ))

    sec = time.perf_counter() - t0
    if use_cuda:
        torch.cuda.empty_cache()
    save_checkpoint(out_dir / "model.pt", model, tcfg, extra=dict(
        regime=tag, base_ckpt=str(base_ckpt), seed=seed, steps=steps, params=params, train_seconds=sec,
    ))
    ckpt_tmp = out_dir / "ckpt_latest.pt"
    if ckpt_tmp.exists():
        ckpt_tmp.unlink()

    exam = full_exam(model, tcfg, dev)
    s = exam["summary"]
    print(f"  -> V5 ALL-48 UNIFIED EXAM seen={s['seen_mean']:.3f} | 12+12={s['somma_12d_both']:.3f} "
          f"16+16={s['somma_16d_both']:.3f} 20+20={s['somma_20d_both']:.3f} | "
          f"cnt40={s['count_21_40']:.3f} cnt60={s['count_41_60']:.3f} | "
          f"mul4x4={s['mul_4x4']:.3f} div7={s['div_7_1']:.3f} div4/2={s['div_4_2']:.3f} | "
          f"calc5-7={s['calcola_5_7_ood']:.3f} radOOD={s['radice_ood']:.3f} | "
          f"sat4v={s['soddisfa_4v_ood']:.3f} taut3v={s['tautologia_3v_ood']:.3f} | laws={s['laws_mean']:.3f}",
          flush=True)
    report = dict(
        regime=tag, base_ckpt=str(base_ckpt), seed=seed, steps=steps, params=params,
        train_seconds=round(sec, 1), model_cfg=model.cfg.to_dict(), task_cfg=tcfg.__dict__,
        curve=curve, adaptive_history=adaptive.history, exam=exam,
    )
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def train_continual_step_advanced(
    step_num: int,
    base_ckpt: Path,
    out_dir: Path,
    steps: int = 4500,
    batch_size: int = 96,
    lr: float = 6e-4,
    wd: float = 0.04,
    grok_alpha: float = 0.98,
    grok_lamb: float = 0.0,
    kd_start: float = 1.2,
    kd_end: float = 0.12,
    long_every: int = 3,
    adapt_every: int = 1200,
    save_every: int = 1000,
    seed: int = 1,
    device: str | None = None,
) -> dict[str, Any]:
    """Continual Grokking NeuroSleep for Gradino 11 (Extended Math), Gradino 12 (Algebra/Precedence),
    or Gradino 13 (Modus Tollens + Contradiction + Mini-SAT/DPLL + Tautology).
    """
    if step_num not in (11, 12, 13, 14):
        raise ValueError(f"step_num must be 11, 12, 13, or 14, got {step_num}")
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = dev.startswith("cuda")

    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)

    model, base_tcfg, _ = load_checkpoint(base_ckpt, device=dev)
    if model.cfg.vocab_size < VOCAB_SIZE:
        model = expand_model_vocab(model, VOCAB_SIZE).to(dev)
    teacher = copy.deepcopy(model).eval().requires_grad_(False)
    _flatten_rnns(model, teacher)
    params = model.count_parameters()

    new_tcfg = TaskConfig(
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
        include_step7=True,
        include_step8=True,
        include_step9=True,
        max_alg_digits=5,
        max_deduce_hops=5,
        max_sort_size=6,
        include_step11=(step_num >= 11),
        include_step12=(step_num >= 12),
        include_step13=(step_num >= 13),
        include_step14=(step_num >= 14),
    )

    new_tasks = {11: STEP11_TASKS, 12: STEP12_TASKS, 13: STEP13_TASKS, 14: STEP14_TASKS}[step_num]
    long_set = set(LONG_TASKS) | ({"cmp_objects", "cmp_mixed"} if base_tcfg.cmp_mixed_scratchpad else set())
    past_all = active_tasks(base_tcfg)
    past_long = tuple(t for t in past_all if t in long_set)
    past_compact = tuple(t for t in past_all if t not in long_set)

    tag = f"neurosleep_step{step_num}"
    print(f"[{tag} s={seed}] base={base_ckpt} params={params:,} new={new_tasks} "
          f"replay={len(past_all)} steps={steps} wd={wd} grok=({grok_alpha},{grok_lamb})", flush=True)

    curve, hist, sec = _continual_grok_loop(
        model, teacher, new_tasks, past_compact, past_long, new_tcfg, base_tcfg,
        out_dir, tag, steps, batch_size, lr, wd, grok_alpha, grok_lamb,
        0.45, kd_start, kd_end, long_every, adapt_every, save_every, seed + step_num, dev,
    )
    del teacher
    if use_cuda:
        torch.cuda.empty_cache()
    save_checkpoint(out_dir / "model.pt", model, new_tcfg, extra=dict(
        regime=tag, base_ckpt=str(base_ckpt), seed=seed, steps=steps, params=params, train_seconds=sec,
    ))
    ckpt_tmp = out_dir / "ckpt_latest.pt"
    if ckpt_tmp.exists():
        ckpt_tmp.unlink()
    exam = full_exam(model, new_tcfg, dev)
    s = exam["summary"]
    print(f"  -> STEP {step_num} EXAM seen={s['seen_mean']:.3f} | 16+16={s['somma_16d_both']:.3f} "
          f"20+20={s['somma_20d_both']:.3f} | laws={s['laws_mean']:.3f}", flush=True)
    report = dict(
        regime=tag, base_ckpt=str(base_ckpt), seed=seed, steps=steps, params=params,
        train_seconds=round(sec, 1), model_cfg=model.cfg.to_dict(), task_cfg=new_tcfg.__dict__,
        curve=curve, adaptive_history=hist, exam=exam,
    )
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_v5_full_roadmap(
    out_root: Path,
    stageA_steps: int = 6500,
    stageB_steps: int = 5000,
    stageC_steps: int = 5500,
    step11_steps: int = 4500,
    step12_steps: int = 4500,
    step13_steps: int = 5000,
    batch_size: int = 96,
    lr: float = 8e-4,
    wd: float = 0.04,
    seed: int = 1,
    device: str | None = None,
) -> dict[str, Any]:
    """One-command resumable orchestrator: Parte 1 (v5 3-stage Grokking) -> Gradino 11 -> 12 -> 13."""
    out_root.mkdir(parents=True, exist_ok=True)
    p1_dir = out_root / "part1_v5_grok3"
    p1b_dir = out_root / "part1b_v5_polish"
    s11_dir = out_root / "step11_math_ext"
    s12_dir = out_root / "step12_alg_expr"
    s13_dir = out_root / "step13_deep_logic"

    summaries: dict[str, Any] = {}

    if not ((p1_dir / "model.pt").exists() and (p1_dir / "report.json").exists()):
        rep1 = train_v5_grokking_3stage(
            p1_dir, stageA_steps=stageA_steps, stageB_steps=stageB_steps, stageC_steps=stageC_steps,
            batch_size=batch_size, lr=lr, wd=wd, seed=seed, device=device,
        )
        summaries["part1_v5_grok3"] = rep1["exam"]["summary"]
    else:
        print(f"[roadmap] Skipping Parte 1 (already done at {p1_dir})", flush=True)

    prev = (p1b_dir / "model.pt") if (p1b_dir / "model.pt").exists() else (p1_dir / "model.pt")
    for num, d, st in ((11, s11_dir, step11_steps), (12, s12_dir, step12_steps), (13, s13_dir, step13_steps)):
        if not ((d / "model.pt").exists() and (d / "report.json").exists()):
            rep = train_continual_step_advanced(
                num, prev, d, steps=st, batch_size=batch_size, lr=lr * 0.78, wd=wd, seed=seed, device=device,
            )
            summaries[f"step{num}"] = rep["exam"]["summary"]
        else:
            print(f"[roadmap] Skipping Step {num} (already done at {d})", flush=True)
        prev = d / "model.pt"

    (out_root / "roadmap_summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    return summaries


UNIFIED_51_WEIGHTS: dict[str, float] = {
    **UNIFIED_48_WEIGHTS,
    "somma": 8.0,
    "sottrai": 5.0,
    "count": 6.5,
    "moltiplica": 7.0,
    "dividi": 6.5,
    "valuta": 3.0,
    "risolvi": 4.4,
    "decimale": 3.2,
    "frazione": 3.8,
    "potenza": 4.2,
    "radice": 4.8,
    "calcola": 4.4,
    "disequazione": 3.4,
    "sistema": 4.0,
    "deduci_neg": 3.0,
    "soddisfa": 4.4,
    "tautologia": 4.8,
    "quantifica": 3.4,
    "filtra": 3.2,
    "sillogismo": 3.6,
}


def train_v6_full_pipeline(
    out_dir: Path,
    stage1_steps: int = 5000,
    stage2_steps: int = 4500,
    stage3_steps: int = 6500,
    stage4_steps: int = 5000,
    stage5_steps: int = 6000,
    batch_size: int = 96,
    lr: float = 7e-4,
    long_every: int = 3,
    adapt_every: int = 1000,
    save_every: int = 1000,
    stop_after_stage: int | None = None,
    seed: int = 1,
    device: str | None = None,
) -> dict[str, Any]:
    """Optimized 5-stage Generalization Pipeline for Prefix-Pointer v6 (width=256, depth=8, heads=8,
    RMSNorm + QK-Norm + SwiGLU + 4x Dual-Bookmark Shift-Pointer, ~7.6M params, VOCAB_SIZE=107):

      - Stage 1 (Steps 1-3, 18 tasks): Pure Grokking (wd=0.04, post-warmup Grokfast-EMA 0.35)
        -> locks in somma 16+16/20+20, count 41-60, cmp 20d, place-value.
      - Stage 2 (Steps 4-6, 25 tasks): Arithmetic Grokking (wd=0.03, grok_lamb=0.0, KD from Stage 1)
        -> locks in sottrai, moltiplica (incl. 4x4), dividi (incl. 4/2).
      - Stage 3 (Steps 7-12, 45 tasks): Generalized Symbolic + Algebra + Expressions (wd=0.025, KD from Stage 2)
        -> all generalized forms (swapped/reordered/negative/rational risolvi, 1/2-sided disequazione,
           b1!=b2 sistema, PEMDAS calcola, +-*/ frazione, signed decimale, logic, sets, deduci, ordina, mcd).
      - Stage 4 (Steps 13-14, 51 tasks): Deep Logic + FOL Quantifiers (wd=0.02, KD from Stage 3)
        -> deduci_neg, soddisfa, tautologia, quantifica, filtra, sillogismo.
      - Stage 5 (All 51 tasks): Zero-Teacher Unified Balanced Consolidation (wd=0.012, boost=2.0, ~1.7x faster)
        -> crystallizes all 51 tasks + all 51 untaught laws simultaneously without eroding OOD anchors!

    Fully crash-proof: skips any stage whose `model.pt` + `report.json` already exist on disk.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = dev.startswith("cuda")

    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)

    mcfg = ModelConfig(
        arch="prefix_pointer_v6", width=256, depth=8, heads=8, pos="alibi",
        recurrent=True, vocab_size=VOCAB_SIZE,
    )
    tcfg_1 = TaskConfig(mode="lsb", max_digits=7, place_digits=7, cmp_scratchpad=True, cmp_mixed_scratchpad=False)
    tcfg_2 = TaskConfig(
        mode="lsb", max_digits=7, place_digits=7, cmp_scratchpad=True, cmp_mixed_scratchpad=False,
        include_step4=True, include_step5=True, include_step6=True,
    )
    tcfg_3 = TaskConfig(
        mode="lsb", max_digits=7, place_digits=7, cmp_scratchpad=True, cmp_mixed_scratchpad=False,
        include_step4=True, include_step5=True, include_step6=True, include_step7=True,
        include_step8=True, include_step9=True, max_alg_digits=5, max_deduce_hops=5, max_sort_size=6,
        include_step11=True, include_step12=True,
    )
    tcfg_4 = TaskConfig(
        mode="lsb", max_digits=7, place_digits=7, cmp_scratchpad=True, cmp_mixed_scratchpad=False,
        include_step4=True, include_step5=True, include_step6=True, include_step7=True,
        include_step8=True, include_step9=True, max_alg_digits=5, max_deduce_hops=5, max_sort_size=6,
        include_step11=True, include_step12=True, include_step13=True, include_step14=True,
    )

    dir_1 = out_dir / "stage1_base_s13"
    dir_2 = out_dir / "stage2_arith_s46"
    dir_3 = out_dir / "stage3_sym_alg_s712"
    dir_4 = out_dir / "stage4_deep_fol_s1314"
    dir_5 = out_dir / "stage5_unified_all51"
    long_set = set(LONG_TASKS)
    summaries: dict[str, Any] = {}

    def _run_pure_stage(model: MathNet, tcfg: TaskConfig, sdir: Path, tag: str, steps: int,
                        stage_lr: float, stage_wd: float, weights: dict[str, float],
                        grok_lamb: float, use_adaptive: bool, stage_seed: int, stage_long_every: int):
        sdir.mkdir(parents=True, exist_ok=True)
        _flatten_rnns(model)
        params = model.count_parameters()
        grad_accum = 3 if (model.cfg.width >= 256 and batch_size >= 64) else (2 if batch_size >= 64 else 1)
        micro_bs = max(16, batch_size // grad_accum)
        all_t = active_tasks(tcfg)
        t_long = tuple(t for t in all_t if t in long_set)
        t_compact = tuple(t for t in all_t if t not in long_set)
        rng_s = random.Random(stage_seed)
        c_sampler = LengthBucketSampler(rng_s, micro_bs, t_compact, tcfg, weights=weights)
        l_sampler = LengthBucketSampler(rng_s, max(12, micro_bs // 2), t_long, tcfg, weights=weights)
        adaptive = AdaptiveReplayController(weights, boost=2.0, n_probe=8) if use_adaptive else None

        opt = make_grok_optimizer(model, lr=stage_lr, weight_decay=stage_wd, use_cuda=use_cuda)
        grok = GrokfastEMA(model, alpha=0.98, lamb=grok_lamb) if grok_lamb > 0.0 else None
        warmup = max(220, steps // 14)
        t0 = time.perf_counter()
        curve: list[dict[str, float]] = []
        print(f"[{tag} s={seed}] params={params:,} tasks={len(all_t)} (compact={len(t_compact)} long={len(t_long)}) "
              f"steps={steps} bs={micro_bs}x{grad_accum} lr={stage_lr} wd={stage_wd} grok={grok_lamb}", flush=True)

        model.train()
        for step in range(1, steps + 1):
            cur_lr = _cosine_lr(step, steps, stage_lr, warmup)
            for g in opt.param_groups:
                g["lr"] = cur_lr
            if adaptive is not None and adapt_every > 0 and step % adapt_every == 0 and step < steps:
                adaptive.update(model, c_sampler, tcfg, dev, step)
            is_long = (step % stage_long_every == 0)
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(grad_accum):
                pairs = l_sampler.next_batch() if is_long else c_sampler.next_batch()
                x, y, pfx = collate(pairs, dev)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                    logits = model(x, prefix_lens=pfx)
                loss = _seq_loss(logits, y) / grad_accum
                loss.backward()
                step_loss += float(loss.item())
                del logits, loss, x, y, pfx
            if grok is not None and step >= steps // 3:
                grok.step()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if use_cuda and step % 100 == 0:
                torch.cuda.empty_cache()
            if step % 500 == 0 or step == steps:
                el = time.perf_counter() - t0
                curve.append(dict(step=step, loss=step_loss, lr=round(cur_lr, 6), seconds=round(el, 1)))
                print(f"[{tag} s={seed}] step {step}/{steps} loss={step_loss:.4f} lr={cur_lr:.2e} ({el:.0f}s)", flush=True)
            if save_every > 0 and step % save_every == 0 and step < steps:
                save_checkpoint(sdir / "ckpt_latest.pt", model, tcfg, extra=dict(regime=tag, step=step, seed=seed))

        sec = time.perf_counter() - t0
        if use_cuda:
            torch.cuda.empty_cache()
        save_checkpoint(sdir / "model.pt", model, tcfg, extra=dict(
            regime=tag, seed=seed, steps=steps, params=params, train_seconds=sec,
        ))
        ckpt_tmp = sdir / "ckpt_latest.pt"
        if ckpt_tmp.exists():
            ckpt_tmp.unlink()
        exam = full_exam(model, tcfg, dev)
        rep = dict(
            regime=tag, seed=seed, steps=steps, params=params, train_seconds=round(sec, 1),
            model_cfg=model.cfg.to_dict(), task_cfg=tcfg.__dict__, curve=curve,
            adaptive_history=(adaptive.history if adaptive is not None else []), exam=exam,
        )
        (sdir / "report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        return rep

    # --- STAGE 1: Steps 1-3 Pure Grokking (18 tasks from scratch) ---
    if (dir_1 / "model.pt").exists() and (dir_1 / "report.json").exists():
        model, _, _ = load_checkpoint(dir_1 / "model.pt", device=dev)
        rep1 = json.loads((dir_1 / "report.json").read_text(encoding="utf-8"))
        print(f"[v6-pipe] Stage 1 already complete -> loaded {dir_1 / 'model.pt'}", flush=True)
    else:
        model = MathNet(mcfg).to(dev)
        rep1 = _run_pure_stage(
            model, tcfg_1, dir_1, "v6_stage1_base", stage1_steps,
            lr, 0.04, DEFAULT_TASK_WEIGHTS, 0.35, False, seed, long_every,
        )
    s1 = rep1["exam"]["summary"]
    summaries["stage1_base_s13"] = s1
    print(f"  -> V6 STAGE 1 seen={s1['seen_mean']:.3f} | 12+12={s1['somma_12d_both']:.3f} "
          f"16+16={s1['somma_16d_both']:.3f} 20+20={s1['somma_20d_both']:.3f} "
          f"cmp20={s1['cmp_20d']:.3f} cnt60={s1['count_41_60']:.3f} laws={s1['laws_mean']:.3f}", flush=True)
    if stop_after_stage == 1:
        return summaries

    # --- STAGE 2: Steps 4-6 Arithmetic Grokking (25 tasks, KD from Stage 1) ---
    if (dir_2 / "model.pt").exists() and (dir_2 / "report.json").exists():
        model, _, _ = load_checkpoint(dir_2 / "model.pt", device=dev)
        rep2 = json.loads((dir_2 / "report.json").read_text(encoding="utf-8"))
        print(f"[v6-pipe] Stage 2 already complete -> loaded {dir_2 / 'model.pt'}", flush=True)
    else:
        dir_2.mkdir(parents=True, exist_ok=True)
        if use_cuda:
            torch.cuda.empty_cache()
        teacher_1 = copy.deepcopy(model).eval().requires_grad_(False)
        _flatten_rnns(model, teacher_1)
        new_2 = STEP4_TASKS + STEP5_TASKS + STEP6_TASKS
        past_1 = active_tasks(tcfg_1)
        curve2, hist2, sec2 = _continual_grok_loop(
            model, teacher_1, new_2,
            tuple(t for t in past_1 if t not in long_set),
            tuple(t for t in past_1 if t in long_set),
            tcfg_2, tcfg_1, dir_2, "v6_stage2_arith", stage2_steps, batch_size,
            lr * 0.85, 0.03, 0.98, 0.0, 0.45, 1.2, 0.15, long_every, adapt_every,
            save_every, seed + 10, dev,
        )
        del teacher_1
        if use_cuda:
            torch.cuda.empty_cache()
        params = model.count_parameters()
        save_checkpoint(dir_2 / "model.pt", model, tcfg_2, extra=dict(
            regime="v6_stage2_arith", seed=seed, steps=stage2_steps, params=params, train_seconds=sec2,
        ))
        exam2 = full_exam(model, tcfg_2, dev)
        rep2 = dict(
            regime="v6_stage2_arith", seed=seed, steps=stage2_steps, params=params,
            train_seconds=round(sec2, 1), model_cfg=model.cfg.to_dict(), task_cfg=tcfg_2.__dict__,
            curve=curve2, adaptive_history=hist2, exam=exam2,
        )
        (dir_2 / "report.json").write_text(json.dumps(rep2, indent=2), encoding="utf-8")
    s2 = rep2["exam"]["summary"]
    summaries["stage2_arith_s46"] = s2
    print(f"  -> V6 STAGE 2 seen={s2['seen_mean']:.3f} | 16+16={s2['somma_16d_both']:.3f} "
          f"20+20={s2['somma_20d_both']:.3f} mul4x4={s2['mul_4x4']:.3f} "
          f"div7={s2['div_7_1']:.3f} div4/2={s2['div_4_2']:.3f} laws={s2['laws_mean']:.3f}", flush=True)
    if stop_after_stage == 2:
        return summaries

    # --- STAGE 3: Steps 7-12 Generalized Symbolic + Algebra + Expressions (45 tasks, KD from Stage 2) ---
    if (dir_3 / "model.pt").exists() and (dir_3 / "report.json").exists():
        model, _, _ = load_checkpoint(dir_3 / "model.pt", device=dev)
        rep3 = json.loads((dir_3 / "report.json").read_text(encoding="utf-8"))
        print(f"[v6-pipe] Stage 3 already complete -> loaded {dir_3 / 'model.pt'}", flush=True)
    elif (dir_3 / "model.pt").exists():
        model, tcfg_3_ld, extra3 = load_checkpoint(dir_3 / "model.pt", device=dev)
        print(f"[v6-pipe] Stage 3 weights found -> running exam only for {dir_3 / 'model.pt'}", flush=True)
        exam3 = full_exam(model, tcfg_3_ld, dev, n_seen=16, n_ood=16)
        rep3 = dict(
            regime="v6_stage3_sym_alg", seed=seed, steps=extra3.get("steps", stage3_steps),
            params=model.count_parameters(), train_seconds=round(float(extra3.get("train_seconds", 0.0)), 1),
            model_cfg=model.cfg.to_dict(), task_cfg=tcfg_3_ld.__dict__, curve=[], adaptive_history=[], exam=exam3,
        )
        (dir_3 / "report.json").write_text(json.dumps(rep3, indent=2), encoding="utf-8")
    else:
        dir_3.mkdir(parents=True, exist_ok=True)
        if use_cuda:
            torch.cuda.empty_cache()
        teacher_2 = copy.deepcopy(model).eval().requires_grad_(False)
        _flatten_rnns(model, teacher_2)
        new_3 = STEP7_TASKS + STEP8_TASKS + STEP9_TASKS + STEP11_TASKS + STEP12_TASKS
        past_2 = active_tasks(tcfg_2)
        stage3_nw = {**UNIFIED_51_WEIGHTS}
        curve3, hist3, sec3 = _continual_grok_loop(
            model, teacher_2, new_3,
            tuple(t for t in past_2 if t not in long_set),
            tuple(t for t in past_2 if t in long_set),
            tcfg_3, tcfg_2, dir_3, "v6_stage3_sym_alg", stage3_steps, batch_size,
            lr * 0.78, 0.025, 0.98, 0.0, 0.42, 1.1, 0.12, long_every, adapt_every,
            save_every, seed + 20, dev, new_weights=stage3_nw,
        )
        del teacher_2
        if use_cuda:
            torch.cuda.empty_cache()
        params = model.count_parameters()
        save_checkpoint(dir_3 / "model.pt", model, tcfg_3, extra=dict(
            regime="v6_stage3_sym_alg", seed=seed, steps=stage3_steps, params=params, train_seconds=sec3,
        ))
        exam3 = full_exam(model, tcfg_3, dev, n_seen=16, n_ood=16)
        rep3 = dict(
            regime="v6_stage3_sym_alg", seed=seed, steps=stage3_steps, params=params,
            train_seconds=round(sec3, 1), model_cfg=model.cfg.to_dict(), task_cfg=tcfg_3.__dict__,
            curve=curve3, adaptive_history=hist3, exam=exam3,
        )
        (dir_3 / "report.json").write_text(json.dumps(rep3, indent=2), encoding="utf-8")
    s3 = rep3["exam"]["summary"]
    summaries["stage3_sym_alg_s712"] = s3
    print(f"  -> V6 STAGE 3 seen={s3['seen_mean']:.3f} | 16+16={s3['somma_16d_both']:.3f} "
          f"20+20={s3['somma_20d_both']:.3f} calc5-7={s3['calcola_5_7_ood']:.3f} "
          f"radOOD={s3['radice_ood']:.3f} laws={s3['laws_mean']:.3f}", flush=True)
    if stop_after_stage == 3:
        return summaries

    # --- STAGE 4: Steps 13-14 Deep Logic + FOL Quantifiers (51 tasks, KD from Stage 3) ---
    if (dir_4 / "model.pt").exists() and (dir_4 / "report.json").exists():
        model, _, _ = load_checkpoint(dir_4 / "model.pt", device=dev)
        rep4 = json.loads((dir_4 / "report.json").read_text(encoding="utf-8"))
        print(f"[v6-pipe] Stage 4 already complete -> loaded {dir_4 / 'model.pt'}", flush=True)
    elif (dir_4 / "model.pt").exists():
        model, tcfg_4_ld, extra4 = load_checkpoint(dir_4 / "model.pt", device=dev)
        print(f"[v6-pipe] Stage 4 weights found -> running exam only for {dir_4 / 'model.pt'}", flush=True)
        exam4 = full_exam(model, tcfg_4_ld, dev, n_seen=16, n_ood=16)
        rep4 = dict(
            regime="v6_stage4_deep_fol", seed=seed, steps=extra4.get("steps", stage4_steps),
            params=model.count_parameters(), train_seconds=round(float(extra4.get("train_seconds", 0.0)), 1),
            model_cfg=model.cfg.to_dict(), task_cfg=tcfg_4_ld.__dict__, curve=[], adaptive_history=[], exam=exam4,
        )
        (dir_4 / "report.json").write_text(json.dumps(rep4, indent=2), encoding="utf-8")
    else:
        dir_4.mkdir(parents=True, exist_ok=True)
        if use_cuda:
            torch.cuda.empty_cache()
        teacher_3 = copy.deepcopy(model).eval().requires_grad_(False)
        _flatten_rnns(model, teacher_3)
        new_4 = STEP13_TASKS + STEP14_TASKS
        past_3 = active_tasks(tcfg_3)
        curve4, hist4, sec4 = _continual_grok_loop(
            model, teacher_3, new_4,
            tuple(t for t in past_3 if t not in long_set),
            tuple(t for t in past_3 if t in long_set),
            tcfg_4, tcfg_3, dir_4, "v6_stage4_deep_fol", stage4_steps, batch_size,
            lr * 0.72, 0.02, 0.98, 0.0, 0.45, 1.1, 0.12, long_every, adapt_every,
            save_every, seed + 30, dev, new_weights=UNIFIED_51_WEIGHTS,
        )
        del teacher_3
        if use_cuda:
            torch.cuda.empty_cache()
        params = model.count_parameters()
        save_checkpoint(dir_4 / "model.pt", model, tcfg_4, extra=dict(
            regime="v6_stage4_deep_fol", seed=seed, steps=stage4_steps, params=params, train_seconds=sec4,
        ))
        exam4 = full_exam(model, tcfg_4, dev, n_seen=16, n_ood=16)
        rep4 = dict(
            regime="v6_stage4_deep_fol", seed=seed, steps=stage4_steps, params=params,
            train_seconds=round(sec4, 1), model_cfg=model.cfg.to_dict(), task_cfg=tcfg_4.__dict__,
            curve=curve4, adaptive_history=hist4, exam=exam4,
        )
        (dir_4 / "report.json").write_text(json.dumps(rep4, indent=2), encoding="utf-8")
    s4 = rep4["exam"]["summary"]
    summaries["stage4_deep_fol_s1314"] = s4
    print(f"  -> V6 STAGE 4 seen={s4['seen_mean']:.3f} | sat4v={s4['soddisfa_4v_ood']:.3f} "
          f"taut3v={s4['tautologia_3v_ood']:.3f} syll={s4['sillogismo_6_8_ood']:.3f} "
          f"laws={s4['laws_mean']:.3f}", flush=True)
    if stop_after_stage == 4:
        return summaries

    # --- STAGE 5: Zero-Teacher Unified All-51 Balanced Consolidation (~1.7x faster!) ---
    if (dir_5 / "model.pt").exists() and (dir_5 / "report.json").exists():
        rep5 = json.loads((dir_5 / "report.json").read_text(encoding="utf-8"))
        print(f"[v6-pipe] Stage 5 already complete -> {dir_5 / 'model.pt'}", flush=True)
    else:
        rep5 = _run_pure_stage(
            model, tcfg_4, dir_5, "v6_stage5_unified_all51", stage5_steps,
            lr * 0.50, 0.012, UNIFIED_51_WEIGHTS, 0.0, True, seed + 40, 4,
        )
    s5 = rep5["exam"]["summary"]
    summaries["stage5_unified_all51"] = s5
    print(f"  -> V6 STAGE 5 FINAL seen={s5['seen_mean']:.3f} | 12+12={s5['somma_12d_both']:.3f} "
          f"16+16={s5['somma_16d_both']:.3f} 20+20={s5['somma_20d_both']:.3f} | "
          f"cnt60={s5['count_41_60']:.3f} mul4x4={s5['mul_4x4']:.3f} div4/2={s5['div_4_2']:.3f} | "
          f"sat4v={s5['soddisfa_4v_ood']:.3f} laws={s5['laws_mean']:.3f}", flush=True)

    (out_dir / "v6_pipeline_summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    return summaries


RECOVERY_51_WEIGHTS: dict[str, float] = {
    **UNIFIED_51_WEIGHTS,
    # High-density long-OOD anchors (recovers somma 16+16/20+20/20+7, mul 16x1/20x1, cmp 20d!)
    "somma": 18.0,
    "moltiplica": 14.0,
    "dividi": 8.5,
    "sottrai": 6.5,
    "count": 6.5,
    "cmp_digits": 6.0,
    # Generalized algebra / deep logic targets (lifts sistema b1!=b2, soddisfa 4v, decimale neg, potenza, tautologia)
    "sistema": 12.0,
    "soddisfa": 8.5,
    "decimale": 7.5,
    "potenza": 6.5,
    "tautologia": 6.5,
    "disequazione": 6.0,
    "radice": 5.5,
    "risolvi": 5.0,
    "frazione": 4.5,
    "calcola": 4.5,
}


def train_v6_stage5b_recovery(
    base_ckpt: Path,
    out_dir: Path,
    steps: int = 3000,
    batch_size: int = 96,
    lr: float = 2.5e-4,
    wd: float = 0.020,
    long_every: int = 4,
    adapt_every: int = 750,
    save_every: int = 1000,
    seed: int = 2,
    device: str | None = None,
) -> dict[str, Any]:
    """Targeted Stage 5b OOD + Generalized-Algebra Recovery on Prefix-Pointer v6 (all 51 tasks active,
    zero teacher KD, strong long-OOD anchor floors + upgraded negative-decimal swap trace)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = dev.startswith("cuda")

    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)

    model, tcfg, _ = load_checkpoint(base_ckpt, device=dev)
    _flatten_rnns(model)
    params = model.count_parameters()

    all_t = active_tasks(tcfg)
    long_set = set(LONG_TASKS)
    t_long = tuple(t for t in all_t if t in long_set)
    t_compact = tuple(t for t in all_t if t not in long_set)

    rng = random.Random(seed + 5050)
    grad_accum = 3 if (model.cfg.width >= 256 and batch_size >= 64) else (2 if batch_size >= 64 else 1)
    micro_bs = max(16, batch_size // grad_accum)
    c_sampler = LengthBucketSampler(rng, micro_bs, t_compact, tcfg, weights=RECOVERY_51_WEIGHTS)
    l_sampler = LengthBucketSampler(rng, max(12, micro_bs // 2), t_long, tcfg, weights=RECOVERY_51_WEIGHTS)
    adaptive = AdaptiveReplayController(RECOVERY_51_WEIGHTS, boost=1.8, n_probe=8)

    opt = make_grok_optimizer(model, lr=lr, weight_decay=wd, use_cuda=use_cuda)
    warmup = max(150, steps // 15)
    t0 = time.perf_counter()
    curve: list[dict[str, float]] = []
    tag = "v6_stage5b_recovery"
    print(f"[{tag} s={seed}] base={base_ckpt} params={params:,} tasks={len(all_t)} "
          f"steps={steps} bs={micro_bs}x{grad_accum} lr={lr} wd={wd}", flush=True)

    model.train()
    for step in range(1, steps + 1):
        cur_lr = _cosine_lr(step, steps, lr, warmup)
        for g in opt.param_groups:
            g["lr"] = cur_lr

        if adapt_every > 0 and step % adapt_every == 0 and step < steps:
            adaptive.update(model, c_sampler, tcfg, dev, step)

        is_long = (step % long_every == 0)
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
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
        opt.step()
        if use_cuda and step % 100 == 0:
            torch.cuda.empty_cache()

        if step % 500 == 0 or step == steps:
            el = time.perf_counter() - t0
            curve.append(dict(step=step, loss=step_loss, lr=round(cur_lr, 6), seconds=round(el, 1)))
            print(f"[{tag} s={seed}] step {step}/{steps} loss={step_loss:.4f} lr={cur_lr:.2e} ({el:.0f}s)", flush=True)
        if save_every > 0 and step % save_every == 0 and step < steps:
            save_checkpoint(out_dir / "ckpt_latest.pt", model, tcfg, extra=dict(regime=tag, step=step, seed=seed))

    sec = time.perf_counter() - t0
    if use_cuda:
        torch.cuda.empty_cache()
    save_checkpoint(out_dir / "model.pt", model, tcfg, extra=dict(
        regime=tag, base_ckpt=str(base_ckpt), seed=seed, steps=steps, params=params, train_seconds=sec,
    ))
    ckpt_tmp = out_dir / "ckpt_latest.pt"
    if ckpt_tmp.exists():
        ckpt_tmp.unlink()

    exam = full_exam(model, tcfg, dev)
    s = exam["summary"]
    print(f"  -> V6 STAGE 5B FINAL seen={s['seen_mean']:.3f} | 12+12={s['somma_12d_both']:.3f} "
          f"16+16={s['somma_16d_both']:.3f} 20+20={s['somma_20d_both']:.3f} 20+7={s['somma_20_7_both']:.3f} | "
          f"cnt60={s['count_41_60']:.3f} mul20x1={s['mul_20x1']:.3f} mul4x4={s['mul_4x4']:.3f} "
          f"div4/2={s['div_4_2']:.3f} | sat4v={s['soddisfa_4v_ood']:.3f} laws={s['laws_mean']:.3f}", flush=True)
    report = dict(
        regime=tag, base_ckpt=str(base_ckpt), seed=seed, steps=steps, params=params,
        train_seconds=round(sec, 1), model_cfg=model.cfg.to_dict(), task_cfg=tcfg.__dict__,
        curve=curve, adaptive_history=adaptive.history, exam=exam,
    )
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


UNIFIED_62_WEIGHTS: dict[str, float] = {
    **UNIFIED_51_WEIGHTS,
    # Reinforced long-OOD anchor floors (works with v7 Shift-Pointer qk_norm=False!)
    "somma": 10.5,
    "sottrai": 5.5,
    "count": 6.5,
    "moltiplica": 8.5,
    "dividi": 7.0,
    "risolvi": 6.4,       # linear 1/2-sided + fractional + parenthesized + quadratic (discriminant!)
    "sistema": 5.5,
    "decimale": 4.0,
    "frazione": 4.2,
    "calcola": 4.6,
    "disequazione": 3.8,
    "soddisfa": 5.0,
    "tautologia": 5.0,
    "quantifica": 3.8,
    "filtra": 3.6,
    "sillogismo": 3.8,
    # Step 15: 11 Cross-Domain Compositional & Inductive Tasks
    "espandi": 5.0,       # linear 1-2 groups + binomial quadratic products!
    "semplifica": 3.6,
    "logica_smt": 4.5,
    "minimo": 2.4,
    "massimo": 2.4,
    "mediana": 4.2,
    "media": 4.2,
    "mcm": 3.8,
    "primo": 4.4,
    "fattorizza": 4.4,
    "sequenza": 4.8,      # inductive discovery: arith, quad, geom, fib!
}
UNIFIED_61_WEIGHTS = UNIFIED_62_WEIGHTS


def train_v7_full_pipeline(
    out_dir: Path,
    stage1_steps: int = 6000,
    stage2_steps: int = 4500,
    stage3_steps: int = 6500,
    stage4_steps: int = 7000,
    stage5_steps: int = 6500,
    batch_size: int = 96,
    lr: float = 7.5e-4,
    long_every: int = 3,
    adapt_every: int = 1000,
    save_every: int = 1000,
    stop_after_stage: int | None = None,
    seed: int = 1,
    device: str | None = None,
) -> dict[str, Any]:
    """Optimized 5-stage Cross-Domain Compositional Pipeline for Prefix-Pointer v7
    (`width=256, depth=8, heads=8, head_dim=32`, ~8.05M params, `VOCAB_SIZE=116`, **61 tasks & 56 untaught laws**):

      - Hybrid QK-Norm (`qk_norm=False` on Shift-Pointer blocks 0,2,4,6 for unbounded 20d OOD pointer sharpness;
        `qk_norm=True` on Flash-SDPA ALiBi blocks 1,3,5,7 for deep multi-step compositional stability).
      - Stage 1 (Steps 1-3, 18 tasks, 6000 steps): Pure Grokking (wd=0.04, post-warmup Grokfast-EMA 0.35)
        -> locks in somma 16+16/20+20, count 41-60, cmp 20d, place-value from the start.
      - Stage 2 (Steps 4-6, 25 tasks, 4500 steps): Arithmetic Grokking (wd=0.03, grok_lamb=0.0, KD from Stage 1).
      - Stage 3 (Steps 7-12, 45 tasks, 6500 steps): Generalized Algebra, PEMDAS, Fractions, Decimals, Logic & Sets (KD).
      - Stage 4 (Steps 13-15, all 61 tasks, 7000 steps): Deep Logic, Algebraic FOL + all 10 Cross-Domain Step 15 tasks
        (`espandi`, `semplifica`, `logica_smt`, `minimo`, `massimo`, `mediana`, `media`, `mcm`, `primo`, `fattorizza`)
        + parenthesized `risolvi` (KD from Stage 3).
      - Stage 5 (All 61 tasks, 6500 steps): Zero-Teacher Unified Balanced Consolidation (wd=0.014, boost=2.0,
        strong OOD anchor floors) + full n=32 exam across all 61 tasks and 56 untaught formal laws!

    Fully crash-proof: skips completed stages AND recovers `model.pt` without `report.json` cleanly.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = dev.startswith("cuda")

    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)

    mcfg = ModelConfig(
        arch="prefix_pointer_v7", width=256, depth=8, heads=8, pos="alibi",
        recurrent=True, vocab_size=VOCAB_SIZE,
    )
    tcfg_1 = TaskConfig(mode="lsb", max_digits=7, place_digits=7, cmp_scratchpad=True, cmp_mixed_scratchpad=False)
    tcfg_2 = TaskConfig(
        mode="lsb", max_digits=7, place_digits=7, cmp_scratchpad=True, cmp_mixed_scratchpad=False,
        include_step4=True, include_step5=True, include_step6=True,
    )
    tcfg_3 = TaskConfig(
        mode="lsb", max_digits=7, place_digits=7, cmp_scratchpad=True, cmp_mixed_scratchpad=False,
        include_step4=True, include_step5=True, include_step6=True, include_step7=True,
        include_step8=True, include_step9=True, max_alg_digits=5, max_deduce_hops=5, max_sort_size=6,
        include_step11=True, include_step12=True,
    )
    tcfg_4 = TaskConfig(
        mode="lsb", max_digits=7, place_digits=7, cmp_scratchpad=True, cmp_mixed_scratchpad=False,
        include_step4=True, include_step5=True, include_step6=True, include_step7=True,
        include_step8=True, include_step9=True, max_alg_digits=5, max_deduce_hops=5, max_sort_size=6,
        include_step11=True, include_step12=True, include_step13=True, include_step14=True, include_step15=True,
    )

    dir_1 = out_dir / "stage1_base_s13"
    dir_2 = out_dir / "stage2_arith_s46"
    dir_3 = out_dir / "stage3_sym_alg_s712"
    dir_4 = out_dir / "stage4_comp_fol_s1315"
    dir_5 = out_dir / "stage5_unified_all62"
    long_set = set(LONG_TASKS)
    summaries: dict[str, Any] = {}

    def _run_pure_stage(model: MathNet, tcfg: TaskConfig, sdir: Path, tag: str, steps: int,
                        stage_lr: float, stage_wd: float, weights: dict[str, float],
                        grok_lamb: float, use_adaptive: bool, stage_seed: int,
                        stage_long_every: int, exam_n: int = 32):
        sdir.mkdir(parents=True, exist_ok=True)
        _flatten_rnns(model)
        params = model.count_parameters()
        grad_accum = 3 if (model.cfg.width >= 256 and batch_size >= 64) else (2 if batch_size >= 64 else 1)
        micro_bs = max(16, batch_size // grad_accum)
        all_t = active_tasks(tcfg)
        t_long = tuple(t for t in all_t if t in long_set)
        t_compact = tuple(t for t in all_t if t not in long_set)
        rng_s = random.Random(stage_seed)
        c_sampler = LengthBucketSampler(rng_s, micro_bs, t_compact, tcfg, weights=weights)
        l_sampler = LengthBucketSampler(rng_s, max(12, micro_bs // 2), t_long, tcfg, weights=weights)
        adaptive = AdaptiveReplayController(weights, boost=2.0, n_probe=8) if use_adaptive else None

        opt = make_grok_optimizer(model, lr=stage_lr, weight_decay=stage_wd, use_cuda=use_cuda)
        grok = GrokfastEMA(model, alpha=0.98, lamb=grok_lamb) if grok_lamb > 0.0 else None
        ema = ModelEMA(model, decay=0.999)
        warmup = max(240, steps // 14)
        t0 = time.perf_counter()
        curve: list[dict[str, float]] = []
        print(f"[{tag} s={seed}] params={params:,} tasks={len(all_t)} (compact={len(t_compact)} long={len(t_long)}) "
              f"steps={steps} bs={micro_bs}x{grad_accum} lr={stage_lr} wd={stage_wd} grok={grok_lamb} ema=0.999", flush=True)

        model.train()
        for step in range(1, steps + 1):
            cur_lr = _cosine_lr(step, steps, stage_lr, warmup)
            for g in opt.param_groups:
                g["lr"] = cur_lr
            if adaptive is not None and adapt_every > 0 and step % adapt_every == 0 and step < steps:
                adaptive.update(model, c_sampler, tcfg, dev, step, extra_samplers=(l_sampler,))
            is_long = (step % stage_long_every == 0)
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(grad_accum):
                pairs = l_sampler.next_batch() if is_long else c_sampler.next_batch()
                x, y, pfx = collate(pairs, dev)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                    logits = model(x, prefix_lens=pfx)
                loss = _seq_loss(logits, y) / grad_accum
                loss.backward()
                step_loss += float(loss.item())
                del logits, loss, x, y, pfx
            if grok is not None and step >= steps // 3:
                grok.step()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update(model)
            if use_cuda and step % 100 == 0:
                torch.cuda.empty_cache()
            if step % 500 == 0 or step == steps:
                el = time.perf_counter() - t0
                curve.append(dict(step=step, loss=step_loss, lr=round(cur_lr, 6), seconds=round(el, 1)))
                print(f"[{tag} s={seed}] step {step}/{steps} loss={step_loss:.4f} lr={cur_lr:.2e} ({el:.0f}s)", flush=True)
            if save_every > 0 and step % save_every == 0 and step < steps:
                save_checkpoint(sdir / "ckpt_latest.pt", model, tcfg, extra=dict(regime=tag, step=step, seed=seed))

        sec = time.perf_counter() - t0
        if use_cuda:
            torch.cuda.empty_cache()
        ema_sel = _select_ema_or_raw_on_dev(model, ema, tcfg, dev, n_probe=6, seed=stage_seed + 9001)
        print(f"  [{tag}] EMA dev shootout: raw={ema_sel['raw_dev_acc']:.3f} vs ema={ema_sel['ema_dev_acc']:.3f} -> {ema_sel['selected']}", flush=True)
        del ema
        save_checkpoint(sdir / "model.pt", model, tcfg, extra=dict(
            regime=tag, seed=seed, steps=steps, params=params, train_seconds=sec, ema_selection=ema_sel,
        ))
        ckpt_tmp = sdir / "ckpt_latest.pt"
        if ckpt_tmp.exists():
            ckpt_tmp.unlink()
        exam = full_exam(model, tcfg, dev, n_seen=exam_n, n_ood=exam_n)
        rep = dict(
            regime=tag, seed=seed, steps=steps, params=params, train_seconds=round(sec, 1),
            ema_selection=ema_sel, model_cfg=model.cfg.to_dict(), task_cfg=tcfg.__dict__, curve=curve,
            adaptive_history=(adaptive.history if adaptive is not None else []), exam=exam,
        )
        (sdir / "report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        return rep

    def _run_kd_stage(model: MathNet, past_tcfg: TaskConfig, new_tcfg: TaskConfig,
                      new_tasks: tuple[str, ...], sdir: Path, tag: str, steps: int,
                      stage_lr: float, stage_wd: float, replay_ratio: float,
                      kd_start: float, kd_end: float, stage_seed: int,
                      new_weights: dict[str, float] | None, exam_n: int = 16):
        if (sdir / "model.pt").exists() and (sdir / "report.json").exists():
            model_ld, _, _ = load_checkpoint(sdir / "model.pt", device=dev)
            rep_ld = json.loads((sdir / "report.json").read_text(encoding="utf-8"))
            print(f"[v7-pipe] {tag} already complete -> loaded {sdir / 'model.pt'}", flush=True)
            return model_ld, rep_ld
        if (sdir / "model.pt").exists():
            model_ld, tcfg_ld, extra = load_checkpoint(sdir / "model.pt", device=dev)
            print(f"[v7-pipe] {tag} weights found -> running exam only for {sdir / 'model.pt'}", flush=True)
            exam = full_exam(model_ld, tcfg_ld, dev, n_seen=exam_n, n_ood=exam_n)
            rep_ld = dict(
                regime=tag, seed=seed, steps=extra.get("steps", steps),
                params=model_ld.count_parameters(), train_seconds=round(float(extra.get("train_seconds", 0.0)), 1),
                model_cfg=model_ld.cfg.to_dict(), task_cfg=tcfg_ld.__dict__, curve=[], adaptive_history=[], exam=exam,
            )
            (sdir / "report.json").write_text(json.dumps(rep_ld, indent=2), encoding="utf-8")
            return model_ld, rep_ld

        sdir.mkdir(parents=True, exist_ok=True)
        if use_cuda:
            torch.cuda.empty_cache()
        teacher = copy.deepcopy(model).eval().requires_grad_(False)
        ema = ModelEMA(model, decay=0.999)
        _flatten_rnns(model, teacher)
        past_all = active_tasks(past_tcfg)
        curve, hist, sec = _continual_grok_loop(
            model, teacher, new_tasks,
            tuple(t for t in past_all if t not in long_set),
            tuple(t for t in past_all if t in long_set),
            new_tcfg, past_tcfg, sdir, tag, steps, batch_size,
            stage_lr, stage_wd, 0.98, 0.0, replay_ratio, kd_start, kd_end,
            long_every, adapt_every, save_every, stage_seed, dev,
            new_weights=new_weights, rep_weights=UNIFIED_62_WEIGHTS, ema=ema,
        )
        del teacher
        if use_cuda:
            torch.cuda.empty_cache()
        ema_sel = _select_ema_or_raw_on_dev(model, ema, new_tcfg, dev, n_probe=6, seed=stage_seed + 9001)
        print(f"  [{tag}] EMA dev shootout: raw={ema_sel['raw_dev_acc']:.3f} vs ema={ema_sel['ema_dev_acc']:.3f} -> {ema_sel['selected']}", flush=True)
        del ema
        params = model.count_parameters()
        save_checkpoint(sdir / "model.pt", model, new_tcfg, extra=dict(
            regime=tag, seed=seed, steps=steps, params=params, train_seconds=sec, ema_selection=ema_sel,
        ))
        ckpt_tmp = sdir / "ckpt_latest.pt"
        if ckpt_tmp.exists():
            ckpt_tmp.unlink()
        exam = full_exam(model, new_tcfg, dev, n_seen=exam_n, n_ood=exam_n)
        rep = dict(
            regime=tag, seed=seed, steps=steps, params=params, train_seconds=round(sec, 1),
            ema_selection=ema_sel, model_cfg=model.cfg.to_dict(), task_cfg=new_tcfg.__dict__,
            curve=curve, adaptive_history=hist, exam=exam,
        )
        (sdir / "report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        return model, rep

    # --- STAGE 1: Steps 1-3 Pure Grokking (18 tasks, 6000 steps) ---
    if (dir_1 / "model.pt").exists() and (dir_1 / "report.json").exists():
        model, _, _ = load_checkpoint(dir_1 / "model.pt", device=dev)
        rep1 = json.loads((dir_1 / "report.json").read_text(encoding="utf-8"))
        print(f"[v7-pipe] Stage 1 already complete -> loaded {dir_1 / 'model.pt'}", flush=True)
    elif (dir_1 / "model.pt").exists():
        model, tcfg_1_ld, extra1 = load_checkpoint(dir_1 / "model.pt", device=dev)
        exam1 = full_exam(model, tcfg_1_ld, dev, n_seen=32, n_ood=32)
        rep1 = dict(regime="v7_stage1_base", seed=seed, steps=extra1.get("steps", stage1_steps),
                    params=model.count_parameters(), train_seconds=round(float(extra1.get("train_seconds", 0.0)), 1),
                    model_cfg=model.cfg.to_dict(), task_cfg=tcfg_1_ld.__dict__, curve=[], adaptive_history=[], exam=exam1)
        (dir_1 / "report.json").write_text(json.dumps(rep1, indent=2), encoding="utf-8")
    else:
        model = MathNet(mcfg).to(dev)
        rep1 = _run_pure_stage(
            model, tcfg_1, dir_1, "v7_stage1_base", stage1_steps,
            lr, 0.04, DEFAULT_TASK_WEIGHTS, 0.35, False, seed, long_every, exam_n=32,
        )
    s1 = rep1["exam"]["summary"]
    summaries["stage1_base_s13"] = s1
    print(f"  -> V7 STAGE 1 seen={s1['seen_mean']:.3f} | 12+12={s1['somma_12d_both']:.3f} "
          f"16+16={s1['somma_16d_both']:.3f} 20+20={s1['somma_20d_both']:.3f} "
          f"cmp20={s1['cmp_20d']:.3f} cnt60={s1['count_41_60']:.3f} laws={s1['laws_mean']:.3f}", flush=True)
    if stop_after_stage == 1:
        return summaries

    # --- STAGE 2: Steps 4-6 Arithmetic (25 tasks, KD from Stage 1 with full UNIFIED_62 replay anchors!) ---
    model, rep2 = _run_kd_stage(
        model, tcfg_1, tcfg_2, STEP4_TASKS + STEP5_TASKS + STEP6_TASKS,
        dir_2, "v7_stage2_arith", stage2_steps, lr * 0.85, 0.03, 0.45, 1.2, 0.15,
        seed + 10, UNIFIED_62_WEIGHTS, exam_n=24,
    )
    s2 = rep2["exam"]["summary"]
    summaries["stage2_arith_s46"] = s2
    print(f"  -> V7 STAGE 2 seen={s2['seen_mean']:.3f} | 16+16={s2['somma_16d_both']:.3f} "
          f"20+20={s2['somma_20d_both']:.3f} mul4x4={s2['mul_4x4']:.3f} "
          f"div4/2={s2['div_4_2']:.3f} laws={s2['laws_mean']:.3f}", flush=True)
    if stop_after_stage == 2:
        return summaries

    # --- STAGE 3: Steps 7-12 Generalized Symbolic & Algebra (45 tasks, KD from Stage 2) ---
    model, rep3 = _run_kd_stage(
        model, tcfg_2, tcfg_3,
        STEP7_TASKS + STEP8_TASKS + STEP9_TASKS + STEP11_TASKS + STEP12_TASKS,
        dir_3, "v7_stage3_sym_alg", stage3_steps, lr * 0.78, 0.025, 0.42, 1.1, 0.12,
        seed + 20, UNIFIED_62_WEIGHTS, exam_n=16,
    )
    s3 = rep3["exam"]["summary"]
    summaries["stage3_sym_alg_s712"] = s3
    print(f"  -> V7 STAGE 3 seen={s3['seen_mean']:.3f} | 16+16={s3['somma_16d_both']:.3f} "
          f"20+20={s3['somma_20d_both']:.3f} laws={s3['laws_mean']:.3f}", flush=True)
    if stop_after_stage == 3:
        return summaries

    # --- STAGE 4: Steps 13-15 Deep Logic + Algebraic FOL + 11 Compositional/Inductive Tasks + Quadratic/Parens `risolvi` (62 tasks!) ---
    model, rep4 = _run_kd_stage(
        model, tcfg_3, tcfg_4,
        STEP13_TASKS + STEP14_TASKS + STEP15_TASKS + ("risolvi",),
        dir_4, "v7_stage4_comp_fol", stage4_steps, lr * 0.72, 0.02, 0.42, 1.1, 0.12,
        seed + 30, UNIFIED_62_WEIGHTS, exam_n=16,
    )
    s4 = rep4["exam"]["summary"]
    summaries["stage4_comp_fol_s1315"] = s4
    print(f"  -> V7 STAGE 4 seen={s4['seen_mean']:.3f} | sat4v={s4['soddisfa_4v_ood']:.3f} "
          f"seqOOD={s4['sequenza_ood']:.3f} quadOOD={s4['quadratica_ood']:.3f} "
          f"smtFlip={s4['logica_smt_flip_ood']:.3f} primeOOD={s4['primo_fattorizza_ood']:.3f} "
          f"laws={s4['laws_mean']:.3f}", flush=True)
    if stop_after_stage == 4:
        return summaries

    # --- STAGE 5: Zero-Teacher Unified All-62 Balanced Consolidation + EMA + Full n=32 Exam ---
    if (dir_5 / "model.pt").exists() and (dir_5 / "report.json").exists():
        rep5 = json.loads((dir_5 / "report.json").read_text(encoding="utf-8"))
        print(f"[v7-pipe] Stage 5 already complete -> {dir_5 / 'model.pt'}", flush=True)
    elif (dir_5 / "model.pt").exists():
        model, tcfg_5_ld, extra5 = load_checkpoint(dir_5 / "model.pt", device=dev)
        exam5 = full_exam(model, tcfg_5_ld, dev, n_seen=32, n_ood=32)
        rep5 = dict(regime="v7_stage5_unified_all62", seed=seed, steps=extra5.get("steps", stage5_steps),
                    params=model.count_parameters(), train_seconds=round(float(extra5.get("train_seconds", 0.0)), 1),
                    model_cfg=model.cfg.to_dict(), task_cfg=tcfg_5_ld.__dict__, curve=[], adaptive_history=[], exam=exam5)
        (dir_5 / "report.json").write_text(json.dumps(rep5, indent=2), encoding="utf-8")
    else:
        rep5 = _run_pure_stage(
            model, tcfg_4, dir_5, "v7_stage5_unified_all62", stage5_steps,
            lr * 0.48, 0.014, UNIFIED_62_WEIGHTS, 0.0, True, seed + 40, 4, exam_n=32,
        )
    s5 = rep5["exam"]["summary"]
    summaries["stage5_unified_all62"] = s5
    print(f"  -> V7 STAGE 5 FINAL seen={s5['seen_mean']:.3f} | 12+12={s5['somma_12d_both']:.3f} "
          f"16+16={s5['somma_16d_both']:.3f} 20+20={s5['somma_20d_both']:.3f} | cnt60={s5['count_41_60']:.3f} "
          f"mul4x4={s5['mul_4x4']:.3f} div4/2={s5['div_4_2']:.3f} | seqOOD={s5['sequenza_ood']:.3f} "
          f"quadOOD={s5['quadratica_ood']:.3f} smtFlip={s5['logica_smt_flip_ood']:.3f} "
          f"satFlip={s5['sat_taut_flip_ood']:.3f} primeOOD={s5['primo_fattorizza_ood']:.3f} "
          f"laws={s5['laws_mean']:.3f}", flush=True)

    (out_dir / "v7_pipeline_summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    return summaries
