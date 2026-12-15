"""NeuroSleep 2.0 Training Engine for Recurrent-Concept Pointer v8 (~13.8M total / ~7.8M active params).

Implements all 4 paper pillars on a 4 GB RTX 3050:
  1. Recurrent-Concept Pointer (`arch="recurrent_concept_v8"`): 2-block Encoder -> 4-block looped
     Concept Core (`K=core_loops` cycles with anchored injection, cycle embeddings, stick-breaking
     ACT halting, and 8-expert Top-2 SparseMoEFFN) -> 2-block Decoder.
  2. JEPA Latent Concept Alignment (`concepts.py`): symmetric InfoNCE across 6 cross-representation
     equivalence bridges (`decimale <-> frazione`, `● <-> digits`, operator equivalence, algebra
     symmetry, De Morgan, number-theory commutativity).
  3. NeuroSleep 2.0 Continual Learning:
     - Diagonal Fisher Protection (`DiagonalFisherEWC`) to shield grokked pointer circuits while
       routing new skills to plastic experts.
     - Verified Generative Sleep Replay (`sleep_mode="hybrid" | "verified_generative" | "external"`):
       frozen teacher self-dreams old exercises and keeps ONLY mathematically verified traces!
     - Optional Latent Thought Compression (`compress_prob`) in Stage 5 (Coconut-style silent thought).
  4. Full Mid-Stage Auto-Resume: `ckpt_latest.pt` persists `model + optimizer + EMA + step + curve`,
     resuming cleanly at `step + 1` after any interruption and auto-cleaning upon stage completion.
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

from neurosleep.concepts import CONCEPT_BRIDGES, evaluate_concept_alignment, jepa_concept_loss, sample_concept_batch
from neurosleep.exam import full_exam
from neurosleep.models import MathNet, ModelConfig, collate, generate
from neurosleep.tasks import (
    STEP4_TASKS, STEP5_TASKS, STEP6_TASKS, STEP7_TASKS, STEP8_TASKS, STEP9_TASKS,
    TaskConfig, active_tasks, make_example,
)
from neurosleep.tasks_advanced import STEP11_TASKS, STEP12_TASKS, STEP13_TASKS
from neurosleep.tasks_compositional import STEP15_TASKS
from neurosleep.tasks_fol import STEP14_TASKS
from neurosleep.train import (
    DEFAULT_TASK_WEIGHTS, LONG_TASKS, AdaptiveReplayController, GrokfastEMA,
    LengthBucketSampler, _cosine_lr, _kd_loss, _seq_loss, load_checkpoint,
    make_grok_optimizer, save_checkpoint,
)
from neurosleep.train_grokking import (
    UNIFIED_62_WEIGHTS, ModelEMA, _flatten_rnns, _select_ema_or_raw_on_dev,
)
from neurosleep.vocab import END, PIPE, VOCAB_SIZE, extract_final


# ---------------------------------------------------------------------------
# 1. Diagonal Fisher Selective Circuit Protection (EWC-Lite)
# ---------------------------------------------------------------------------

class DiagonalFisherEWC:
    """Normalized diagonal empirical Fisher protection for continual learning across stages."""

    def __init__(self, anchor_params: list[torch.Tensor], fisher_diag: list[torch.Tensor]):
        self.anchor = anchor_params
        self.fisher = fisher_diag

    @classmethod
    def estimate(cls, model: MathNet, tasks: tuple[str, ...], tcfg: TaskConfig,
                 device: str, n_batches: int = 24, batch_size: int = 20, seed: int = 4040) -> "DiagonalFisherEWC":
        was_training = model.training
        model.train()  # cuDNN RNN backward requires training mode on CUDA (dropout=0.0 in v8)
        use_cuda = device.startswith("cuda")
        rng = random.Random(seed)
        sampler = LengthBucketSampler(rng, batch_size, tasks, tcfg, weights=UNIFIED_62_WEIGHTS)
        accum = [torch.zeros_like(p, dtype=torch.float32) for p in model.parameters()]

        for _ in range(n_batches):
            pairs = sampler.next_batch()
            x, y, pfx = collate(pairs, device)
            model.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                logits = model(x, prefix_lens=pfx)
            loss = _seq_loss(logits, y)
            model.clear_aux_cache()
            loss.backward()
            with torch.no_grad():
                for a, p in zip(accum, model.parameters()):
                    if p.grad is not None:
                        a.add_(p.grad.detach().float().pow(2))
            del logits, loss, x, y, pfx

        model.zero_grad(set_to_none=True)
        model.train(was_training)
        anchors: list[torch.Tensor] = []
        fishers: list[torch.Tensor] = []
        with torch.no_grad():
            for a, p in zip(accum, model.parameters()):
                f = a / max(n_batches, 1)
                mean_f = f.mean().clamp_min(1e-8)
                # Normalize per tensor and clamp outliers so no single weight spikes gradients
                fishers.append((f / mean_f).clamp(max=10.0).to(device))
                anchors.append(p.detach().clone().float().to(device))
        return cls(anchors, fishers)

    def penalty(self, model: MathNet) -> torch.Tensor:
        total = torch.zeros((), dtype=torch.float32, device=self.anchor[0].device)
        n_tensors = 0
        for p, a, f in zip(model.parameters(), self.anchor, self.fisher):
            if p.requires_grad:
                total = total + (f * (p.float() - a).pow(2)).mean()
                n_tensors += 1
        return total / max(n_tensors, 1)


# ---------------------------------------------------------------------------
# 2. Verified Generative Sleep Replay Buffer ("True Sleep")
# ---------------------------------------------------------------------------

class VerifiedGenerativeSleepBuffer:
    """Self-generated sleep replay: frozen teacher dreams traces on past prompts and retains ONLY
    traces whose final answer passes exact mathematical ground-truth verification!
    """

    def __init__(self, teacher: MathNet, tasks: tuple[str, ...], tcfg: TaskConfig,
                 device: str, weights: dict[str, float], seed: int = 5050):
        self.teacher = teacher
        self.tasks = tasks
        self.tcfg = tcfg
        self.device = device
        self.weights = weights
        self.rng = random.Random(seed)
        self.buffer: list[tuple[list[int], list[int]]] = []
        self.accepted_rate: float = 0.0

    @torch.no_grad()
    def refresh(self, n_prompts: int = 256) -> float:
        task_ws = [self.weights.get(t, 1.0) for t in self.tasks]
        chosen = self.rng.choices(self.tasks, weights=task_ws, k=n_prompts)
        qs: list[list[int]] = []
        exps: list[list[int] | None] = []
        max_g = 32
        for t in chosen:
            q, gold = make_example(t, self.rng, self.tcfg, split="train")
            qs.append(q)
            exps.append(extract_final(gold))
            if len(gold) > max_g:
                max_g = len(gold)
        preds = generate(self.teacher, qs, self.device, max_new=min(max_g + 24, 240), chunk=128)
        verified: list[tuple[list[int], list[int]]] = []
        for q, exp, gen in zip(qs, exps, preds):
            if exp is not None and gen and gen[-1] == END and extract_final(gen) == exp:
                verified.append((q, gen))
        self.accepted_rate = len(verified) / max(n_prompts, 1)
        if verified:
            self.buffer = verified
        return self.accepted_rate

    def sample(self, batch_size: int) -> list[tuple[list[int], list[int]]]:
        if len(self.buffer) < batch_size:
            self.refresh(max(256, batch_size * 8))
        if not self.buffer:
            return [make_example(self.rng.choice(self.tasks), self.rng, self.tcfg, split="train")
                    for _ in range(batch_size)]
        return [self.rng.choice(self.buffer) for _ in range(batch_size)]


# ---------------------------------------------------------------------------
# 3. Optional Latent Thought Compression + Full Mid-Stage Auto-Resume
# ---------------------------------------------------------------------------

def _maybe_compress_pairs(pairs: list[tuple[list[int], list[int]]], rng: random.Random,
                          compress_prob: float) -> list[tuple[list[int], list[int]]]:
    """Coconut-style silent-thought curriculum: with probability `compress_prob`, omit the verbose
    scratchpad and keep `[PIPE] + final + [END]` so the Recurrent Concept Core solves silently!
    """
    if compress_prob <= 0.0:
        return pairs
    out: list[tuple[list[int], list[int]]] = []
    for q, a in pairs:
        if rng.random() < compress_prob and PIPE in a:
            fin = extract_final(a)
            if fin:
                out.append((q, [PIPE] + fin + [END]))
                continue
        out.append((q, a))
    return out


def _chunk_by_token_budget(pairs: list[tuple[list[int], list[int]]],
                           max_tokens: int) -> list[list[tuple[list[int], list[int]]]]:
    """Split a length-bucketed batch into VRAM-safe micro-batches of <= `max_tokens` padded tokens.
    Short batches run as a single bs=96 pass (6x faster!); long 200-tok batches auto-split to bs=16 (zero WDDM swap).
    """
    if not pairs:
        return []
    out: list[list[tuple[list[int], list[int]]]] = []
    i = 0
    n = len(pairs)
    while i < n:
        # Since pairs come from LengthBucketSampler, taking max_len over the slice bounds padded B*T cleanly
        cur_max = max(len(pairs[i][0]) + len(pairs[i][1]), 1)
        sub_bs = max(6, min(n - i, max_tokens // cur_max))
        # Refine against the true max length in pairs[i:i+sub_bs]
        real_max = max(len(q) + len(a) for q, a in pairs[i:i + sub_bs])
        sub_bs = max(6, min(n - i, max_tokens // max(real_max, 1)))
        out.append(pairs[i:i + sub_bs])
        i += sub_bs
    return out


def save_midstage_checkpoint(
    path: Path, model: MathNet, opt: torch.optim.Optimizer, ema: ModelEMA,
    tcfg: TaskConfig, step: int, curve: list[dict[str, float]],
    adaptive_history: list[dict[str, Any]], tag: str, seed: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        model_cfg=model.cfg.to_dict(),
        task_cfg=tcfg.__dict__,
        state_dict=model.state_dict(),
        opt_state=opt.state_dict(),
        ema_shadow=[s.cpu() for s in ema.shadow],
        ema_num_updates=ema.num_updates,
        step=step,
        curve=curve,
        adaptive_history=adaptive_history,
        regime=tag,
        seed=seed,
    )
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def try_resume_midstage(
    path: Path, model: MathNet, opt: torch.optim.Optimizer, ema: ModelEMA, device: str,
) -> tuple[int, list[dict[str, float]], list[dict[str, Any]]]:
    """Resume exact mid-stage state (`step`, `model`, `opt`, `ema`, `curve`) if `ckpt_latest.pt` exists."""
    if not path.exists():
        return 0, [], []
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if "opt_state" not in payload or "step" not in payload:
        return 0, [], []
    model.load_state_dict(payload["state_dict"])
    opt.load_state_dict(payload["opt_state"])
    if "ema_shadow" in payload:
        with torch.no_grad():
            for dst, src in zip(ema.shadow, payload["ema_shadow"]):
                dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
        ema.num_updates = int(payload.get("ema_num_updates", 0))
    step = int(payload["step"])
    curve = list(payload.get("curve", []))
    hist = list(payload.get("adaptive_history", []))
    print(f"  [mid-stage resume] Loaded {path} -> resuming cleanly at step {step + 1}!", flush=True)
    return step, curve, hist


# ---------------------------------------------------------------------------
# 4. Main NeuroSleep 2.0 5-Stage Pipeline for Recurrent-Concept Pointer v8
# ---------------------------------------------------------------------------

def train_v8_full_pipeline(
    out_dir: Path,
    stage1_steps: int = 6000,
    stage2_steps: int = 4500,
    stage3_steps: int = 6500,
    stage4_steps: int = 7000,
    stage5_steps: int = 6500,
    batch_size: int = 96,
    lr: float = 7.0e-4,
    core_loops: int = 2,
    moe_experts: int = 8,
    moe_top_k: int = 2,
    moe_expert_dim: int = 320,
    moe_weight: float = 0.01,
    ponder_weight: float = 0.001,
    jepa_weight: float = 0.05,
    ewc_weight: float = 0.02,
    sleep_mode: str = "hybrid",        # "external" | "hybrid" | "verified_generative"
    stage5_compress_prob: float = 0.0,
    long_every: int = 3,
    adapt_every: int = 1000,
    save_every: int = 1000,
    stop_after_stage: int | None = None,
    seed: int = 1,
    device: str | None = None,
) -> dict[str, Any]:
    """Full 5-Stage NeuroSleep 2.0 Pipeline for `Recurrent-Concept Pointer v8`
    (~13.8M total / ~7.8M active params, 62 tasks, 103 OOD benchmarks, 58 formal laws, 6 JEPA bridges).

    Features full mid-stage auto-resume (`model + opt + ema + step`), Diagonal Fisher EWC protection,
    Verified Generative Sleep Replay, JEPA Latent Concept Alignment, and MoE/ACT telemetry.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = dev.startswith("cuda")

    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)

    mcfg = ModelConfig(
        arch="recurrent_concept_v8", width=256, depth=8, heads=8, pos="alibi",
        recurrent=True, vocab_size=VOCAB_SIZE,
        core_loops=core_loops, moe_experts=moe_experts, moe_top_k=moe_top_k,
        moe_expert_dim=moe_expert_dim,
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

    def _aux_terms(model: MathNet) -> torch.Tensor:
        aux = model.get_aux_losses()
        pen = torch.zeros((), dtype=torch.float32, device=dev)
        if aux["moe_loss"] is not None:
            pen = pen + moe_weight * aux["moe_loss"]
        if aux["ponder_loss"] is not None:
            pen = pen + ponder_weight * aux["ponder_loss"]
        return pen

    def _run_pure_v8_stage(
        model: MathNet, tcfg: TaskConfig, sdir: Path, tag: str, steps: int,
        stage_lr: float, stage_wd: float, weights: dict[str, float],
        grok_lamb: float, use_adaptive: bool, use_jepa: bool,
        compress_prob: float, stage_seed: int, stage_long_every: int, exam_n: int = 32,
    ) -> dict[str, Any]:
        sdir.mkdir(parents=True, exist_ok=True)
        _flatten_rnns(model)
        params = model.count_parameters()
        token_budget = 3600 if use_cuda else 8192
        all_t = active_tasks(tcfg)
        t_compact = tuple(t for t in all_t if t not in long_set) or all_t
        t_long = tuple(t for t in all_t if t in long_set) or t_compact
        rng_s = random.Random(stage_seed)
        c_sampler = LengthBucketSampler(rng_s, batch_size, t_compact, tcfg, weights=weights)
        l_sampler = LengthBucketSampler(rng_s, max(24, batch_size // 2), t_long, tcfg, weights=weights)
        adaptive = AdaptiveReplayController(weights, boost=2.0, n_probe=8) if use_adaptive else None

        opt = make_grok_optimizer(model, lr=stage_lr, weight_decay=stage_wd, use_cuda=use_cuda)
        grok = GrokfastEMA(model, alpha=0.98, lamb=grok_lamb) if grok_lamb > 0.0 else None
        ema = ModelEMA(model, decay=0.999)
        start_step, curve, resumed_hist = try_resume_midstage(sdir / "ckpt_latest.pt", model, opt, ema, dev)
        if adaptive is not None and resumed_hist:
            adaptive.history = resumed_hist

        warmup = max(240, steps // 14)
        t0 = time.perf_counter()
        print(f"[{tag} s={seed}] params={params:,} tasks={len(all_t)} loops={core_loops} "
              f"experts={moe_experts}xtop{moe_top_k} steps={start_step}->{steps} bs={batch_size} (tok_budget={token_budget}) "
              f"lr={stage_lr} wd={stage_wd} jepa={jepa_weight if use_jepa else 0.0} comp={compress_prob}", flush=True)

        model.train()
        for step in range(start_step + 1, steps + 1):
            cur_lr = _cosine_lr(step, steps, stage_lr, warmup)
            for g in opt.param_groups:
                g["lr"] = cur_lr
            if adaptive is not None and adapt_every > 0 and step % adapt_every == 0 and step < steps:
                adaptive.update(model, c_sampler, tcfg, dev, step, extra_samplers=(l_sampler,))
            is_long = (step % stage_long_every == 0)
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            jepa_val = 0.0
            full_pairs = l_sampler.next_batch() if is_long else c_sampler.next_batch()
            full_pairs = _maybe_compress_pairs(full_pairs, rng_s, compress_prob)
            n_full = max(len(full_pairs), 1)
            for chunk in _chunk_by_token_budget(full_pairs, token_budget):
                w_c = len(chunk) / float(n_full)
                x, y, pfx = collate(chunk, dev)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                    logits = model(x, prefix_lens=pfx)
                loss = (_seq_loss(logits, y) + _aux_terms(model)) * w_c
                loss.backward()
                step_loss += float(loss.item())
                del logits, loss, x, y, pfx
            if use_jepa and jepa_weight > 0.0 and step % 4 == 0:
                c_pairs = sample_concept_batch(rng_s, 16, bridges=CONCEPT_BRIDGES, split="train")
                jl = jepa_weight * jepa_concept_loss(model, c_pairs, dev)
                jl.backward()
                jepa_val = float(jl.item())
                del jl
            if grok is not None and step >= steps // 3:
                grok.step()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update(model)
            if use_cuda and step % 100 == 0:
                torch.cuda.empty_cache()
            if step % 500 == 0 or step == steps:
                el = time.perf_counter() - t0
                aux_info = model.get_aux_losses()
                curve.append(dict(
                    step=step, loss=round(step_loss, 4), jepa=round(jepa_val, 4),
                    cycles=round(aux_info["mean_cycles"], 3), lr=round(cur_lr, 6), seconds=round(el, 1),
                ))
                print(f"[{tag} s={seed}] step {step}/{steps} loss={step_loss:.4f} jepa={jepa_val:.4f} "
                      f"cyc={aux_info['mean_cycles']:.2f} lr={cur_lr:.2e} ({el:.0f}s)", flush=True)
            if save_every > 0 and step % save_every == 0 and step < steps:
                save_midstage_checkpoint(
                    sdir / "ckpt_latest.pt", model, opt, ema, tcfg, step, curve,
                    (adaptive.history if adaptive is not None else []), tag, seed,
                )

        sec = time.perf_counter() - t0
        if use_cuda:
            torch.cuda.empty_cache()
        ema_sel = _select_ema_or_raw_on_dev(model, ema, tcfg, dev, n_probe=6, seed=stage_seed + 9001)
        print(f"  [{tag}] EMA dev shootout: raw={ema_sel['raw_dev_acc']:.3f} vs ema={ema_sel['ema_dev_acc']:.3f} -> {ema_sel['selected']}", flush=True)
        del ema
        aux_final = model.get_aux_losses()
        save_checkpoint(sdir / "model.pt", model, tcfg, extra=dict(
            regime=tag, seed=seed, steps=steps, params=params, train_seconds=sec,
            ema_selection=ema_sel, mean_cycles=aux_final["mean_cycles"],
            expert_usage=aux_final["expert_usage"],
        ))
        ckpt_tmp = sdir / "ckpt_latest.pt"
        if ckpt_tmp.exists():
            ckpt_tmp.unlink()
        exam = full_exam(model, tcfg, dev, n_seen=exam_n, n_ood=exam_n)
        c_eval = evaluate_concept_alignment(model, dev, n_per_bridge=24) if use_jepa else {}
        rep = dict(
            regime=tag, seed=seed, steps=steps, params=params, train_seconds=round(sec, 1),
            ema_selection=ema_sel, mean_cycles=aux_final["mean_cycles"],
            expert_usage=aux_final["expert_usage"], concept_alignment=c_eval,
            model_cfg=model.cfg.to_dict(), task_cfg=tcfg.__dict__, curve=curve,
            adaptive_history=(adaptive.history if adaptive is not None else []), exam=exam,
        )
        (sdir / "report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        return rep

    def _run_kd_v8_stage(
        model: MathNet, past_tcfg: TaskConfig, new_tcfg: TaskConfig,
        new_tasks: tuple[str, ...], sdir: Path, tag: str, steps: int,
        stage_lr: float, stage_wd: float, replay_ratio: float,
        kd_start: float, kd_end: float, use_jepa: bool, stage_seed: int,
        exam_n: int = 16,
    ) -> tuple[MathNet, dict[str, Any]]:
        if (sdir / "model.pt").exists() and (sdir / "report.json").exists():
            model_ld, _, _ = load_checkpoint(sdir / "model.pt", device=dev)
            rep_ld = json.loads((sdir / "report.json").read_text(encoding="utf-8"))
            print(f"[v8-pipe] {tag} already complete -> loaded {sdir / 'model.pt'}", flush=True)
            return model_ld, rep_ld
        if (sdir / "model.pt").exists():
            model_ld, tcfg_ld, extra = load_checkpoint(sdir / "model.pt", device=dev)
            print(f"[v8-pipe] {tag} weights found -> running exam only for {sdir / 'model.pt'}", flush=True)
            exam = full_exam(model_ld, tcfg_ld, dev, n_seen=exam_n, n_ood=exam_n)
            c_eval = evaluate_concept_alignment(model_ld, dev, n_per_bridge=24) if use_jepa else {}
            rep_ld = dict(
                regime=tag, seed=seed, steps=extra.get("steps", steps),
                params=model_ld.count_parameters(), train_seconds=round(float(extra.get("train_seconds", 0.0)), 1),
                concept_alignment=c_eval, model_cfg=model_ld.cfg.to_dict(),
                task_cfg=tcfg_ld.__dict__, curve=[], adaptive_history=[], exam=exam,
            )
            (sdir / "report.json").write_text(json.dumps(rep_ld, indent=2), encoding="utf-8")
            return model_ld, rep_ld

        sdir.mkdir(parents=True, exist_ok=True)
        if use_cuda:
            torch.cuda.empty_cache()
        model.clear_aux_cache()
        teacher = copy.deepcopy(model).eval().requires_grad_(False)
        _flatten_rnns(model, teacher)
        past_all = active_tasks(past_tcfg)
        past_compact = tuple(t for t in past_all if t not in long_set) or past_all
        past_long = tuple(t for t in past_all if t in long_set) or past_compact

        # Estimate Diagonal Fisher protection on initial stage weights (requires_grad=True!)
        ewc = (
            DiagonalFisherEWC.estimate(model, past_all, past_tcfg, dev, n_batches=20, batch_size=16, seed=stage_seed + 404)
            if ewc_weight > 0.0 else None
        )
        # Optional Verified Generative Sleep buffer
        sleep_buf = (
            VerifiedGenerativeSleepBuffer(teacher, past_all, past_tcfg, dev, UNIFIED_62_WEIGHTS, seed=stage_seed + 505)
            if sleep_mode in ("hybrid", "verified_generative") else None
        )
        if sleep_buf is not None:
            acc_r = sleep_buf.refresh(n_prompts=192)
            print(f"  [{tag}] Verified Generative Sleep initialized (accept_rate={acc_r:.2f}, buf={len(sleep_buf.buffer)})", flush=True)

        token_budget_kd = 2800 if use_cuda else 8192
        n_new = max(16, batch_size - int(round(batch_size * replay_ratio)))
        n_rep_c = max(16, int(round(batch_size * replay_ratio)))
        n_rep_l = max(12, int(round((batch_size // 2) * replay_ratio)))

        rng_s = random.Random(stage_seed)
        new_sampler = LengthBucketSampler(rng_s, n_new, new_tasks, new_tcfg, weights=UNIFIED_62_WEIGHTS)
        rep_c_sampler = LengthBucketSampler(rng_s, n_rep_c, past_compact, past_tcfg, weights=UNIFIED_62_WEIGHTS)
        rep_l_sampler = LengthBucketSampler(rng_s, n_rep_l, past_long, past_tcfg, weights=UNIFIED_62_WEIGHTS)
        adaptive = AdaptiveReplayController(UNIFIED_62_WEIGHTS, boost=2.0, n_probe=8)

        opt = make_grok_optimizer(model, lr=stage_lr, weight_decay=stage_wd, use_cuda=use_cuda)
        ema = ModelEMA(model, decay=0.999)
        start_step, curve, resumed_hist = try_resume_midstage(sdir / "ckpt_latest.pt", model, opt, ema, dev)
        if resumed_hist:
            adaptive.history = resumed_hist

        warmup = max(200, steps // 12)
        t0 = time.perf_counter()
        print(f"[{tag} s={seed}] new={len(new_tasks)} past={len(past_all)} steps={start_step}->{steps} "
              f"bs={n_new}+{n_rep_c} (tok_budget={token_budget_kd}) lr={stage_lr} ewc={ewc_weight} "
              f"jepa={jepa_weight if use_jepa else 0.0} sleep={sleep_mode}", flush=True)

        model.train()
        for step in range(start_step + 1, steps + 1):
            cur_lr = _cosine_lr(step, steps, stage_lr, warmup)
            for g in opt.param_groups:
                g["lr"] = cur_lr
            prog = (step - 1) / max(steps - 1, 1)
            cur_kd = kd_end + 0.5 * (kd_start - kd_end) * (1.0 + math.cos(math.pi * prog))

            if adapt_every > 0 and step % adapt_every == 0 and step < steps:
                adaptive.update(model, rep_c_sampler, past_tcfg, dev, step, extra_samplers=(rep_l_sampler,))
            if sleep_buf is not None and step % 1500 == 0 and step < steps:
                sleep_buf.refresh(n_prompts=192)

            is_long = (step % long_every == 0)
            opt.zero_grad(set_to_none=True)
            tot_l, tot_new, tot_rep, tot_kd = 0.0, 0.0, 0.0, 0.0

            new_pairs_all = new_sampler.next_batch()
            n_new_tot = max(len(new_pairs_all), 1)
            for chunk in _chunk_by_token_budget(new_pairs_all, token_budget_kd):
                w_c = len(chunk) / float(n_new_tot)
                x_new, y_new, pfx_new = collate(chunk, dev)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                    logits_new = model(x_new, prefix_lens=pfx_new)
                l_new = _seq_loss(logits_new, y_new)
                l_ns = ((1.0 - replay_ratio) * l_new + _aux_terms(model)) * w_c
                l_ns.backward()
                tot_new += float(l_new.item()) * w_c
                tot_l += float(l_ns.item())
                del logits_new, l_new, l_ns, x_new, y_new, pfx_new

            use_dream = (
                sleep_buf is not None
                and not is_long
                and (sleep_mode == "verified_generative" or rng_s.random() < 0.5)
            )
            rep_pairs_all = sleep_buf.sample(n_rep_c) if use_dream else (rep_l_sampler.next_batch() if is_long else rep_c_sampler.next_batch())
            if use_dream:
                rep_pairs_all.sort(key=lambda qa: len(qa[0]) + len(qa[1]))
            n_rep_tot = max(len(rep_pairs_all), 1)
            for chunk in _chunk_by_token_budget(rep_pairs_all, token_budget_kd):
                w_c = len(chunk) / float(n_rep_tot)
                x_rep, y_rep, pfx_rep = collate(chunk, dev)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                    logits_rep = model(x_rep, prefix_lens=pfx_rep)
                    with torch.no_grad():
                        t_logits_rep = teacher(x_rep, prefix_lens=pfx_rep)
                l_rep = _seq_loss(logits_rep, y_rep)
                l_kd = _kd_loss(logits_rep, t_logits_rep, y_rep)
                l_rs = (replay_ratio * l_rep + cur_kd * l_kd + _aux_terms(model)) * w_c
                l_rs.backward()
                tot_rep += float(l_rep.item()) * w_c
                tot_kd += float(l_kd.item()) * w_c
                tot_l += float(l_rs.item())
                del logits_rep, t_logits_rep, l_rep, l_kd, l_rs, x_rep, y_rep, pfx_rep

            if ewc is not None:
                ewc_l = ewc_weight * ewc.penalty(model)
                ewc_l.backward()
                tot_l += float(ewc_l.item())
                del ewc_l
            if use_jepa and jepa_weight > 0.0 and step % 4 == 0:
                c_pairs = sample_concept_batch(rng_s, 16, bridges=CONCEPT_BRIDGES, split="train")
                jl = jepa_weight * jepa_concept_loss(model, c_pairs, dev)
                jl.backward()
                tot_l += float(jl.item())
                del jl

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update(model)
            if use_cuda and step % 100 == 0:
                torch.cuda.empty_cache()
            if step % 500 == 0 or step == steps:
                el = time.perf_counter() - t0
                aux_i = model.get_aux_losses()
                curve.append(dict(
                    step=step, loss=round(tot_l, 4), loss_new=round(tot_new, 4),
                    loss_rep=round(tot_rep, 4), loss_kd=round(tot_kd, 4),
                    cycles=round(aux_i["mean_cycles"], 3), seconds=round(el, 1),
                ))
                print(f"[{tag} s={seed}] step {step}/{steps} loss={tot_l:.4f} "
                      f"(new={tot_new:.4f} rep={tot_rep:.4f} kd={tot_kd:.4f} cyc={aux_i['mean_cycles']:.2f}) ({el:.0f}s)",
                      flush=True)
            if save_every > 0 and step % save_every == 0 and step < steps:
                save_midstage_checkpoint(
                    sdir / "ckpt_latest.pt", model, opt, ema, new_tcfg, step, curve,
                    adaptive.history, tag, seed,
                )

        sec = time.perf_counter() - t0
        del teacher, ewc, sleep_buf
        if use_cuda:
            torch.cuda.empty_cache()
        ema_sel = _select_ema_or_raw_on_dev(model, ema, new_tcfg, dev, n_probe=6, seed=stage_seed + 9001)
        print(f"  [{tag}] EMA dev shootout: raw={ema_sel['raw_dev_acc']:.3f} vs ema={ema_sel['ema_dev_acc']:.3f} -> {ema_sel['selected']}", flush=True)
        del ema
        aux_final = model.get_aux_losses()
        params = model.count_parameters()
        save_checkpoint(sdir / "model.pt", model, new_tcfg, extra=dict(
            regime=tag, seed=seed, steps=steps, params=params, train_seconds=sec,
            ema_selection=ema_sel, mean_cycles=aux_final["mean_cycles"],
            expert_usage=aux_final["expert_usage"],
        ))
        ckpt_tmp = sdir / "ckpt_latest.pt"
        if ckpt_tmp.exists():
            ckpt_tmp.unlink()
        exam = full_exam(model, new_tcfg, dev, n_seen=exam_n, n_ood=exam_n)
        c_eval = evaluate_concept_alignment(model, dev, n_per_bridge=24) if use_jepa else {}
        rep = dict(
            regime=tag, seed=seed, steps=steps, params=params, train_seconds=round(sec, 1),
            ema_selection=ema_sel, mean_cycles=aux_final["mean_cycles"],
            expert_usage=aux_final["expert_usage"], concept_alignment=c_eval,
            model_cfg=model.cfg.to_dict(), task_cfg=new_tcfg.__dict__,
            curve=curve, adaptive_history=adaptive.history, exam=exam,
        )
        (sdir / "report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        return model, rep

    # --- STAGE 1: Steps 1-3 Pure Grokking (18 tasks) ---
    if (dir_1 / "model.pt").exists() and (dir_1 / "report.json").exists():
        model, _, _ = load_checkpoint(dir_1 / "model.pt", device=dev)
        rep1 = json.loads((dir_1 / "report.json").read_text(encoding="utf-8"))
        print(f"[v8-pipe] Stage 1 already complete -> loaded {dir_1 / 'model.pt'}", flush=True)
    elif (dir_1 / "model.pt").exists():
        model, tcfg_1_ld, extra1 = load_checkpoint(dir_1 / "model.pt", device=dev)
        exam1 = full_exam(model, tcfg_1_ld, dev, n_seen=32, n_ood=32)
        rep1 = dict(regime="v8_stage1_base", seed=seed, steps=extra1.get("steps", stage1_steps),
                    params=model.count_parameters(), train_seconds=round(float(extra1.get("train_seconds", 0.0)), 1),
                    model_cfg=model.cfg.to_dict(), task_cfg=tcfg_1_ld.__dict__, curve=[], adaptive_history=[], exam=exam1)
        (dir_1 / "report.json").write_text(json.dumps(rep1, indent=2), encoding="utf-8")
    else:
        model = MathNet(mcfg).to(dev)
        rep1 = _run_pure_v8_stage(
            model, tcfg_1, dir_1, "v8_stage1_base", stage1_steps,
            lr, 0.04, DEFAULT_TASK_WEIGHTS, 0.30, False, False, 0.0, seed, long_every, exam_n=32,
        )
    s1 = rep1["exam"]["summary"]
    summaries["stage1_base_s13"] = s1
    print(f"  -> V8 STAGE 1 seen={s1['seen_mean']:.3f} | 12+12={s1['somma_12d_both']:.3f} "
          f"16+16={s1['somma_16d_both']:.3f} 20+20={s1['somma_20d_both']:.3f} "
          f"cmp20={s1['cmp_20d']:.3f} cnt60={s1['count_41_60']:.3f} laws={s1['laws_mean']:.3f}", flush=True)
    if stop_after_stage == 1:
        return summaries

    # --- STAGE 2: Steps 4-6 Arithmetic (25 tasks, KD + Fisher EWC + Verified Generative Sleep) ---
    model, rep2 = _run_kd_v8_stage(
        model, tcfg_1, tcfg_2, STEP4_TASKS + STEP5_TASKS + STEP6_TASKS,
        dir_2, "v8_stage2_arith", stage2_steps, lr * 0.85, 0.03, 0.45, 1.2, 0.15,
        False, seed + 10, exam_n=24,
    )
    s2 = rep2["exam"]["summary"]
    summaries["stage2_arith_s46"] = s2
    print(f"  -> V8 STAGE 2 seen={s2['seen_mean']:.3f} | 16+16={s2['somma_16d_both']:.3f} "
          f"20+20={s2['somma_20d_both']:.3f} mul4x4={s2['mul_4x4']:.3f} div4/2={s2['div_4_2']:.3f} "
          f"laws={s2['laws_mean']:.3f}", flush=True)
    if stop_after_stage == 2:
        return summaries

    # --- STAGE 3: Steps 7-12 Symbolic & Algebra + JEPA Concept Alignment (45 tasks) ---
    model, rep3 = _run_kd_v8_stage(
        model, tcfg_2, tcfg_3,
        STEP7_TASKS + STEP8_TASKS + STEP9_TASKS + STEP11_TASKS + STEP12_TASKS,
        dir_3, "v8_stage3_sym_alg", stage3_steps, lr * 0.78, 0.025, 0.42, 1.1, 0.12,
        True, seed + 20, exam_n=16,
    )
    s3 = rep3["exam"]["summary"]
    summaries["stage3_sym_alg_s712"] = s3
    print(f"  -> V8 STAGE 3 seen={s3['seen_mean']:.3f} | 16+16={s3['somma_16d_both']:.3f} "
          f"20+20={s3['somma_20d_both']:.3f} mul4x4={s3['mul_4x4']:.3f} laws={s3['laws_mean']:.3f}", flush=True)
    if stop_after_stage == 3:
        return summaries

    # --- STAGE 4: Steps 13-15 Deep Logic, FOL, Compositional, Inductive + JEPA + Fisher (62 tasks) ---
    model, rep4 = _run_kd_v8_stage(
        model, tcfg_3, tcfg_4,
        STEP13_TASKS + STEP14_TASKS + STEP15_TASKS + ("risolvi",),
        dir_4, "v8_stage4_comp_fol", stage4_steps, lr * 0.72, 0.02, 0.42, 1.1, 0.12,
        True, seed + 30, exam_n=16,
    )
    s4 = rep4["exam"]["summary"]
    summaries["stage4_comp_fol_s1315"] = s4
    print(f"  -> V8 STAGE 4 seen={s4['seen_mean']:.3f} | sat4v={s4['soddisfa_4v_ood']:.3f} "
          f"seqOOD={s4['sequenza_ood']:.3f} quadOOD={s4['quadratica_ood']:.3f} "
          f"smtFlip={s4['logica_smt_flip_ood']:.3f} laws={s4['laws_mean']:.3f}", flush=True)
    if stop_after_stage == 4:
        return summaries

    # --- STAGE 5: Unified All-62 Consolidation + JEPA + Latent Thought Compression + Full n=32 Exam ---
    if (dir_5 / "model.pt").exists() and (dir_5 / "report.json").exists():
        rep5 = json.loads((dir_5 / "report.json").read_text(encoding="utf-8"))
        print(f"[v8-pipe] Stage 5 already complete -> {dir_5 / 'model.pt'}", flush=True)
    elif (dir_5 / "model.pt").exists():
        model, tcfg_5_ld, extra5 = load_checkpoint(dir_5 / "model.pt", device=dev)
        exam5 = full_exam(model, tcfg_5_ld, dev, n_seen=32, n_ood=32)
        c5 = evaluate_concept_alignment(model, dev, n_per_bridge=24)
        rep5 = dict(regime="v8_stage5_unified_all62", seed=seed, steps=extra5.get("steps", stage5_steps),
                    params=model.count_parameters(), train_seconds=round(float(extra5.get("train_seconds", 0.0)), 1),
                    concept_alignment=c5, model_cfg=model.cfg.to_dict(), task_cfg=tcfg_5_ld.__dict__,
                    curve=[], adaptive_history=[], exam=exam5)
        (dir_5 / "report.json").write_text(json.dumps(rep5, indent=2), encoding="utf-8")
    else:
        rep5 = _run_pure_v8_stage(
            model, tcfg_4, dir_5, "v8_stage5_unified_all62", stage5_steps,
            lr * 0.48, 0.014, UNIFIED_62_WEIGHTS, 0.0, True, True,
            stage5_compress_prob, seed + 40, 4, exam_n=32,
        )
    s5 = rep5["exam"]["summary"]
    summaries["stage5_unified_all62"] = s5
    c5_top1 = rep5.get("concept_alignment", {}).get("mean_top1_retrieval", 0.0)
    print(f"  -> V8 STAGE 5 FINAL seen={s5['seen_mean']:.3f} | 12+12={s5['somma_12d_both']:.3f} "
          f"16+16={s5['somma_16d_both']:.3f} 20+20={s5['somma_20d_both']:.3f} | mul4x4={s5['mul_4x4']:.3f} "
          f"seqOOD={s5['sequenza_ood']:.3f} quadOOD={s5['quadratica_ood']:.3f} "
          f"laws={s5['laws_mean']:.3f} | concept_top1={c5_top1:.3f}", flush=True)

    (out_dir / "v8_pipeline_summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    return summaries
