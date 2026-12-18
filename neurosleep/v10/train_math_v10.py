"""2-Stage Trainer for MathNet v10: (1) SFT + Math-JEPA + Calibrated Verifier, (2) Oracle-Verified GRPO RL.

Runs cleanly on 4 GB VRAM (RTX 3050 Laptop) via bfloat16 autocast + compact dense Shift-Pointer blocks!
Zero cheating guarantee: `verify_formal_answer` is used strictly during GRPO RL training & test evaluation,
NEVER during inference!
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

from neurosleep.v10.math_dataset_v10 import (
    ALL_V10_MATH_TASKS,
    corrupt_answer_hard_negative,
    encode_v10_batch_item,
    sample_equivalent_pair_v10,
    sample_v10_math_example,
)
from neurosleep.v10.mathnet_v10 import MathNetV10, MathNetV10Config
from neurosleep.v10.verifier_v10 import compute_calibration_metrics, verify_formal_answer
from neurosleep.v10.vocab_v10 import END, PAD, decode_tokens_v10, encode_example_v10, encode_prompt_v10


def _cosine_lr(step: int, total: int, base_lr: float, warmup: int) -> float:
    if step <= warmup:
        return base_lr * step / max(warmup, 1)
    prog = (step - warmup) / max(total - warmup, 1)
    return base_lr * (0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0))))


def _pad_seqs(seqs: list[list[int]], device: str | torch.device) -> torch.Tensor:
    ml = max(len(s) for s in seqs)
    out = torch.full((len(seqs), ml), PAD, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = torch.tensor(s, dtype=torch.long)
    return out.to(device)


@torch.no_grad()
def _ema_update(ema_model: MathNetV10, online_model: MathNetV10, tau: float = 0.994) -> None:
    for p_e, p_o in zip(ema_model.parameters(), online_model.parameters()):
        p_e.data.mul_(tau).add_(p_o.data, alpha=1.0 - tau)


@torch.no_grad()
def evaluate_mathnet_v10(
    model: MathNetV10,
    device: str | torch.device,
    n_per_task: int = 8,
    max_digits: int = 5,
    best_of_n: int = 1,
    seed: int = 1099,
) -> dict[str, Any]:
    """Strict held-out evaluation across ALL 27 MathNet v10 task families + Verifier AUROC/ECE!"""
    was_training = model.training
    model.eval()
    rng = random.Random(seed)
    by_task: dict[str, float] = {}
    tot_hits = 0
    tot_n = 0
    ver_confs: list[float] = []
    ver_labels: list[int] = []
    samples: list[dict[str, Any]] = []

    for task in ALL_V10_MATH_TASKS:
        hits = 0
        for j in range(n_per_task):
            ex = sample_v10_math_example(rng, task=task, max_digits=max_digits)
            p_ids = encode_prompt_v10(ex["prompt"])
            gen_ids, conf = model.generate_verified(
                p_ids, max_new=96, best_of_n=best_of_n, device=device,
            )
            pred = decode_tokens_v10(gen_ids, show_work=False)
            if task == "logica":
                ok = pred.strip().lower() == ex["answer"].strip().lower()
            else:
                ok = verify_formal_answer(ex["prompt"], pred).ok
            hits += int(ok)
            tot_hits += int(ok)
            tot_n += 1
            ver_confs.append(conf)
            ver_labels.append(int(ok))

            # Also evaluate verifier on a guaranteed wrong hard negative to measure calibration cleanly!
            wrong_ans = corrupt_answer_hard_negative(ex["answer"], rng)
            w_ids, w_pfx = encode_example_v10(ex["prompt"], ex["scratchpad"], wrong_ans)
            w_conf = float(model.verify_sequence(
                torch.tensor([w_ids], dtype=torch.long, device=device),
                prefix_lens=torch.tensor([w_pfx], dtype=torch.long, device=device),
            )[0].item())
            ver_confs.append(w_conf)
            ver_labels.append(0)

            if j == 0:
                samples.append(dict(
                    task=task, prompt=ex["prompt"], expected=ex["answer"],
                    predicted=pred, conf=round(conf, 3), wrong_conf=round(w_conf, 3), ok=ok,
                ))
        by_task[task] = round(hits / max(n_per_task, 1), 4)

    cal = compute_calibration_metrics(ver_confs, ver_labels)
    model.train(was_training)
    return dict(
        overall_acc=round(tot_hits / max(tot_n, 1), 4),
        n_eval=tot_n,
        by_task=by_task,
        verifier_calibration=cal,
        samples=samples,
    )


def train_mathnet_v10(
    out_dir: Path,
    steps: int = 8000,
    batch_size: int = 48,
    lr: float = 4.5e-4,
    max_digits: int = 6,
    jepa_weight: float = 0.15,
    eq_weight: float = 0.10,
    ver_weight: float = 0.25,
    cfg_overrides: dict[str, Any] | None = None,
    seed: int = 1,
    device: str | None = None,
) -> dict[str, Any]:
    """Stage 1: Train 100% dense MathNet v10 with SFT + Latent-Step Math-JEPA + Algebraic-Equivalence + Verifier!"""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = str(dev).startswith("cuda")
    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)

    cfg_kw: dict[str, Any] = {}
    if cfg_overrides:
        cfg_kw.update(cfg_overrides)
    cfg = MathNetV10Config(**cfg_kw)
    model = MathNetV10(cfg).to(dev)
    ema_model = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02, betas=(0.9, 0.98))

    rng = random.Random(seed + 10100)
    warmup = max(200, steps // 12)
    t0 = time.perf_counter()
    curve: list[dict[str, float]] = []
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[MathNet v10 DENSE s={seed}] params={n_params:,} width={cfg.width} loops={cfg.core_loops} "
          f"tasks={len(ALL_V10_MATH_TASKS)} steps={steps} bs={batch_size}", flush=True)

    model.train()
    for step in range(1, steps + 1):
        cur_lr = _cosine_lr(step, steps, lr, warmup)
        for g in opt.param_groups:
            g["lr"] = cur_lr

        # Progressive digit curriculum (1..3 digits early -> full max_digits after 35% of training)
        cur_digits = 2 if step < steps * 0.15 else (4 if step < steps * 0.35 else max_digits)
        exs = [sample_v10_math_example(rng, max_digits=cur_digits) for _ in range(batch_size)]
        seqs: list[list[int]] = []
        pfxs: list[int] = []
        for ex in exs:
            s, p = encode_v10_batch_item(ex)
            seqs.append(s)
            pfxs.append(p)

        x_in = _pad_seqs([s[:-1] for s in seqs], dev)
        y_tgt = _pad_seqs([s[1:] for s in seqs], dev)
        pfx_t = torch.tensor(pfxs, dtype=torch.long, device=dev)
        pos = torch.arange(y_tgt.size(1), device=dev)[None, :]
        ans_mask = (pos >= (pfx_t[:, None] - 1)) & (y_tgt != PAD)
        y_masked = y_tgt.masked_fill(~ans_mask, -100)

        # Build matched hard-negative batch for Calibrated Internal Verifier (every 2nd step for speed!)
        do_ver = (step % 2 == 0) and (ver_weight > 0.0)
        do_eq = (step % 3 == 0) and (eq_weight > 0.0)

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            h_norm, logits = model.forward_hidden(x_in, prefix_lens=pfx_t)
            ce_loss = F.cross_entropy(logits.float().reshape(-1, cfg.vocab_size), y_masked.reshape(-1), ignore_index=-100)

            # 1. Latent-Step Math-JEPA (predict EMA target answer state from prompt state!)
            h_p, h_a = model.pool_prompt_and_answer(h_norm, x_in, pfx_t)
            with torch.no_grad():
                h_ema, _ = ema_model.forward_hidden(x_in, prefix_lens=pfx_t)
                _, h_a_ema = ema_model.pool_prompt_and_answer(h_ema, x_in, pfx_t)
                z_a_ema = ema_model.jepa_proj(h_a_ema)
            jepa_loss, j_met = model.jepa_latent_step_loss(h_p, z_a_ema)

            total_loss = ce_loss + jepa_weight * jepa_loss

            # 2. Calibrated Internal Outcome Verifier (exact positives vs single-digit/sign hard negatives!)
            ver_acc_v = 0.0
            if do_ver:
                half = max(2, batch_size // 2)
                neg_seqs: list[list[int]] = []
                neg_pfxs: list[int] = []
                for ex in exs[:half]:
                    w_ans = corrupt_answer_hard_negative(ex["answer"], rng)
                    ns, npfx = encode_example_v10(ex["prompt"], ex["scratchpad"], w_ans)
                    neg_seqs.append(ns[:-1])
                    neg_pfxs.append(npfx)
                xn = _pad_seqs(neg_seqs, dev)
                pn = torch.tensor(neg_pfxs, dtype=torch.long, device=dev)
                hn_neg, _ = model.forward_hidden(xn, prefix_lens=pn)
                hp_neg, ha_neg = model.pool_prompt_and_answer(hn_neg, xn, pn)

                pos_logits = model.score_verification(h_p[:half].detach(), h_a[:half].detach())
                neg_logits = model.score_verification(hp_neg.detach(), ha_neg.detach())
                v_logits = torch.cat((pos_logits, neg_logits), dim=0)
                v_labels = torch.cat((torch.ones_like(pos_logits), torch.zeros_like(neg_logits)), dim=0)
                ver_loss = F.binary_cross_entropy_with_logits(v_logits, v_labels)
                ver_acc_v = float(((v_logits > 0.0).float() == v_labels).float().mean().item())
                total_loss = total_loss + ver_weight * ver_loss

            # 3. Algebraic-Equivalence Math-JEPA (`a+b <-> b+a`, `2x+4=10 <-> x+2=5`)
            eq_cos_v = 0.0
            if do_eq:
                n_eq = min(24, batch_size)
                pairs = [sample_equivalent_pair_v10(rng) for _ in range(n_eq)]
                xa = _pad_seqs([p[0] for p in pairs], dev)
                xb = _pad_seqs([p[1] for p in pairs], dev)
                eq_loss, eq_met = model.algebraic_equivalence_loss(xa, xb, ema_model)
                eq_cos_v = eq_met["eq_cos"]
                total_loss = total_loss + eq_weight * eq_loss

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        _ema_update(ema_model, model, tau=0.994)

        if step % 400 == 0 or step == steps:
            el = time.perf_counter() - t0
            row = dict(
                step=step, ce=round(float(ce_loss.item()), 4),
                jepa_cos=round(j_met["jepa_cos"], 3),
                eq_cos=round(eq_cos_v, 3),
                ver_acc=round(ver_acc_v, 3),
                seconds=round(el, 1),
            )
            curve.append(row)
            print(f"[MathNet v10] step {step}/{steps} ce={row['ce']:.4f} jepa_cos={row['jepa_cos']:.3f} "
                  f"eq_cos={row['eq_cos']:.3f} ver_acc={row['ver_acc']:.3f} ({el:.0f}s)", flush=True)

    eval_rep = evaluate_mathnet_v10(model, dev, n_per_task=max(2, min(8, steps // 100 + 2)), max_digits=max_digits)
    print(f"  -> [MathNet v10 EVAL] overall_acc={eval_rep['overall_acc']:.3f} "
          f"AUROC={eval_rep['verifier_calibration']['auroc']:.3f} ECE={eval_rep['verifier_calibration']['ece']:.3f}", flush=True)

    torch.save(dict(cfg=cfg.to_dict(), model=model.state_dict(), steps=steps, seed=seed), out_dir / "mathnet_v10.pt")
    report = dict(
        phase="mathnet_v10_sft", seed=seed, steps=steps, params=n_params,
        cfg=cfg.to_dict(), train_seconds=round(time.perf_counter() - t0, 1),
        eval=eval_rep, curve=curve,
    )
    (out_dir / "mathnet_v10_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def train_mathnet_v10_grpo(
    ckpt_path: Path,
    out_dir: Path,
    steps: int = 600,
    group_size: int = 4,
    lr: float = 4e-5,
    kl_beta: float = 0.04,
    temperature: float = 0.7,
    max_digits: int = 6,
    seed: int = 1,
    device: str | None = None,
) -> dict[str, Any]:
    """Stage 2: Oracle-Verified GRPO RL on hard multi-step tasks (PEMDAS, 2nd-deg, verify, algebra, derive)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = str(dev).startswith("cuda")
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = MathNetV10Config(**payload["cfg"])
    policy = MathNetV10(cfg).to(dev)
    policy.load_state_dict(payload["model"])
    ref_model = copy.deepcopy(policy).eval().requires_grad_(False)
    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=0.01)

    hard_tasks = ("calcola", "risolvi", "risolvi2", "verifica", "deriva", "dividi", "moltiplica", "combina", "mcm", "fattorizza")
    rng = random.Random(seed + 10200)
    t0 = time.perf_counter()
    rewards_hist: list[float] = []

    for step in range(1, steps + 1):
        ex = sample_v10_math_example(rng, task=rng.choice(hard_tasks), max_digits=max_digits)
        p_ids = encode_prompt_v10(ex["prompt"])
        pfx_len = len(p_ids)

        trajs: list[list[int]] = []
        rewards: list[float] = []
        for _ in range(group_size):
            g_ids = policy.generate_single(p_ids, max_new=84, temperature=temperature, use_cache=True, device=dev)
            pred = decode_tokens_v10(g_ids, show_work=False)
            ok = verify_formal_answer(ex["prompt"], pred).ok
            trajs.append(p_ids + g_ids)
            rewards.append(1.0 if ok else 0.0)

        mean_r = sum(rewards) / len(rewards)
        rewards_hist.append(mean_r)
        std_r = (sum((r - mean_r) ** 2 for r in rewards) / len(rewards)) ** 0.5
        if std_r < 1e-6:
            continue

        advs = torch.tensor([(r - mean_r) / (std_r + 1e-6) for r in rewards], dtype=torch.float32, device=dev)
        x_in = _pad_seqs([t[:-1] for t in trajs], dev)
        y_tgt = _pad_seqs([t[1:] for t in trajs], dev)
        pfx_t = torch.full((group_size,), pfx_len, dtype=torch.long, device=dev)
        pos = torch.arange(y_tgt.size(1), device=dev)[None, :]
        ans_mask = (pos >= (pfx_t[:, None] - 1)) & (y_tgt != PAD)

        policy.train()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            lp_pol = F.log_softmax(policy(x_in, prefix_lens=pfx_t).float(), dim=-1)
            with torch.no_grad():
                lp_ref = F.log_softmax(ref_model(x_in, prefix_lens=pfx_t).float(), dim=-1)

        tok_lp = lp_pol.gather(-1, y_tgt.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        ref_lp = lp_ref.gather(-1, y_tgt.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        kl = (tok_lp - ref_lp) * ans_mask.float()
        denom = ans_mask.float().sum(dim=1).clamp_min(1.0)
        seq_lp = (tok_lp * ans_mask.float()).sum(dim=1) / denom
        seq_kl = kl.sum(dim=1) / denom
        loss = -(advs * seq_lp).mean() + kl_beta * seq_kl.mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()

    eval_rep = evaluate_mathnet_v10(policy, dev, n_per_task=max(2, min(6, steps // 100 + 2)), max_digits=max_digits, best_of_n=2)
    torch.save(dict(cfg=cfg.to_dict(), model=policy.state_dict(), steps=steps, seed=seed), out_dir / "mathnet_v10_grpo.pt")
    report = dict(
        phase="mathnet_v10_grpo", seed=seed, steps=steps,
        mean_reward=round(sum(rewards_hist) / max(len(rewards_hist), 1), 4),
        train_seconds=round(time.perf_counter() - t0, 1),
        eval=eval_rep,
    )
    (out_dir / "mathnet_v10_grpo_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
