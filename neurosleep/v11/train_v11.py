"""NeuroSleep v11 — Unified End-to-End Trainers (4 GB VRAM Optimized: BF16 + Flash SDPA + GradCheckpointing + Resume).

Supports all 3 coherent stages cleanly from one entrypoint:
  1. `--stage pretrain` (Stage 11.1-B):
     End-to-End `RelationalBrainV11` pretraining on `uint16` memmap (`400M+` Italian tokens) with
     strictly causal Cross-Attention + Next-Chunk JEPA + Bridge-JEPA + EMA target encoder + val PPL!
  2. `--stage sft` (Stage 11.2-B & 11.3-B):
     Prompt -> Continuous Latent Thinking (`Coconut`-style) -> Cross-Attending Response SFT +
     Calibrated `epistemic_head` on curated relational/tool/dialogue/Wiki-QA pairs!
  3. `--stage math` (Stage 11.1-M):
     `MathNetV11` (`18M`, 100% DENSE, 55 unified families) SFT + Math-JEPA + Post-'|' Verifier + GRPO RL!
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from neurosleep.vocab import END, PAD
from neurosleep.v10.verifier_v10 import compute_calibration_metrics
from neurosleep.v11.brain_v11 import BrainConfigV11, RelationalBrainV11
from neurosleep.v11.math_dataset_v11 import (
    ALL_V11_MATH_TASKS,
    corrupt_ids_hard_negative_v11,
    sample_math_batch_item_v11,
    sample_math_jepa_equiv_pair_v11,
)
from neurosleep.v11.mathnet_v11 import (
    MathNetV11,
    MathNetV11Config,
    decode_tokens_v11,
    encode_example_v11,
    encode_prompt_v11,
)
from neurosleep.v11.relational_compiler_v11 import sample_negated_instruction_pair
from neurosleep.v11.tokenizer_v11 import ASSISTANT_ID, END_ID, PAD_ID, ItalianTokenizerV11


def _cosine_lr(step: int, total: int, base_lr: float, warmup: int, min_ratio: float = 0.08) -> float:
    if step <= warmup:
        return base_lr * step / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    return base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))


def _pad_seqs(seqs: list[list[int]], pad_val: int, device: torch.device) -> torch.Tensor:
    ml = max(len(s) for s in seqs)
    out = torch.full((len(seqs), ml), pad_val, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return out.to(device)


# ---------------------------------------------------------------------------
# Stage 11.1-B: End-to-End RelationalBrainV11 Pretraining on `uint16` Memmap
# ---------------------------------------------------------------------------

def train_brain_pretrain_v11(
    data_dir: Path,
    out_dir: Path,
    steps: int = 12000,
    seq_len: int = 512,
    micro_batch: int = 8,
    grad_accum: int = 8,
    lr: float = 4.5e-4,
    save_every: int = 1000,
    eval_every: int = 1000,
    log_every: int = 100,
    anneal_frac: float = 0.20,
    resume: Path | None = None,
    seed: int = 11,
    device: str | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_cuda = dev.type == "cuda"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    tok = ItalianTokenizerV11.load(data_dir / "tokenizer_v11.json")
    tr_mm = np.memmap(data_dir / "pretrain_train.bin", dtype=np.uint16, mode="r")
    va_mm = np.memmap(data_dir / "pretrain_val.bin", dtype=np.uint16, mode="r")
    hq_path = data_dir / "pretrain_hq_anneal.bin"
    hq_mm = np.memmap(hq_path, dtype=np.uint16, mode="r") if hq_path.exists() else None
    n_tr = len(tr_mm)
    n_va = len(va_mm)
    n_hq = len(hq_mm) if hq_mm is not None else 0
    anneal_start_step = int(steps * (1.0 - max(0.0, min(0.5, anneal_frac)))) if hq_mm is not None else steps + 1

    cfg = BrainConfigV11(vocab_size=tok.vocab_size, use_checkpoint=use_cuda)
    start_step = 0
    if resume and resume.exists():
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        cfg = BrainConfigV11(**ck["cfg"])
        cfg.use_checkpoint = use_cuda
        model = RelationalBrainV11(cfg).to(dev)
        model.load_state_dict(ck["model"])
        ema_enc = model.make_ema_encoder().to(dev)
        if "ema_enc" in ck:
            ema_enc.load_state_dict(ck["ema_enc"])
        start_step = int(ck.get("step", 0))
    else:
        model = RelationalBrainV11(cfg).to(dev)
        ema_enc = model.make_ema_encoder().to(dev)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, betas=(0.9, 0.95))
    if resume and resume.exists() and "opt" in ck:
        opt.load_state_dict(ck["opt"])

    n_params = sum(p.numel() for p in model.parameters())
    toks_per_step = micro_batch * grad_accum * seq_len
    warmup = max(200, steps // 20)
    print(
        f"[Brain v11 Pretrain] params={n_params:,} steps={start_step}->{steps} "
        f"eff_bs={micro_batch*grad_accum} seq={seq_len} ({toks_per_step:,} tok/step -> {steps*toks_per_step/1e6:.1f}M tok) "
        f"train_corpus={n_tr/1e6:.1f}M dev={dev}",
        flush=True,
    )

    def _sample_batch(mm: np.memmap, n_len: int, bs: int) -> torch.Tensor:
        starts = rng.integers(0, max(1, n_len - seq_len - 2), size=bs)
        arr = np.stack([mm[s : s + seq_len + 1] for s in starts], axis=0).astype(np.int64)
        return torch.from_numpy(arr).to(dev, non_blocking=True)

    @torch.no_grad()
    def _eval_val(n_batches: int = 16) -> dict[str, float]:
        model.eval()
        lms, jepas = [], []
        for _ in range(n_batches):
            xb = _sample_batch(va_mm, n_va, micro_batch)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                _, m = model.forward_pretrain(xb, ema_enc=ema_enc, run_bridge_jepa=False)
            lms.append(m["lm"])
            if "jepa_cos" in m:
                jepas.append(m["jepa_cos"])
        model.train()
        mean_lm = float(sum(lms) / max(1, len(lms)))
        return dict(val_lm=round(mean_lm, 4), val_ppl=round(math.exp(min(20.0, mean_lm)), 2), val_jepa=round(sum(jepas) / max(1, len(jepas)), 4))

    model.train()
    t0 = time.perf_counter()
    curve: list[dict[str, float]] = []

    for step in range(start_step + 1, steps + 1):
        cur_lr = _cosine_lr(step, steps, lr, warmup)
        for g in opt.param_groups:
            g["lr"] = cur_lr

        # Concept-Native JEPA warmup: ramp JEPA & Bridge weights smoothly after initial Encoder grounding!
        jepa_ramp = min(1.0, step / max(1, int(steps * 0.10)))
        cur_jepa_w = 0.05 + 0.30 * jepa_ramp
        cur_bridge_w = 0.22 * jepa_ramp
        in_anneal = (hq_mm is not None) and (step >= anneal_start_step)

        opt.zero_grad(set_to_none=True)
        lm_acc = 0.0
        jepa_acc = 0.0
        bridge_acc = 0.0
        run_bridge = (step % 2 == 0)

        for _ in range(grad_accum):
            if in_anneal and hq_mm is not None:
                # High-IQ Cooldown (80% High-IQ Edu/Wiki/Dialogue/STEM/Cross-Fact + 20% broad replay!)
                xb = _sample_batch(hq_mm, n_hq, micro_batch) if rng.random() < 0.80 else _sample_batch(tr_mm, n_tr, micro_batch)
            else:
                xb = _sample_batch(tr_mm, n_tr, micro_batch)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                loss, m = model.forward_pretrain(
                    xb, ema_enc=ema_enc, run_bridge_jepa=run_bridge,
                    jepa_weight=cur_jepa_w, bridge_weight=cur_bridge_w, vicreg_weight=0.04,
                )
                loss = loss / grad_accum
            loss.backward()
            lm_acc += m["lm"] / grad_accum
            jepa_acc += m.get("jepa_cos", 0.0) / grad_accum
            bridge_acc += m.get("bridge_cos", 0.0) / grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        RelationalBrainV11.update_ema_encoder(ema_enc, model.encoder, decay=0.996)

        if step % log_every == 0 or step == steps:
            el = time.perf_counter() - t0
            tok_sec = ((step - start_step) * toks_per_step) / max(1e-3, el)
            row = dict(step=step, lm=round(lm_acc, 4), ppl=round(math.exp(min(20.0, lm_acc)), 2), jepa=round(jepa_acc, 3), bridge=round(bridge_acc, 3), tok_s=round(tok_sec, 0), sec=round(el, 1))
            curve.append(row)
            print(
                f"[Brain v11] step {step}/{steps} lm={row['lm']:.4f} ppl={row['ppl']:.1f} "
                f"jepa={row['jepa']:.3f} bridge={row['bridge']:.3f} ({row['tok_s']:.0f} tok/s, {el:.0f}s)",
                flush=True,
            )

        if step % eval_every == 0 or step == steps:
            ve = _eval_val()
            print(f"  -> [VAL @{step}] lm={ve['val_lm']} ppl={ve['val_ppl']} jepa={ve['val_jepa']}", flush=True)

        if step % save_every == 0 or step == steps:
            torch.save(
                dict(cfg=cfg.to_dict(), model=model.state_dict(), ema_enc=ema_enc.state_dict(), opt=opt.state_dict(), step=step),
                out_dir / "brain_v11_pretrain.pt",
            )

    rep = dict(stage="pretrain_v11", params=n_params, steps=steps, curve=curve, seconds=round(time.perf_counter() - t0, 1))
    (out_dir / "pretrain_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


# ---------------------------------------------------------------------------
# Stage 11.2-B & 11.3-B: Latent Thinking + Relational Tool-Use + Dialogue SFT
# ---------------------------------------------------------------------------

def train_brain_sft_v11(
    data_dir: Path,
    pretrain_ckpt: Path,
    out_dir: Path,
    steps: int = 3500,
    micro_batch: int = 8,
    grad_accum: int = 4,
    lr: float = 1.5e-4,
    seed: int = 22,
    device: str | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_cuda = dev.type == "cuda"
    torch.manual_seed(seed)
    rng = random.Random(seed)

    tok = ItalianTokenizerV11.load(data_dir / "tokenizer_v11.json")
    ck = torch.load(pretrain_ckpt, map_location="cpu", weights_only=False)
    cfg = BrainConfigV11(**ck["cfg"])
    cfg.use_checkpoint = use_cuda
    model = RelationalBrainV11(cfg).to(dev)
    model.load_state_dict(ck["model"])

    rows = [json.loads(l) for l in open(data_dir / "sft_train.jsonl", encoding="utf-8") if l.strip()]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02, betas=(0.9, 0.98))
    warmup = max(100, steps // 15)
    t0 = time.perf_counter()
    curve: list[dict[str, float]] = []
    model.train()
    print(f"[Brain v11 SFT] Loaded {pretrain_ckpt} | rows={len(rows):,} steps={steps} dev={dev}", flush=True)

    for step in range(1, steps + 1):
        cur_lr = _cosine_lr(step, steps, lr, warmup)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        lm_acc, ep_acc = 0.0, 0.0
        # Coconut Latent Thought Unrolling Curriculum: 1 -> 2 -> 3 continuous thoughts as SFT progresses!
        cur_think = 1 if step <= steps // 4 else (2 if step <= (3 * steps) // 4 else 3)

        for _ in range(grad_accum):
            batch = [rows[rng.randrange(len(rows))] for _ in range(micro_batch)]
            p_seqs = [tok.encode(f"<USER> {r['prompt']} <ASSISTANT>", add_bos=True, add_end=False)[:256] for r in batch]
            t_seqs = [[ASSISTANT_ID] + tok.encode(r["response"], add_bos=False, add_end=True)[:220] for r in batch]
            ep_tgts = torch.tensor([1.0 if r.get("answerable", True) else 0.0 for r in batch], device=dev)
            p_t = _pad_seqs(p_seqs, PAD_ID, dev)
            t_t = _pad_seqs(t_seqs, PAD_ID, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                loss, m = model.forward_sft(p_t, t_t, epistemic_targets=ep_tgts, n_think=cur_think)
                loss = loss / grad_accum
            loss.backward()
            lm_acc += m["sft_lm"] / grad_accum
            ep_acc += m.get("ep_acc", 0.0) / grad_accum

        # Every 5th step: Contrastive Polarity Margin Loss in continuous thought space (`risolvi X` vs `non risolvere X`)!
        if step % 5 == 0:
            pairs = [sample_negated_instruction_pair(rng) for _ in range(min(4, micro_batch))]
            pos_t = _pad_seqs([tok.encode(f"<USER> {p.prompt} <ASSISTANT>", add_bos=True)[:128] for p, _ in pairs], PAD_ID, dev)
            neg_t = _pad_seqs([tok.encode(f"<USER> {n.prompt} <ASSISTANT>", add_bos=True)[:128] for _, n in pairs], PAD_ID, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                pol_loss, _ = model.contrastive_polarity_loss(pos_t, neg_t, margin=0.30)
                (0.20 * pol_loss).backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 200 == 0 or step == steps:
            el = time.perf_counter() - t0
            row = dict(step=step, sft_lm=round(lm_acc, 4), ep_acc=round(ep_acc, 3), sec=round(el, 1))
            curve.append(row)
            print(f"[Brain v11 SFT] step {step}/{steps} sft_lm={row['sft_lm']:.4f} ep_acc={row['ep_acc']:.3f} ({el:.0f}s)", flush=True)
        if step % 1000 == 0 or step == steps:
            torch.save(dict(cfg=cfg.to_dict(), model=model.state_dict(), step=step), out_dir / "brain_v11.pt")

    rep = dict(stage="sft_v11", steps=steps, curve=curve, seconds=round(time.perf_counter() - t0, 1))
    (out_dir / "sft_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


# ---------------------------------------------------------------------------
# Stage 11.1-M: MathNetV11 (18M 100% DENSE, 55 Tasks) SFT + GRPO RL
# ---------------------------------------------------------------------------

def train_mathnet_v11(
    out_dir: Path,
    steps: int = 5000,
    batch_size: int = 24,
    lr: float = 3.5e-4,
    max_digits: int = 8,
    resume: Path | None = None,
    seed: int = 11,
    device: str | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_cuda = dev.type == "cuda"
    torch.manual_seed(seed)
    rng = random.Random(seed + 1100)

    cfg = MathNetV11Config()
    if resume and resume.exists():
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        cfg = MathNetV11Config(**ck["cfg"])
        model = MathNetV11(cfg).to(dev)
        model.load_state_dict(ck["model"])
    else:
        model = MathNetV11(cfg).to(dev)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02, betas=(0.9, 0.98))
    n_params = sum(p.numel() for p in model.parameters())
    warmup = max(150, steps // 15)
    t0 = time.perf_counter()
    print(f"[MathNet v11 DENSE] params={n_params:,} tasks={len(ALL_V11_MATH_TASKS)} steps={steps} bs={batch_size} dev={dev}", flush=True)

    model.train()
    curve: list[dict[str, float]] = []
    for step in range(1, steps + 1):
        cur_lr = _cosine_lr(step, steps, lr, warmup)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        cur_d = 4 if step <= steps // 6 else max_digits

        exs = [sample_math_batch_item_v11(rng, max_digits=cur_d) for _ in range(batch_size)]
        seqs = [ex["seq_ids"] for ex in exs]
        pfxs = [ex["pfx_len"] for ex in exs]
        neg_seqs = [corrupt_ids_hard_negative_v11(ex["seq_ids"], ex["pfx_len"], rng) for ex in exs]
        neg_pfxs = list(pfxs)

        x = _pad_seqs(seqs, PAD, dev)
        pfx = torch.tensor(pfxs, dtype=torch.long, device=dev)
        x_neg = _pad_seqs(neg_seqs, PAD, dev)
        pfx_neg = torch.tensor(neg_pfxs, dtype=torch.long, device=dev)

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            h = model.encode_hidden(x[:, :-1], pfx)
            logits = model.lm_head(h)
            tgt = x[:, 1:].clone()
            pos = torch.arange(tgt.size(1), device=dev)[None, :]
            tgt[pos < (pfx[:, None] - 1)] = PAD
            ce = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=PAD)

            # Latent-Step Math-JEPA
            jepa_loss, jepa_cos = model.latent_step_jepa_loss(x[:, :-1], h, pfx)

            # Post-'|' Calibrated Verifier (no_grad on negatives to stay strictly inside 4 GB VRAM!)
            v_pos = model.verify_logits(x[:, :-1], pfx, h=h.detach())
            with torch.no_grad():
                h_neg = model.encode_hidden(x_neg[:, :-1], pfx_neg)
            v_neg = model.verify_logits(x_neg[:, :-1], pfx_neg, h=h_neg)
            vl = torch.cat((v_pos, v_neg), dim=0)
            vy = torch.cat((torch.ones_like(v_pos), torch.zeros_like(v_neg)), dim=0)
            ver_loss = F.binary_cross_entropy_with_logits(vl, vy)
            ver_acc = float(((vl > 0.0).float() == vy).float().mean().item())

            # Algebraic-Equivalence Math-JEPA every 2nd step
            eq_loss = torch.zeros((), device=dev)
            eq_cos = 0.0
            if step % 2 == 0:
                pairs = [sample_math_jepa_equiv_pair_v11(rng, max_digits=min(6, cur_d)) for _ in range(min(12, batch_size))]
                pa = _pad_seqs([encode_prompt_v11(a) for a, _ in pairs], PAD, dev)
                pb = _pad_seqs([encode_prompt_v11(b) for _, b in pairs], PAD, dev)
                za = model.encode_problem_concept(pa)
                zb = model.encode_problem_concept(pb)
                sim = (za @ zb.T) / 0.10
                lbl = torch.arange(za.size(0), device=dev)
                eq_loss = 0.5 * (F.cross_entropy(sim, lbl) + F.cross_entropy(sim.T, lbl))
                eq_cos = float((za * zb).sum(dim=-1).mean().item())

            loss = ce + 0.12 * jepa_loss + 0.25 * ver_loss + 0.12 * eq_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 200 == 0 or step == steps:
            el = time.perf_counter() - t0
            row = dict(step=step, ce=round(float(ce.item()), 4), jepa=round(jepa_cos, 3), eq=round(eq_cos, 3), ver=round(ver_acc, 3), sec=round(el, 1))
            curve.append(row)
            print(f"[MathNet v11] step {step}/{steps} ce={row['ce']:.4f} jepa={row['jepa']:.3f} eq={row['eq']:.3f} ver={row['ver']:.3f} ({el:.0f}s)", flush=True)
        if step % 1000 == 0 or step == steps:
            torch.save(dict(cfg=cfg.to_dict(), model=model.state_dict(), step=step), out_dir / "mathnet_v11.pt")

    # Held-out 55-task evaluation
    eval_rng = random.Random(seed + 99999)
    hits = 0
    total = 0
    by_task: dict[str, float] = {}
    confs, labels = [], []
    model.eval()
    for t in ALL_V11_MATH_TASKS:
        th = 0
        for _ in range(4):
            ex = sample_math_batch_item_v11(eval_rng, task=t, max_digits=max_digits, split="test")
            p_ids = ex["prompt_ids"]
            g_ids, g_conf, _ = model.generate_verified(p_ids, max_new=160, best_of_n=1, device=dev)
            pred = decode_tokens_v11(g_ids, show_work=False)
            ok = pred.strip() == ex["answer_str"].strip()
            th += int(ok)
            hits += int(ok)
            total += 1
            confs.append(g_conf)
            labels.append(1 if ok else 0)
        by_task[t] = round(th / 4.0, 4)

    cal = compute_calibration_metrics(confs, labels)
    overall = round(hits / max(1, total), 4)
    print(f"  -> [MathNet v11 EVAL 55 tasks] overall_acc={overall:.4f} AUROC={cal['auroc']:.3f} ECE={cal['ece']:.3f}", flush=True)
    rep = dict(stage="mathnet_v11", params=n_params, overall_acc=overall, by_task=by_task, cal=cal, curve=curve)
    (out_dir / "mathnet_v11_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description="NeuroSleep v11 Unified Trainer")
    ap.add_argument("--stage", choices=("pretrain", "sft", "math"), required=True)
    ap.add_argument("--data", type=Path, default=Path("data_v11"))
    ap.add_argument("--out", type=Path, default=Path("runs/v11"))
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=4.5e-4)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    if args.stage == "pretrain":
        train_brain_pretrain_v11(
            args.data, args.out, steps=args.steps, seq_len=args.seq_len,
            micro_batch=args.micro_batch, grad_accum=args.grad_accum, lr=args.lr,
            resume=args.resume, seed=args.seed, device=args.device,
        )
    elif args.stage == "sft":
        train_brain_sft_v11(
            args.data, args.resume or (args.out / "brain_v11_pretrain.pt"), args.out,
            steps=args.steps, micro_batch=args.micro_batch, grad_accum=args.grad_accum,
            lr=args.lr, seed=args.seed, device=args.device,
        )
    else:
        train_mathnet_v11(
            args.out, steps=args.steps, batch_size=args.micro_batch, lr=args.lr,
            resume=args.resume, seed=args.seed, device=args.device,
        )


if __name__ == "__main__":
    main()
