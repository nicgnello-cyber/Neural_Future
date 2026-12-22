"""NeuroSleep v12 — Unified Frontier Trainers (Split-Pretrain, MathNet 110M, Stratified SFT, Joint Callosum & Tool-Protected DPO).

Supports all 5 coherent v12 stages from one entrypoint:
  1. `--stage pretrain`: Dual-Mode Pretraining (50% strict causal `W=4` + 50% Split-Document Prefix->Suffix) + WSD Anneal!
  2. `--stage math`: `MathNetV12-Pro` (`~110M` DENSE) Unified Algebraic + Proof-State + Physics + Chemistry + Counting SFT + Math-JEPA + Verifier!
  3. `--stage sft`: Stratified SFT (`65-70%` natural Italian Botta-e-Risposta/Multi-Turn/5 Pillars vs `30-35%` formal tools) + Contrastive Polarity!
  4. `--stage joint-callosum` (**NEW in v12!**): Live Dual-Hemisphere Alignment where `MathNetV12` encodes real `z_math_obs`
     conditioned on Brain's `z_intent`, training `CorpusCallosumV12` + Brain Pointer-Copy + Decoder end-to-end!
  5. `--stage dpo`: Short Tool-Protected DPO (`200-400` steps, `>= 45%` `<TOOL>` pairs + KL guard)!
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from neurosleep.v12.algebra_engine_v12 import (
    corrupt_v12_hard_negative,
    sample_v12_jepa_equiv_pair,
    sample_v12_math_item,
)
from neurosleep.v12.brain_v12 import BRAIN_PRESETS_V12, BrainConfigV12, RelationalBrainV12
from neurosleep.v12.corpus_v12 import build_dpo_pairs_v12, sample_natural_math_tool_sft_v12
from neurosleep.v12.math_vocab_v12 import PAD as MATH_PAD, encode_math_v12
from neurosleep.v12.mathnet_v12 import MATHNET_PRESETS_V12, MathNetV12, MathNetV12Config
from neurosleep.v12.tokenizer_v12 import ASSISTANT_ID, BOS_ID, END_ID, PAD_ID, ItalianTokenizerV12


def _enable_fast_math() -> None:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")


def _build_adamw(model: torch.nn.Module, lr: float, weight_decay: float, betas: tuple[float, float], use_cuda: bool) -> torch.optim.AdamW:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in name.lower() or "bias" in name.lower() or "emb" in name.lower():
            no_decay.append(p)
        else:
            decay.append(p)
    groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    if use_cuda:
        try:
            return torch.optim.AdamW(groups, lr=lr, betas=betas, fused=True)
        except Exception:
            pass
    return torch.optim.AdamW(groups, lr=lr, betas=betas)


def _wsd_lr(step: int, total_steps: int, max_lr: float, warmup_frac: float = 0.05, decay_frac: float = 0.20, min_lr_ratio: float = 0.05) -> float:
    w_steps = max(1, int(total_steps * warmup_frac))
    d_steps = max(1, int(total_steps * decay_frac))
    if step <= w_steps:
        return max_lr * (step / w_steps)
    decay_start = total_steps - d_steps
    if step <= decay_start:
        return max_lr
    prog = min(1.0, (step - decay_start) / d_steps)
    return max_lr * (min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog)))


def _pad_seqs(seqs: list[list[int]], pad_id: int, device: torch.device) -> torch.Tensor:
    mx = max(len(s) for s in seqs)
    arr = torch.full((len(seqs), mx), pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        arr[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return arr.to(device)


# ---------------------------------------------------------------------------
# Stage 12.1-B: Dual-Mode Pretraining (50% Causal W=4 + 50% Split Prefix->Suffix)
# ---------------------------------------------------------------------------

def train_brain_pretrain_v12(
    data_dir: Path,
    out_dir: Path,
    steps: int = 2000,
    seq_len: int = 1024,
    micro_batch: int = 8,
    grad_accum: int = 4,
    lr: float = 4.0e-4,
    preset: str = "frontier480m",
    split_prob: float = 0.50,
    use_checkpoint: bool = True,
    resume: Path | None = None,
    seed: int = 12,
    device: str | None = None,
) -> dict[str, Any]:
    _enable_fast_math()
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_cuda = dev.type == "cuda"
    torch.manual_seed(seed)
    rng = random.Random(seed)

    tok = ItalianTokenizerV12.load(data_dir / "tokenizer_v12.json")
    train_mm = np.memmap(data_dir / "pretrain_train.bin", dtype=np.uint16, mode="r")
    anneal_p = data_dir / "pretrain_hq_anneal.bin"
    anneal_mm = np.memmap(anneal_p, dtype=np.uint16, mode="r") if anneal_p.exists() and anneal_p.stat().st_size > seq_len * 4 else None

    kw = BRAIN_PRESETS_V12.get(preset, BRAIN_PRESETS_V12["local45m"])
    cfg = BrainConfigV12(vocab_size=tok.vocab_size, max_seq_len=max(seq_len + 64, 512), use_checkpoint=(use_cuda and use_checkpoint), **kw)
    model = RelationalBrainV12(cfg).to(dev)
    ema = model.make_ema_encoder().to(dev)
    opt = _build_adamw(model, lr=lr, weight_decay=0.10, betas=(0.9, 0.95), use_cuda=use_cuda)
    if resume and resume.exists():
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        if "ema_enc" in ck:
            ema.load_state_dict(ck["ema_enc"])

    def _sample_batch(mm: np.memmap) -> torch.Tensor:
        hi = len(mm) - (seq_len + 2)
        starts = [rng.randint(0, max(0, hi)) for _ in range(micro_batch)]
        batch = np.stack([mm[s : s + seq_len + 1].astype(np.int64) for s in starts], axis=0)
        return torch.from_numpy(batch).to(dev, non_blocking=True)

    t0 = time.perf_counter()
    curve: list[dict[str, float]] = []
    decay_start = int(steps * 0.80)
    model.train()
    for step in range(1, steps + 1):
        cur_lr = _wsd_lr(step, steps, lr)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        in_anneal = (step > decay_start) and (anneal_mm is not None)
        src_mm = anneal_mm if in_anneal else train_mm
        opt.zero_grad(set_to_none=True)
        lm_acc = 0.0
        for ga in range(grad_accum):
            xb = _sample_batch(src_mm)
            use_split = (rng.random() < split_prob)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                loss, m = model.forward_pretrain(xb, ema_enc=ema, split_mode=use_split, compute_erank=(ga == 0 and step % 100 == 0))
                loss = loss / grad_accum
            loss.backward()
            lm_acc += m["lm"] / grad_accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        RelationalBrainV12.update_ema_encoder(ema, model.encoder, decay=0.996)

        if step % max(1, min(100, steps)) == 0 or step == steps:
            curve.append(dict(step=step, lm=round(lm_acc, 4), ppl=round(math.exp(min(20.0, lm_acc)), 2), sec=round(time.perf_counter() - t0, 1)))
        if step % max(1, min(500, steps)) == 0 or step == steps:
            torch.save(dict(cfg=cfg.to_dict(), model=model.state_dict(), ema_enc=ema.state_dict(), step=step), out_dir / "brain_v12_pretrain.pt")

    rep = dict(stage="pretrain_v12_dual", params=sum(p.numel() for p in model.parameters()), steps=steps, curve=curve)
    (out_dir / "pretrain_v12_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


# ---------------------------------------------------------------------------
# Stage 12.1-M: MathNetV12-Pro (~110M DENSE) Unified Algebraic + Proof + Chem/Phys SFT
# ---------------------------------------------------------------------------

def train_mathnet_v12(
    out_dir: Path,
    steps: int = 2000,
    batch_size: int = 24,
    lr: float = 3.0e-4,
    math_preset: str = "pro110m",
    max_digits: int = 10,
    seed: int = 12,
    device: str | None = None,
) -> dict[str, Any]:
    _enable_fast_math()
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_cuda = dev.type == "cuda"
    torch.manual_seed(seed)
    rng = random.Random(seed + 1200)

    cfg = MathNetV12Config(**MATHNET_PRESETS_V12.get(math_preset, MATHNET_PRESETS_V12["local20m"]))
    model = MathNetV12(cfg).to(dev)
    opt = _build_adamw(model, lr=lr, weight_decay=0.05, betas=(0.9, 0.98), use_cuda=use_cuda)
    t0 = time.perf_counter()
    curve: list[dict[str, float]] = []
    model.train()

    for step in range(1, steps + 1):
        cur_lr = _wsd_lr(step, steps, lr)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        exs = [sample_v12_math_item(rng, max_digits=max_digits) for _ in range(batch_size)]
        x = _pad_seqs([e["seq_ids"] for e in exs], MATH_PAD, dev)
        pfx = torch.tensor([e["pfx_len"] for e in exs], dtype=torch.long, device=dev)
        x_neg = _pad_seqs([corrupt_v12_hard_negative(e["seq_ids"], e["pfx_len"], rng) for e in exs], MATH_PAD, dev)

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            h = model.encode_hidden(x[:, :-1], pfx)
            logits = model.lm_head(h)
            tgt = x[:, 1:].clone()
            pos = torch.arange(tgt.size(1), device=dev)[None, :]
            tgt[pos < (pfx[:, None] - 1)] = MATH_PAD
            ce = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=MATH_PAD)
            jepa_loss, jepa_cos = model.latent_step_jepa_loss(x[:, :-1], h, pfx)

            v_pos = model.verify_logits(x[:, :-1], pfx, h=h.detach())
            v_neg = model.verify_logits(x_neg[:, :-1], pfx)
            ver_loss = 0.5 * (
                F.binary_cross_entropy_with_logits(v_pos, torch.ones_like(v_pos))
                + F.binary_cross_entropy_with_logits(v_neg, torch.zeros_like(v_neg))
            )
            p1s, p2s = zip(*[sample_v12_jepa_equiv_pair(rng) for _ in range(min(4, batch_size))])
            eq1 = model.encode_problem_concept(_pad_seqs([encode_math_v12(s) for s in p1s], MATH_PAD, dev))
            eq2 = model.encode_problem_concept(_pad_seqs([encode_math_v12(s) for s in p2s], MATH_PAD, dev))
            eq_loss = (1.0 - (eq1 * eq2).sum(dim=-1)).mean()
            loss = ce + 0.25 * jepa_loss + 0.30 * ver_loss + 0.15 * eq_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % max(1, min(100, steps)) == 0 or step == steps:
            curve.append(dict(step=step, ce=round(float(ce.item()), 4), jepa=round(jepa_cos, 3), sec=round(time.perf_counter() - t0, 1)))
        if step % max(1, min(500, steps)) == 0 or step == steps:
            torch.save(dict(cfg=cfg.to_dict(), model=model.state_dict(), step=step), out_dir / "mathnet_v12.pt")

    rep = dict(stage="mathnet_v12_sft", params=sum(p.numel() for p in model.parameters()), steps=steps, curve=curve)
    (out_dir / "mathnet_v12_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


# ---------------------------------------------------------------------------
# Stage 12.2-B: Stratified SFT (65-70% Natural/Multi-Turn/5 Pillars vs 30-35% Tool)
# ---------------------------------------------------------------------------

def train_brain_sft_v12(
    data_dir: Path,
    pretrain_ckpt: Path,
    out_dir: Path,
    steps: int = 2000,
    micro_batch: int = 8,
    grad_accum: int = 4,
    lr: float = 1.5e-4,
    use_checkpoint: bool = True,
    seed: int = 12,
    device: str | None = None,
) -> dict[str, Any]:
    _enable_fast_math()
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_cuda = dev.type == "cuda"
    rng = random.Random(seed + 2200)

    tok = ItalianTokenizerV12.load(data_dir / "tokenizer_v12.json")
    ck = torch.load(pretrain_ckpt, map_location="cpu", weights_only=False)
    cfg = BrainConfigV12(**ck["cfg"])
    cfg.use_checkpoint = use_cuda and use_checkpoint
    model = RelationalBrainV12(cfg).to(dev)
    model.load_state_dict(ck["model"])

    rows = [json.loads(l) for l in open(data_dir / "sft_train_v12.jsonl", encoding="utf-8") if l.strip()]
    opt = _build_adamw(model, lr=lr, weight_decay=0.05, betas=(0.9, 0.98), use_cuda=use_cuda)
    t0 = time.perf_counter()
    curve: list[dict[str, float]] = []
    model.train()

    for step in range(1, steps + 1):
        cur_lr = _wsd_lr(step, steps, lr)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        cur_think = 1 if step <= steps // 4 else (2 if step <= (3 * steps) // 4 else 3)
        opt.zero_grad(set_to_none=True)
        lm_acc, ep_acc = 0.0, 0.0

        for _ in range(grad_accum):
            batch = [rows[rng.randrange(len(rows))] for _ in range(micro_batch)]
            p_raw = tok.encode_batch([f"<USER> {r['prompt']} <ASSISTANT>" for r in batch])
            t_raw = tok.encode_batch([r["response"] for r in batch])
            p_t = _pad_seqs([([BOS_ID] + ids)[:768] for ids in p_raw], PAD_ID, dev)
            t_t = _pad_seqs([([ASSISTANT_ID] + ids + [END_ID])[:320] for ids in t_raw], PAD_ID, dev)
            ep_tgts = torch.tensor([1.0 if r.get("answerable", True) else 0.0 for r in batch], device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                loss, m = model.forward_sft(p_t, t_t, epistemic_targets=ep_tgts, n_think=cur_think)
                loss = loss / grad_accum
            loss.backward()
            lm_acc += m["sft_lm"] / grad_accum
            ep_acc += m.get("ep_acc", 0.0) / grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % max(1, min(100, steps)) == 0 or step == steps:
            curve.append(dict(step=step, think=cur_think, sft_lm=round(lm_acc, 4), ep_acc=round(ep_acc, 3), sec=round(time.perf_counter() - t0, 1)))
        if step % max(1, min(500, steps)) == 0 or step == steps:
            torch.save(dict(cfg=cfg.to_dict(), model=model.state_dict(), step=step), out_dir / "brain_v12.pt")

    rep = dict(stage="sft_v12", steps=steps, curve=curve)
    (out_dir / "sft_v12_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


# ---------------------------------------------------------------------------
# Stage 12.3: LIVE JOINT DUAL-HEMISPHERE CALLOSUM FINE-TUNING (NEW IN v12!)
# ---------------------------------------------------------------------------

def train_joint_callosum_v12(
    data_dir: Path,
    brain_ckpt: Path,
    math_ckpt: Path,
    out_dir: Path,
    steps: int = 500,
    batch_size: int = 8,
    lr: float = 8.0e-5,
    seed: int = 12,
    device: str | None = None,
) -> dict[str, Any]:
    """End-to-end Neural Corpus Callosum training with LIVE MathNetV12 latent states!

    On every batch:
      1. Brain encodes natural Italian math/proof/chem/phys prompt -> `z_intent = callosum.project_brain_to_math(h)`!
      2. Live MathNetV12 encodes the exact formal trace conditioned on `z_intent` -> returns `(z_math_state, conf)`!
      3. Brain Decoder generates the Italian explanation conditioned on `callosum.project_math_to_brain(z_math_state, conf)` + Pointer-Copy!
    """
    _enable_fast_math()
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_cuda = dev.type == "cuda"
    rng = random.Random(seed + 3300)

    tok = ItalianTokenizerV12.load(data_dir / "tokenizer_v12.json")
    bc = torch.load(brain_ckpt, map_location="cpu", weights_only=False)
    b_cfg = BrainConfigV12(**bc["cfg"])
    b_cfg.use_checkpoint = False
    brain = RelationalBrainV12(b_cfg).to(dev)
    brain.load_state_dict(bc["model"])

    mc = torch.load(math_ckpt, map_location="cpu", weights_only=False)
    mathnet = MathNetV12(MathNetV12Config(**mc["cfg"])).to(dev).eval()
    mathnet.load_state_dict(mc["model"])
    for p in mathnet.parameters():
        p.requires_grad_(False)

    opt = _build_adamw(brain, lr=lr, weight_decay=0.02, betas=(0.9, 0.98), use_cuda=use_cuda)
    t0 = time.perf_counter()
    curve: list[dict[str, float]] = []
    brain.train()

    for step in range(1, steps + 1):
        cur_lr = _wsd_lr(step, steps, lr)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        samples = [sample_natural_math_tool_sft_v12(rng) for _ in range(batch_size)]
        p_t = _pad_seqs([([BOS_ID] + tok.encode(f"<USER> {s['prompt']} <ASSISTANT>"))[:256] for s in samples], PAD_ID, dev)
        t_t = _pad_seqs([([ASSISTANT_ID] + tok.encode(s["response"]) + [END_ID])[:256] for s in samples], PAD_ID, dev)

        # Extract live Brain -> MathNet intent & live MathNet -> Brain latent state!
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            c_p, v_p = brain.encoder(p_t, return_token_states=False)
            h_p = brain.core.forward_states(c_p, chunk_valid=v_p, causal=True)
            z_intent = brain.callosum.project_brain_to_math(h_p[:, -1])

            m_seqs = [encode_math_v12(s["response"].split("<TOOL>")[1].split("</TOOL>")[0].strip(), add_bos=True, add_end=True) for s in samples]
            mx = _pad_seqs(m_seqs, MATH_PAD, dev)
            mpfx = torch.tensor([len(ms) for ms in m_seqs], dtype=torch.long, device=dev)
            h_m = mathnet.encode_hidden(mx, mpfx, z_intent=z_intent)
            z_math = mathnet.extract_callosum_state(mx, mpfx, h=h_m)
            m_conf = torch.sigmoid(mathnet.verify_logits(mx, mpfx, h=h_m))

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            loss, m = brain.forward_sft(p_t, t_t, n_think=2, z_math_obs=z_math, math_conf=m_conf)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(brain.parameters(), 1.0)
        opt.step()

        if step % max(1, min(50, steps)) == 0 or step == steps:
            curve.append(dict(step=step, joint_lm=round(m["sft_lm"], 4), sec=round(time.perf_counter() - t0, 1)))
    torch.save(dict(cfg=b_cfg.to_dict(), model=brain.state_dict(), step=steps), out_dir / "brain_v12_callosum.pt")
    rep = dict(stage="joint_callosum_v12", steps=steps, curve=curve)
    (out_dir / "joint_callosum_v12_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


# ---------------------------------------------------------------------------
# Stage 12.4: Short Tool-Protected DPO (`200-400` steps, `>= 45%` `<TOOL>` pairs!)
# ---------------------------------------------------------------------------

def _decode_seq_logprob_v12(
    model: RelationalBrainV12, p_t: torch.Tensor, t_t: torch.Tensor, n_think: int = 2
) -> tuple[torch.Tensor, torch.Tensor]:
    c_p, v_p, p_tok_states = model.encoder(p_t, return_token_states=True)
    h_mem, _, _ = model.core.think_latent_steps(c_p, prompt_valid=v_p, n_think=n_think, adaptive_loops=False)
    t_extra = h_mem.size(1) - v_p.size(1)
    mv = torch.cat((v_p, torch.ones((v_p.size(0), t_extra), dtype=torch.bool, device=v_p.device)), dim=1) if t_extra > 0 else v_p
    mv = mv.clone()
    mv[:, 0] = True
    cm = mv[:, None, None, :]
    x_dec, y_dec = t_t[:, :-1], t_t[:, 1:]
    lp, _ = model.decoder.forward_logprobs(x_dec, h_mem, cross_mask=cm, prompt_tok_states=p_tok_states, prompt_ids=p_t)
    tok_lp = lp.gather(-1, y_dec.unsqueeze(-1)).squeeze(-1)
    mask = (y_dec != PAD_ID).float()
    seq_lp = (tok_lp * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
    nll = -(tok_lp * mask).sum() / mask.sum().clamp_min(1.0)
    return seq_lp, nll


def train_brain_dpo_v12(
    data_dir: Path,
    sft_ckpt: Path,
    out_dir: Path,
    steps: int = 300,
    micro_batch: int = 4,
    grad_accum: int = 4,
    lr: float = 4.0e-5,
    beta: float = 0.15,
    seed: int = 12,
    device: str | None = None,
) -> dict[str, Any]:
    _enable_fast_math()
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_cuda = dev.type == "cuda"
    rng = random.Random(seed + 4400)

    tok = ItalianTokenizerV12.load(data_dir / "tokenizer_v12.json")
    ck = torch.load(sft_ckpt, map_location="cpu", weights_only=False)
    cfg = BrainConfigV12(**ck["cfg"])
    cfg.use_checkpoint = False
    model = RelationalBrainV12(cfg).to(dev)
    model.load_state_dict(ck["model"])
    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    pairs = build_dpo_pairs_v12(count=max(400, steps * micro_batch), seed=seed)
    opt = _build_adamw(model, lr=lr, weight_decay=0.01, betas=(0.9, 0.98), use_cuda=use_cuda)
    t0 = time.perf_counter()
    curve: list[dict[str, float]] = []
    model.train()

    for step in range(1, steps + 1):
        cur_lr = _wsd_lr(step, steps, lr)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        loss_acc, acc_acc = 0.0, 0.0

        for _ in range(grad_accum):
            batch = [pairs[rng.randrange(len(pairs))] for _ in range(micro_batch)]
            p_t = _pad_seqs([([BOS_ID] + tok.encode(f"<USER> {r['prompt']} <ASSISTANT>"))[:220] for r in batch], PAD_ID, dev)
            c_t = _pad_seqs([([ASSISTANT_ID] + tok.encode(r["chosen"]) + [END_ID])[:200] for r in batch], PAD_ID, dev)
            r_t = _pad_seqs([([ASSISTANT_ID] + tok.encode(r["rejected"]) + [END_ID])[:200] for r in batch], PAD_ID, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                pi_c, nll_c = _decode_seq_logprob_v12(model, p_t, c_t, n_think=2)
                pi_r, _ = _decode_seq_logprob_v12(model, p_t, r_t, n_think=2)
                with torch.no_grad():
                    ref_c, _ = _decode_seq_logprob_v12(ref_model, p_t, c_t, n_think=2)
                    ref_r, _ = _decode_seq_logprob_v12(ref_model, p_t, r_t, n_think=2)
                margin = beta * ((pi_c - ref_c) - (pi_r - ref_r))
                dpo_loss = -F.logsigmoid(margin).mean() + 0.15 * nll_c
                (dpo_loss / grad_accum).backward()
                loss_acc += float(dpo_loss.item()) / grad_accum
                acc_acc += float((margin > 0.0).float().mean().item()) / grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % max(1, min(50, steps)) == 0 or step == steps:
            curve.append(dict(step=step, dpo_loss=round(loss_acc, 4), pref_acc=round(acc_acc, 3), sec=round(time.perf_counter() - t0, 1)))

    torch.save(dict(cfg=cfg.to_dict(), model=model.state_dict(), step=steps), out_dir / "brain_v12_dpo.pt")
    rep = dict(stage="dpo_v12_tool_protected", steps=steps, curve=curve)
    (out_dir / "dpo_v12_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description="NeuroSleep v12-Frontier Unified Trainer")
    ap.add_argument("--stage", choices=("pretrain", "math", "sft", "joint-callosum", "dpo"), required=True)
    ap.add_argument("--preset", choices=("local45m", "mid200m", "frontier480m"), default="frontier480m")
    ap.add_argument("--math-preset", choices=("local20m", "mid50m", "pro110m"), default="pro110m")
    ap.add_argument("--data", type=Path, default=Path("data_v12"))
    ap.add_argument("--out", type=Path, default=Path("runs/v12"))
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--math-ckpt", type=Path, default=None)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--no-checkpoint", action="store_true")
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    if args.stage == "pretrain":
        train_brain_pretrain_v12(args.data, args.out, steps=args.steps, seq_len=args.seq_len, micro_batch=args.micro_batch, grad_accum=args.grad_accum, lr=args.lr, preset=args.preset, use_checkpoint=not args.no_checkpoint, resume=args.resume, device=args.device)
    elif args.stage == "math":
        train_mathnet_v12(args.out, steps=args.steps, batch_size=args.micro_batch, lr=args.lr, math_preset=args.math_preset, device=args.device)
    elif args.stage == "sft":
        train_brain_sft_v12(args.data, args.resume or (args.out / "brain_v12_pretrain.pt"), args.out, steps=args.steps, micro_batch=args.micro_batch, grad_accum=args.grad_accum, lr=args.lr, use_checkpoint=not args.no_checkpoint, device=args.device)
    elif args.stage == "joint-callosum":
        train_joint_callosum_v12(args.data, args.resume or (args.out / "brain_v12.pt"), args.math_ckpt or (args.out / "mathnet_v12.pt"), args.out, steps=args.steps, batch_size=args.micro_batch, lr=args.lr, device=args.device)
    else:
        train_brain_dpo_v12(args.data, args.resume or (args.out / "brain_v12_callosum.pt"), args.out, steps=args.steps, micro_batch=args.micro_batch, grad_accum=args.grad_accum, lr=args.lr, device=args.device)


if __name__ == "__main__":
    main()
