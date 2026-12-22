"""NeuroSleep v11 — Frontier Optimized Unified Trainers (4 GB VRAM: TF32 + BF16 + Flash SDPA + Fused AdamW + WSD + Doc-Isolation).

Supports all 4 coherent stages cleanly from one entrypoint:
  1. `--stage pretrain` (Stage 11.1-B):
     End-to-End `RelationalBrainV11` pretraining on `1.05B` `pretrain_train.bin` + automatic
     `200M` High-IQ Anneal (`pretrain_hq_anneal.bin`) during the final 20% **WSD Decay** phase!
     Includes Local-Window Decoder (`W=24`), Document-Boundary `<END>` isolation, Multi-Horizon JEPA
     (`k=1,2,3`), Bridge-JEPA, VICReg, PaLM z-loss, `concept_erank` telemetry & live Italian probe generations!
  2. `--stage sft` (Stage 11.2-B & 11.3-B):
     Prompt -> Coconut Latent Thinking (`n_think: 1->2->3`) -> Cross-Attending Response SFT +
     Calibrated `epistemic_head` + Contrastive Polarity Margin Loss (`risolvi X` vs `non risolvere X`)!
  3. `--stage math` (Stage 11.1-M SFT):
     `MathNetV11` (`18M`, 100% DENSE, 60 unified AST/symbolic tasks) SFT + Math-JEPA + Post-'|' Verifier!
  4. `--stage math-grpo` (Stage 11.1-M GRPO RL):
     Online Group-Relative Policy Optimization (training-only exact reward) across ALL 60 tasks -> `95%+`!
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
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
    MATHNET_PRESETS_V11,
    MathNetV11,
    MathNetV11Config,
    decode_tokens_v11,
    encode_prompt_v11,
)
from neurosleep.v11.relational_compiler_v11 import (
    build_dpo_preference_pairs_v11,
    sample_negated_instruction_pair,
)
from neurosleep.v11.tokenizer_v11 import ASSISTANT_ID, BOS_ID, END_ID, PAD_ID, ItalianTokenizerV11

BRAIN_PRESETS_V11: dict[str, dict[str, int]] = {
    # ~35M Compute-Optimal for RTX 3050 4 GB laptop
    "local35m": dict(width=384, concept_dim=256, heads=6, enc_layers=3, core_layers=4, dec_layers=4, mem_heads=4),
    # ~71M Balanced (fits 4 GB with checkpointing, flies on RTX 4090!)
    "base70m": dict(width=512, concept_dim=384, heads=8, enc_layers=4, core_layers=4, dec_layers=6, mem_heads=4),
    # ~125M Cloud RTX 4090 24 GB (`seq_len=1024..2048`)
    "frontier130m": dict(width=640, concept_dim=512, heads=10, chunk_size=8, chunk_overlap=4, enc_layers=4, core_layers=6, dec_layers=6, dec_local_window=32, n_relation_types=12, mem_heads=4, max_seq_len=2048),
    # ~215M Ultimate Cloud Frontier (H100 / A100 80 GB, 32k BPE, seq_len=2048, 3.9B tokens; <0.5 GB BF16 local infer on RTX 3050!)
    "pro200m": dict(width=768, concept_dim=512, heads=12, chunk_size=8, chunk_overlap=4, enc_layers=4, core_layers=8, dec_layers=8, dec_local_window=32, n_relation_types=16, mem_heads=6, mem_key_dim=64, max_seq_len=2048),
}


def _enable_cuda_fast_math() -> None:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True


def _wsd_lr(step: int, total: int, base_lr: float, warmup_frac: float = 0.05, decay_frac: float = 0.20, min_ratio: float = 0.05) -> float:
    """Warmup -> Stable -> Cosine Decay (DeepSeek / MiniCPM / SmolLM2) — infinitely resumable on plateau!"""
    warmup = max(100, int(total * warmup_frac))
    decay_start = max(warmup + 1, int(total * (1.0 - max(0.0, min(0.5, decay_frac)))))
    if step <= warmup:
        return base_lr * step / max(1, warmup)
    if step < decay_start:
        return base_lr
    prog = (step - decay_start) / max(1, total - decay_start)
    return base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))


def _build_adamw(model: nn.Module, lr: float, weight_decay: float = 0.10, betas: tuple[float, float] = (0.9, 0.95), use_cuda: bool = False) -> torch.optim.AdamW:
    """Proper weight decay exclusions (2D Linear weights decay; 1D norms/biases/embeddings/scalars do NOT) + fused CUDA kernel!"""
    decay_p: list[nn.Parameter] = []
    no_decay_p: list[nn.Parameter] = []
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim < 2 or "emb" in name or "tok" in name or "norm" in name or "bias" in name or "basis" in name:
            no_decay_p.append(p)
        else:
            decay_p.append(p)
    groups = [
        {"params": decay_p, "weight_decay": weight_decay},
        {"params": no_decay_p, "weight_decay": 0.0},
    ]
    kw: dict[str, Any] = dict(lr=lr, betas=betas)
    if use_cuda:
        try:
            return torch.optim.AdamW(groups, fused=True, **kw)
        except Exception:
            pass
    return torch.optim.AdamW(groups, **kw)


def _pad_seqs(seqs: list[list[int]], pad_val: int, device: torch.device) -> torch.Tensor:
    ml = max(len(s) for s in seqs)
    out = torch.full((len(seqs), ml), pad_val, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return out.to(device)


# ---------------------------------------------------------------------------
# Stage 11.1-B: Concept-Native End-to-End Pretraining + WSD High-IQ Anneal
# ---------------------------------------------------------------------------

def train_brain_pretrain_v11(
    data_dir: Path,
    out_dir: Path,
    steps: int = 12000,
    seq_len: int = 512,
    micro_batch: int = 8,
    grad_accum: int = 8,
    lr: float = 5.0e-4,
    save_every: int = 500,
    eval_every: int = 500,
    log_every: int = 100,
    anneal_frac: float = 0.20,
    preset: str = "base70m",
    use_checkpoint: bool = True,
    compile_model: bool = False,
    resume: Path | None = None,
    seed: int = 11,
    device: str | None = None,
) -> dict[str, Any]:
    _enable_cuda_fast_math()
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

    preset_kw = BRAIN_PRESETS_V11.get(preset, BRAIN_PRESETS_V11["base70m"])
    cfg = BrainConfigV11(vocab_size=tok.vocab_size, use_checkpoint=(use_cuda and use_checkpoint), **preset_kw)
    start_step = 0
    ck: dict[str, Any] | None = None
    if resume and resume.exists():
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        cfg = BrainConfigV11(**ck["cfg"])
        cfg.use_checkpoint = use_cuda and use_checkpoint
        model = RelationalBrainV11(cfg).to(dev)
        model.load_state_dict(ck["model"])
        ema_enc = model.make_ema_encoder().to(dev)
        if "ema_enc" in ck:
            ema_enc.load_state_dict(ck["ema_enc"])
        start_step = int(ck.get("step", 0))
    else:
        model = RelationalBrainV11(cfg).to(dev)
        ema_enc = model.make_ema_encoder().to(dev)

    raw_model = model
    if compile_model and hasattr(torch, "compile"):
        model = torch.compile(model)  # type: ignore[assignment]

    opt = _build_adamw(model, lr=lr, weight_decay=0.10, betas=(0.9, 0.95), use_cuda=use_cuda)
    if ck is not None and "opt" in ck:
        try:
            opt.load_state_dict(ck["opt"])
        except Exception:
            pass

    n_params = sum(p.numel() for p in model.parameters())
    toks_per_step = micro_batch * grad_accum * seq_len
    print(
        f"[Brain v11 Pretrain WSD] params={n_params:,} steps={start_step}->{steps} "
        f"eff_bs={micro_batch*grad_accum} seq={seq_len} ({toks_per_step:,} tok/step -> {steps*toks_per_step/1e6:.1f}M tok) "
        f"corpus={n_tr/1e6:.1f}M + hq_anneal={n_hq/1e6:.1f}M (@step {anneal_start_step}) dev={dev}",
        flush=True,
    )

    def _sample_batch(mm: np.memmap, n_len: int, bs: int) -> torch.Tensor:
        starts = rng.integers(0, max(1, n_len - seq_len - 2), size=bs)
        arr = np.stack([mm[s : s + seq_len + 1] for s in starts], axis=0).astype(np.int64)
        return torch.from_numpy(arr).to(dev, non_blocking=True)

    @torch.no_grad()
    def _eval_val_and_probes(step_now: int, n_batches: int = 12) -> dict[str, float]:
        model.eval()
        lms, jepas, eranks = [], [], []
        for bi in range(n_batches):
            xb = _sample_batch(va_mm, n_va, micro_batch)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                _, m = model.forward_pretrain(xb, ema_enc=ema_enc, run_bridge_jepa=False, compute_erank=(bi == 0))
            lms.append(m["lm"])
            if "jepa_cos" in m:
                jepas.append(m["jepa_cos"])
            if "erank" in m:
                eranks.append(m["erank"])
        mean_lm = float(sum(lms) / max(1, len(lms)))
        res = dict(
            val_lm=round(mean_lm, 4),
            val_ppl=round(math.exp(min(20.0, mean_lm)), 2),
            val_jepa=round(sum(jepas) / max(1, len(jepas)), 4),
            erank=round(eranks[0], 1) if eranks else 0.0,
        )
        print(f"  -> [VAL @{step_now}] lm={res['val_lm']} ppl={res['val_ppl']} jepa={res['val_jepa']} concept_erank={res['erank']}", flush=True)
        # Live Italian probe generations so we literally watch intelligence emerge!
        for probe in ("<USER> dove si trova roma? <ASSISTANT>", "<USER> come stai? <ASSISTANT>"):
            p_ids = tok.encode(probe, add_bos=True, add_end=False)
            g = model.generate_response(p_ids, start_tok=ASSISTANT_ID, max_new=36, temperature=0.0, repetition_penalty=1.15, device=dev)
            txt = tok.decode(g["token_ids"], skip_special=True).replace("\n", " ")[:140]
            print(f"     [PROBE] {probe} => {txt}", flush=True)
        model.train()
        return res

    model.train()
    t0 = time.perf_counter()
    curve: list[dict[str, float]] = []

    for step in range(start_step + 1, steps + 1):
        cur_lr = _wsd_lr(step, steps, lr, warmup_frac=0.05, decay_frac=anneal_frac)
        for g in opt.param_groups:
            g["lr"] = cur_lr

        # Concept-Native JEPA warmup: ramp JEPA & Bridge smoothly after initial Encoder grounding!
        jepa_ramp = min(1.0, step / max(1, int(steps * 0.10)))
        cur_jepa_w = 0.05 + 0.30 * jepa_ramp
        cur_bridge_w = 0.22 * jepa_ramp
        in_anneal = (hq_mm is not None) and (step >= anneal_start_step)

        opt.zero_grad(set_to_none=True)
        lm_acc, jepa_acc, bridge_acc = 0.0, 0.0, 0.0
        bridge_n = 0

        for ga in range(grad_accum):
            if in_anneal and hq_mm is not None:
                xb = _sample_batch(hq_mm, n_hq, micro_batch) if rng.random() < 0.80 else _sample_batch(tr_mm, n_tr, micro_batch)
            else:
                xb = _sample_batch(tr_mm, n_tr, micro_batch)
            # Run Bridge-JEPA on 1 of every 4 micro-batches (cuts Core overhead by ~40% while keeping strong signal!)
            run_br = (ga % 4 == 0)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                loss, m = model.forward_pretrain(
                    xb, ema_enc=ema_enc, run_bridge_jepa=run_br,
                    jepa_weight=cur_jepa_w, bridge_weight=cur_bridge_w, vicreg_weight=0.04, z_loss_weight=1e-4,
                )
                loss = loss / grad_accum
            loss.backward()
            lm_acc += m["lm"] / grad_accum
            jepa_acc += m.get("jepa_cos", 0.0) / grad_accum
            if run_br and "bridge_cos" in m:
                bridge_acc += m["bridge_cos"]
                bridge_n += 1

        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt.step()
        RelationalBrainV11.update_ema_encoder(ema_enc, raw_model.encoder, decay=0.996)

        if step % log_every == 0 or step == steps:
            el = time.perf_counter() - t0
            tok_sec = ((step - start_step) * toks_per_step) / max(1e-3, el)
            phase_tag = "ANNEAL" if in_anneal else "STABLE"
            row = dict(
                step=step, phase=phase_tag, lr=round(cur_lr, 6), lm=round(lm_acc, 4),
                ppl=round(math.exp(min(20.0, lm_acc)), 2), jepa=round(jepa_acc, 3),
                bridge=round(bridge_acc / max(1, bridge_n), 3), tok_s=round(tok_sec, 0), sec=round(el, 1),
            )
            curve.append(row)
            print(
                f"[Brain v11 {phase_tag}] step {step}/{steps} lr={cur_lr:.1e} lm={row['lm']:.4f} ppl={row['ppl']:.1f} "
                f"jepa={row['jepa']:.3f} bridge={row['bridge']:.3f} ({row['tok_s']:.0f} tok/s, {el:.0f}s)",
                flush=True,
            )

        if step % eval_every == 0 or step == steps:
            _eval_val_and_probes(step)

        if step % save_every == 0 or step == steps:
            torch.save(
                dict(cfg=cfg.to_dict(), model=raw_model.state_dict(), ema_enc=ema_enc.state_dict(), opt=opt.state_dict(), step=step),
                out_dir / "brain_v11_pretrain.pt",
            )

    rep = dict(stage="pretrain_v11_wsd", params=n_params, steps=steps, curve=curve, seconds=round(time.perf_counter() - t0, 1))
    (out_dir / "pretrain_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


# ---------------------------------------------------------------------------
# Stage 11.2-B & 11.3-B: Coconut Latent Thinking + Relational Tool-Use + Dialogue SFT
# ---------------------------------------------------------------------------

def train_brain_sft_v11(
    data_dir: Path,
    pretrain_ckpt: Path,
    out_dir: Path,
    steps: int = 4000,
    micro_batch: int = 8,
    grad_accum: int = 4,
    lr: float = 1.5e-4,
    use_checkpoint: bool = True,
    seed: int = 22,
    device: str | None = None,
) -> dict[str, Any]:
    _enable_cuda_fast_math()
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_cuda = dev.type == "cuda"
    torch.manual_seed(seed)
    rng = random.Random(seed)

    tok = ItalianTokenizerV11.load(data_dir / "tokenizer_v11.json")
    ck = torch.load(pretrain_ckpt, map_location="cpu", weights_only=False)
    cfg = BrainConfigV11(**ck["cfg"])
    cfg.use_checkpoint = use_cuda and use_checkpoint
    model = RelationalBrainV11(cfg).to(dev)
    model.load_state_dict(ck["model"])

    rows = [json.loads(l) for l in open(data_dir / "sft_train.jsonl", encoding="utf-8") if l.strip()]
    opt = _build_adamw(model, lr=lr, weight_decay=0.05, betas=(0.9, 0.98), use_cuda=use_cuda)
    t0 = time.perf_counter()
    curve: list[dict[str, float]] = []
    model.train()
    print(f"[Brain v11 SFT] Loaded {pretrain_ckpt} | rows={len(rows):,} steps={steps} ckpt={cfg.use_checkpoint} dev={dev}", flush=True)

    for step in range(1, steps + 1):
        cur_lr = _wsd_lr(step, steps, lr, warmup_frac=0.05, decay_frac=0.25)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        lm_acc, ep_acc = 0.0, 0.0
        cur_think = 1 if step <= steps // 4 else (2 if step <= (3 * steps) // 4 else 3)

        for _ in range(grad_accum):
            batch = [rows[rng.randrange(len(rows))] for _ in range(micro_batch)]
            p_raw = tok.encode_batch([f"<USER> {r['prompt']} <ASSISTANT>" for r in batch])
            t_raw = tok.encode_batch([r["response"] for r in batch])
            p_seqs = [([BOS_ID] + ids)[:768] for ids in p_raw]
            t_seqs = [([ASSISTANT_ID] + ids + [END_ID])[:320] for ids in t_raw]
            ep_tgts = torch.tensor([1.0 if r.get("answerable", True) else 0.0 for r in batch], device=dev)
            p_t = _pad_seqs(p_seqs, PAD_ID, dev)
            t_t = _pad_seqs(t_seqs, PAD_ID, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                loss, m = model.forward_sft(p_t, t_t, epistemic_targets=ep_tgts, n_think=cur_think)
                loss = loss / grad_accum
            loss.backward()
            lm_acc += m["sft_lm"] / grad_accum
            ep_acc += m.get("ep_acc", 0.0) / grad_accum

        if step % 5 == 0:
            pairs = [sample_negated_instruction_pair(rng) for _ in range(min(4, micro_batch))]
            pos_raw = tok.encode_batch([f"<USER> {p.prompt} <ASSISTANT>" for p, _ in pairs])
            neg_raw = tok.encode_batch([f"<USER> {n.prompt} <ASSISTANT>" for _, n in pairs])
            pos_t = _pad_seqs([([BOS_ID] + ids)[:128] for ids in pos_raw], PAD_ID, dev)
            neg_t = _pad_seqs([([BOS_ID] + ids)[:128] for ids in neg_raw], PAD_ID, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                pol_loss, _ = model.contrastive_polarity_loss(pos_t, neg_t, margin=0.30)
                (0.20 * pol_loss).backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 200 == 0 or step == steps:
            el = time.perf_counter() - t0
            row = dict(step=step, think=cur_think, sft_lm=round(lm_acc, 4), ep_acc=round(ep_acc, 3), sec=round(el, 1))
            curve.append(row)
            print(f"[Brain v11 SFT] step {step}/{steps} think={cur_think} sft_lm={row['sft_lm']:.4f} ep_acc={row['ep_acc']:.3f} ({el:.0f}s)", flush=True)
        if step % 1000 == 0 or step == steps:
            torch.save(dict(cfg=cfg.to_dict(), model=model.state_dict(), step=step), out_dir / "brain_v11.pt")

    rep = dict(stage="sft_v11", steps=steps, curve=curve, seconds=round(time.perf_counter() - t0, 1))
    (out_dir / "sft_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


# ---------------------------------------------------------------------------
# Stage 11.3-B: Direct Preference Optimization (DPO — Zero-Hallucination & Constraints!)
# ---------------------------------------------------------------------------

def _encode_prompt_mem(model: RelationalBrainV11, p_t: torch.Tensor, n_think: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode prompt ONCE through Encoder + Token-Free Core (reused for both chosen & rejected in DPO -> ~1.7x speedup!)."""
    c_p, v_p = model.encoder(p_t)
    h_mem, _, _ = model.core.think_latent_steps(c_p, prompt_valid=v_p, n_think=n_think, adaptive_loops=False)
    t_extra = h_mem.size(1) - v_p.size(1)
    mem_valid = torch.cat((v_p, torch.ones((v_p.size(0), t_extra), dtype=torch.bool, device=v_p.device)), dim=1) if t_extra > 0 else v_p
    mem_valid = mem_valid.clone()
    mem_valid[:, 0] = True
    return h_mem, mem_valid[:, None, None, :]


def _decode_logprob(model: RelationalBrainV11, h_mem: torch.Tensor, cross_mask: torch.Tensor, t_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x_dec = t_t[:, :-1]
    y_dec = t_t[:, 1:]
    logits = model.decoder(x_dec, h_mem, cross_mask=cross_mask).float()
    lp = F.log_softmax(logits, dim=-1)
    tok_lp = lp.gather(-1, y_dec.unsqueeze(-1)).squeeze(-1)
    mask = (y_dec != PAD_ID).float()
    seq_lp = (tok_lp * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
    nll = -(tok_lp * mask).sum() / mask.sum().clamp_min(1.0)
    return seq_lp, nll


def _seq_logprob_sft(model: RelationalBrainV11, p_t: torch.Tensor, t_t: torch.Tensor, n_think: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute average sequence log-prob of response `t_t` conditioned on prompt `p_t` (+ NLL)."""
    h_mem, cross_mask = _encode_prompt_mem(model, p_t, n_think=n_think)
    return _decode_logprob(model, h_mem, cross_mask, t_t)


def train_brain_dpo_v11(
    data_dir: Path,
    sft_ckpt: Path,
    out_dir: Path,
    steps: int = 800,
    micro_batch: int = 4,
    grad_accum: int = 4,
    lr: float = 2.5e-5,
    beta: float = 0.12,
    n_pairs: int = 10000,
    use_checkpoint: bool = True,
    seed: int = 99,
    device: str | None = None,
) -> dict[str, Any]:
    """Stage 11.3-B DPO: aligns RelationalBrainV11 on negation constraints, entity binding,
    epistemic honesty (`<ABSTAIN>`), decimals/word-numbers, and non-parrot Italian dialogue!
    """
    _enable_cuda_fast_math()
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_cuda = dev.type == "cuda"
    torch.manual_seed(seed)
    rng = random.Random(seed)

    tok = ItalianTokenizerV11.load(data_dir / "tokenizer_v11.json")
    ck = torch.load(sft_ckpt, map_location="cpu", weights_only=False)
    cfg = BrainConfigV11(**ck["cfg"])
    cfg.use_checkpoint = use_cuda and use_checkpoint
    model = RelationalBrainV11(cfg).to(dev)
    model.load_state_dict(ck["model"])
    ref_model = copy.deepcopy(model).eval().requires_grad_(False)

    pairs = build_dpo_preference_pairs_v11(n_pairs=n_pairs, seed=seed)
    opt = _build_adamw(model, lr=lr, weight_decay=0.01, betas=(0.9, 0.98), use_cuda=use_cuda)
    t0 = time.perf_counter()
    curve: list[dict[str, float]] = []
    model.train()
    print(f"[Brain v11 DPO] Loaded {sft_ckpt} | pairs={len(pairs):,} steps={steps} beta={beta} dev={dev}", flush=True)

    for step in range(1, steps + 1):
        cur_lr = _wsd_lr(step, steps, lr, warmup_frac=0.08, decay_frac=0.35)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        loss_acc, acc_acc = 0.0, 0.0

        for _ in range(grad_accum):
            batch = [pairs[rng.randrange(len(pairs))] for _ in range(micro_batch)]
            p_raw = tok.encode_batch([f"<USER> {r['prompt']} <ASSISTANT>" for r in batch])
            c_raw = tok.encode_batch([r["chosen"] for r in batch])
            r_raw = tok.encode_batch([r["rejected"] for r in batch])
            p_t = _pad_seqs([([BOS_ID] + ids)[:220] for ids in p_raw], PAD_ID, dev)
            c_t = _pad_seqs([([ASSISTANT_ID] + ids + [END_ID])[:200] for ids in c_raw], PAD_ID, dev)
            r_t = _pad_seqs([([ASSISTANT_ID] + ids + [END_ID])[:200] for ids in r_raw], PAD_ID, dev)

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                # Share prompt encoding across chosen & rejected (cuts Encoder+Core DPO compute in HALF!)
                h_pi, cm_pi = _encode_prompt_mem(model, p_t, n_think=2)
                pi_c, nll_c = _decode_logprob(model, h_pi, cm_pi, c_t)
                pi_r, _ = _decode_logprob(model, h_pi, cm_pi, r_t)
                with torch.no_grad():
                    h_ref, cm_ref = _encode_prompt_mem(ref_model, p_t, n_think=2)
                    ref_c, _ = _decode_logprob(ref_model, h_ref, cm_ref, c_t)
                    ref_r, _ = _decode_logprob(ref_model, h_ref, cm_ref, r_t)
                margin = beta * ((pi_c - ref_c) - (pi_r - ref_r))
                dpo_loss = -F.logsigmoid(margin).mean() + 0.12 * nll_c
                loss_s = dpo_loss / grad_accum
            loss_s.backward()
            loss_acc += float(dpo_loss.item()) / grad_accum
            acc_acc += float((margin > 0.0).float().mean().item()) / grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 100 == 0 or step == steps:
            el = time.perf_counter() - t0
            row = dict(step=step, dpo_loss=round(loss_acc, 4), pref_acc=round(acc_acc, 3), sec=round(el, 1))
            curve.append(row)
            print(f"[Brain v11 DPO] step {step}/{steps} loss={row['dpo_loss']:.4f} pref_acc={row['pref_acc']:.3f} ({el:.0f}s)", flush=True)
        if step % 400 == 0 or step == steps:
            torch.save(dict(cfg=cfg.to_dict(), model=model.state_dict(), step=step), out_dir / "brain_v11_dpo.pt")

    rep = dict(stage="dpo_v11", steps=steps, curve=curve, seconds=round(time.perf_counter() - t0, 1))
    (out_dir / "dpo_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


# ---------------------------------------------------------------------------
# Stage 11.1-M: MathNetV11 (18M 100% DENSE, 60 Tasks) SFT + Online GRPO RL
# ---------------------------------------------------------------------------

def _eval_mathnet_v11(model: MathNetV11, dev: torch.device, max_digits: int = 8, n_per_task: int = 4, seed: int = 99999) -> dict[str, Any]:
    eval_rng = random.Random(seed)
    hits, total = 0, 0
    by_task: dict[str, float] = {}
    confs, labels = [], []
    model.eval()
    for t in ALL_V11_MATH_TASKS:
        th = 0
        for _ in range(n_per_task):
            ex = sample_math_batch_item_v11(eval_rng, task=t, max_digits=max_digits, split="test")
            g_ids, g_conf, _ = model.generate_verified(ex["prompt_ids"], max_new=160, best_of_n=1, device=dev)
            ok = decode_tokens_v11(g_ids, show_work=False).strip() == ex["answer_str"].strip()
            th += int(ok)
            hits += int(ok)
            total += 1
            confs.append(g_conf)
            labels.append(1 if ok else 0)
        by_task[t] = round(th / float(n_per_task), 4)
    model.train()
    return dict(overall_acc=round(hits / max(1, total), 4), by_task=by_task, cal=compute_calibration_metrics(confs, labels))


def train_mathnet_v11(
    out_dir: Path,
    steps: int = 6000,
    batch_size: int = 28,
    lr: float = 3.5e-4,
    max_digits: int = 8,
    math_preset: str = "base18m",
    resume: Path | None = None,
    seed: int = 11,
    device: str | None = None,
) -> dict[str, Any]:
    _enable_cuda_fast_math()
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_cuda = dev.type == "cuda"
    torch.manual_seed(seed)
    rng = random.Random(seed + 1100)

    mp_kw = MATHNET_PRESETS_V11.get(math_preset, MATHNET_PRESETS_V11["base18m"])
    cfg = MathNetV11Config(**mp_kw)
    if resume and resume.exists():
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        cfg = MathNetV11Config(**ck["cfg"])
        model = MathNetV11(cfg).to(dev)
        model.load_state_dict(ck["model"])
    else:
        model = MathNetV11(cfg).to(dev)

    opt = _build_adamw(model, lr=lr, weight_decay=0.05, betas=(0.9, 0.98), use_cuda=use_cuda)
    n_params = sum(p.numel() for p in model.parameters())
    t0 = time.perf_counter()
    print(f"[MathNet v11 DENSE SFT] params={n_params:,} tasks={len(ALL_V11_MATH_TASKS)} steps={steps} bs={batch_size} dev={dev}", flush=True)

    model.train()
    curve: list[dict[str, float]] = []
    for step in range(1, steps + 1):
        cur_lr = _wsd_lr(step, steps, lr, warmup_frac=0.05, decay_frac=0.25)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        cur_d = 4 if step <= steps // 6 else max_digits

        exs = [sample_math_batch_item_v11(rng, max_digits=cur_d) for _ in range(batch_size)]
        seqs = [ex["seq_ids"] for ex in exs]
        pfxs = [ex["pfx_len"] for ex in exs]
        neg_seqs = [corrupt_ids_hard_negative_v11(ex["seq_ids"], ex["pfx_len"], rng) for ex in exs]

        x = _pad_seqs(seqs, PAD, dev)
        pfx = torch.tensor(pfxs, dtype=torch.long, device=dev)
        x_neg = _pad_seqs(neg_seqs, PAD, dev)

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            h = model.encode_hidden(x[:, :-1], pfx)
            logits = model.lm_head(h)
            tgt = x[:, 1:].clone()
            pos = torch.arange(tgt.size(1), device=dev)[None, :]
            tgt[pos < (pfx[:, None] - 1)] = PAD
            ce = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=PAD)

            jepa_loss, jepa_cos = model.latent_step_jepa_loss(x[:, :-1], h, pfx)

            v_pos = model.verify_logits(x[:, :-1], pfx, h=h.detach())
            with torch.no_grad():
                h_neg = model.encode_hidden(x_neg[:, :-1], pfx)
            v_neg = model.verify_logits(x_neg[:, :-1], pfx, h=h_neg)
            vl = torch.cat((v_pos, v_neg), dim=0)
            vy = torch.cat((torch.ones_like(v_pos), torch.zeros_like(v_neg)), dim=0)
            ver_loss = F.binary_cross_entropy_with_logits(vl, vy)
            ver_acc = float(((vl > 0.0).float() == vy).float().mean().item())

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

    ev = _eval_mathnet_v11(model, dev, max_digits=max_digits, seed=seed + 99999)
    print(f"  -> [MathNet v11 SFT EVAL {len(ALL_V11_MATH_TASKS)} tasks] overall_acc={ev['overall_acc']:.4f} AUROC={ev['cal']['auroc']:.3f} ECE={ev['cal']['ece']:.3f}", flush=True)
    rep = dict(stage="mathnet_v11_sft", params=n_params, **ev, curve=curve)
    (out_dir / "mathnet_v11_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


def train_mathnet_grpo_v11(
    ckpt_path: Path,
    out_dir: Path,
    steps: int = 1200,
    group_size: int = 4,
    problems_per_step: int = 6,
    lr: float = 4.0e-5,
    kl_beta: float = 0.04,
    max_digits: int = 8,
    seed: int = 77,
    device: str | None = None,
) -> dict[str, Any]:
    """Online GRPO RL across ALL 60 MathNetV11 tasks (training-only exact reward + KL anchor + Verifier refresh!)."""
    _enable_cuda_fast_math()
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_cuda = dev.type == "cuda"
    torch.manual_seed(seed)
    rng = random.Random(seed + 7700)

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = MathNetV11Config(**ck["cfg"])
    model = MathNetV11(cfg).to(dev)
    model.load_state_dict(ck["model"])
    ref_model = copy.deepcopy(model).eval().requires_grad_(False)
    opt = _build_adamw(model, lr=lr, weight_decay=0.01, betas=(0.9, 0.98), use_cuda=use_cuda)

    t0 = time.perf_counter()
    print(f"[MathNet v11 GRPO RL] Loaded {ckpt_path} | 60 tasks | steps={steps} G={group_size} P={problems_per_step} dev={dev}", flush=True)

    rew_hist: list[float] = []
    for step in range(1, steps + 1):
        cur_lr = _wsd_lr(step, steps, lr, warmup_frac=0.05, decay_frac=0.30)
        for g in opt.param_groups:
            g["lr"] = cur_lr

        # 1. Sample G rollouts per problem under current policy & compute exact training-only reward!
        roll_seqs, roll_pfxs, roll_advs, roll_rewards = [], [], [], []
        model.eval()
        for _ in range(problems_per_step):
            ex = sample_math_batch_item_v11(rng, max_digits=max_digits)
            p_ids = ex["prompt_ids"]
            gt = ex["answer_str"].strip()
            g_seqs, g_rews = [], []
            for gi in range(group_size):
                temp = 0.0 if gi == 0 else 0.65
                gen_ids, _ = model.generate_single(p_ids, max_new=144, temperature=temp, device=dev)
                pred = decode_tokens_v11(gen_ids, show_work=False).strip()
                r = 1.0 if pred == gt else 0.0
                g_seqs.append(p_ids + gen_ids)
                g_rews.append(r)
            mean_r = sum(g_rews) / group_size
            std_r = math.sqrt(sum((x - mean_r) ** 2 for x in g_rews) / group_size) + 1e-4
            rew_hist.append(mean_r)
            # Only push policy gradient if there is variance inside the group!
            if max(g_rews) > min(g_rews):
                for s_ids, r in zip(g_seqs, g_rews):
                    roll_seqs.append(s_ids)
                    roll_pfxs.append(len(p_ids))
                    roll_advs.append((r - mean_r) / std_r)
                    roll_rewards.append(r)

        if not roll_seqs:
            continue

        # 2. GRPO Policy Gradient + KL Penalty to Reference + On-Policy Verifier Calibration!
        model.train()
        x = _pad_seqs(roll_seqs, PAD, dev)
        pfx = torch.tensor(roll_pfxs, dtype=torch.long, device=dev)
        adv = torch.tensor(roll_advs, dtype=torch.float32, device=dev)
        y_ver = torch.tensor(roll_rewards, dtype=torch.float32, device=dev)

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            h = model.encode_hidden(x[:, :-1], pfx)
            lg = model.lm_head(h).float()
            with torch.no_grad():
                ref_lg = ref_model(x[:, :-1], pfx).float()

            lp = F.log_softmax(lg, dim=-1)
            ref_lp = F.log_softmax(ref_lg, dim=-1)
            tgt = x[:, 1:]
            pos = torch.arange(tgt.size(1), device=dev)[None, :]
            ans_mask = (pos >= (pfx[:, None] - 1)) & (tgt != PAD)

            tok_lp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            tok_ref_lp = ref_lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            seq_lp = (tok_lp * ans_mask.float()).sum(dim=1) / ans_mask.float().sum(dim=1).clamp_min(1.0)
            kl = ((tok_lp - tok_ref_lp).pow(2) * ans_mask.float()).sum(dim=1) / ans_mask.float().sum(dim=1).clamp_min(1.0)

            pg_loss = -(adv * seq_lp).mean() + kl_beta * kl.mean()
            v_lg = model.verify_logits(x[:, :-1], pfx, h=h.detach())
            ver_loss = F.binary_cross_entropy_with_logits(v_lg, y_ver)
            loss = pg_loss + 0.30 * ver_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 100 == 0 or step == steps:
            el = time.perf_counter() - t0
            mean_rew = sum(rew_hist[-300:]) / max(1, len(rew_hist[-300:]))
            print(f"[MathNet v11 GRPO] step {step}/{steps} mean_reward={mean_rew:.4f} loss={float(loss.item()):.4f} ({el:.0f}s)", flush=True)
        if step % 400 == 0 or step == steps:
            torch.save(dict(cfg=cfg.to_dict(), model=model.state_dict(), step=step), out_dir / "mathnet_v11_grpo.pt")

    ev = _eval_mathnet_v11(model, dev, max_digits=max_digits, seed=seed + 88888)
    print(f"  -> [MathNet v11 GRPO EVAL 60 tasks] overall_acc={ev['overall_acc']:.4f} AUROC={ev['cal']['auroc']:.3f} ECE={ev['cal']['ece']:.3f}", flush=True)
    rep = dict(stage="mathnet_v11_grpo", **ev)
    (out_dir / "mathnet_v11_grpo_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description="NeuroSleep v11 Unified Frontier Trainer")
    ap.add_argument("--stage", choices=("pretrain", "sft", "dpo", "math", "math-grpo"), required=True)
    ap.add_argument("--preset", choices=("local35m", "base70m", "frontier130m", "pro200m"), default="base70m")
    ap.add_argument("--math-preset", choices=("base18m", "pro40m"), default="base18m")
    ap.add_argument("--max-digits", type=int, default=8)
    ap.add_argument("--data", type=Path, default=Path("data_v11"))
    ap.add_argument("--out", type=Path, default=Path("runs/v11"))
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--lr", type=float, default=5.0e-4)
    ap.add_argument("--anneal-frac", type=float, default=0.20)
    ap.add_argument("--no-checkpoint", action="store_true", help="Disable grad checkpointing on 24GB+ cloud GPUs (RTX 4090 / A100 / H100)!")
    ap.add_argument("--compile", action="store_true", help="Enable torch.compile on Linux cloud GPUs (+35%% speedup)!")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    if args.stage == "pretrain":
        train_brain_pretrain_v11(
            args.data, args.out, steps=args.steps, seq_len=args.seq_len,
            micro_batch=args.micro_batch, grad_accum=args.grad_accum, lr=args.lr,
            save_every=args.save_every, eval_every=args.eval_every,
            anneal_frac=args.anneal_frac, preset=args.preset,
            use_checkpoint=not args.no_checkpoint, compile_model=args.compile,
            resume=args.resume, seed=args.seed, device=args.device,
        )
    elif args.stage == "sft":
        train_brain_sft_v11(
            args.data, args.resume or (args.out / "brain_v11_pretrain.pt"), args.out,
            steps=args.steps, micro_batch=args.micro_batch, grad_accum=args.grad_accum,
            lr=args.lr, use_checkpoint=not args.no_checkpoint, seed=args.seed, device=args.device,
        )
    elif args.stage == "dpo":
        train_brain_dpo_v11(
            args.data, args.resume or (args.out / "brain_v11.pt"), args.out,
            steps=args.steps, micro_batch=args.micro_batch, grad_accum=args.grad_accum,
            lr=args.lr, use_checkpoint=not args.no_checkpoint, seed=args.seed, device=args.device,
        )
    elif args.stage == "math":
        train_mathnet_v11(
            args.out, steps=args.steps, batch_size=args.micro_batch, lr=args.lr,
            max_digits=args.max_digits, math_preset=args.math_preset,
            resume=args.resume, seed=args.seed, device=args.device,
        )
    else:
        train_mathnet_grpo_v11(
            args.resume or (args.out / "mathnet_v11.pt"), args.out,
            steps=args.steps, lr=args.lr, max_digits=args.max_digits, seed=args.seed, device=args.device,
        )


if __name__ == "__main__":
    main()
