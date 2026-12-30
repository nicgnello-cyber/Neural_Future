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


def _zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Quintic Newton-Schulz orthogonalization (Keller Jordan / Moonlight Muon)."""
    assert g.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    use_bf16 = g.is_cuda
    x = g.bfloat16() if use_bf16 else g.float()
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        aa = x @ x.T
        bb = b * aa + c * (aa @ aa)
        x = a * x + bb @ x
    if transposed:
        x = x.T
    return x.to(g.dtype)


class MuonV12(torch.optim.Optimizer):
    """Pure-PyTorch Muon optimizer for 2D hidden weight matrices with Moonlight RMS-matched scaling."""

    def __init__(self, params, lr: float = 3e-3, momentum: float = 0.95, nesterov: bool = True, weight_decay: float = 0.05, ns_steps: int = 5):
        defaults = dict(lr=lr, base_lr=lr, momentum=momentum, nesterov=nesterov, weight_decay=weight_decay, ns_steps=ns_steps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            mom = group["momentum"]
            nesterov = group["nesterov"]
            wd = group["weight_decay"]
            ns_steps = group["ns_steps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(mom).add_(g)
                upd = g.add(buf, alpha=mom) if nesterov else buf
                ortho = _zeropower_via_newtonschulz5(upd, steps=ns_steps)
                # Moonlight RMS-matched scaling: keeps update RMS comparable to AdamW across all matrix shapes!
                rms_scale = 0.2 * math.sqrt(max(p.size(0), p.size(1)))
                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(ortho, alpha=-lr * rms_scale)
        return loss


class HybridMuonAdamWV12:
    """Routes 2D hidden matrices to Muon (`~25-35%` faster convergence!) and embeddings/heads/norms to AdamW."""

    def __init__(
        self,
        model: torch.nn.Module,
        lr: float,
        weight_decay: float,
        betas: tuple[float, float],
        use_cuda: bool,
        use_muon: bool = True,
        muon_lr_mult: float = 10.0,
    ):
        self.use_muon = use_muon
        muon_params: list[torch.nn.Parameter] = []
        adam_decay: list[torch.nn.Parameter] = []
        adam_no_decay: list[torch.nn.Parameter] = []

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            low = name.lower()
            is_no_decay = (p.ndim < 2 or "norm" in low or "bias" in low or "emb" in low)
            is_head_or_emb = ("emb" in low or "lm_head" in low or "copy_" in low or "epistemic" in low or "verifier" in low or "router" in low)
            if use_muon and p.ndim == 2 and (not is_no_decay) and (not is_head_or_emb) and min(p.shape) >= 8:
                muon_params.append(p)
            elif is_no_decay:
                adam_no_decay.append(p)
            else:
                adam_decay.append(p)

        self.muon: MuonV12 | None = None
        if muon_params:
            self.muon = MuonV12(muon_params, lr=lr * muon_lr_mult, weight_decay=weight_decay)

        adam_groups = []
        if adam_decay:
            adam_groups.append({"params": adam_decay, "weight_decay": weight_decay, "base_lr": lr})
        if adam_no_decay:
            adam_groups.append({"params": adam_no_decay, "weight_decay": 0.0, "base_lr": lr})

        self.adamw: torch.optim.AdamW | None = None
        if adam_groups:
            if use_cuda:
                try:
                    self.adamw = torch.optim.AdamW(adam_groups, lr=lr, betas=betas, fused=True)
                except Exception:
                    self.adamw = torch.optim.AdamW(adam_groups, lr=lr, betas=betas)
            else:
                self.adamw = torch.optim.AdamW(adam_groups, lr=lr, betas=betas)

        self.muon_param_count = sum(p.numel() for p in muon_params)
        self.adamw_param_count = sum(p.numel() for p in adam_decay) + sum(p.numel() for p in adam_no_decay)

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self.muon is not None:
            self.muon.zero_grad(set_to_none=set_to_none)
        if self.adamw is not None:
            self.adamw.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        if self.muon is not None:
            self.muon.step()
        if self.adamw is not None:
            self.adamw.step()

    def set_lr_scale(self, scale: float) -> None:
        if self.muon is not None:
            for g in self.muon.param_groups:
                g["lr"] = g["base_lr"] * scale
        if self.adamw is not None:
            for g in self.adamw.param_groups:
                g["lr"] = g["base_lr"] * scale

    def state_dict(self) -> dict[str, Any]:
        return {
            "use_muon": self.use_muon,
            "muon": self.muon.state_dict() if self.muon is not None else None,
            "adamw": self.adamw.state_dict() if self.adamw is not None else None,
        }

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        if self.muon is not None and sd.get("muon") is not None:
            self.muon.load_state_dict(sd["muon"])
        if self.adamw is not None and sd.get("adamw") is not None:
            self.adamw.load_state_dict(sd["adamw"])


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
    optimizer_name: str = "muon",
    eval_every: int = 500,
    use_checkpoint: bool = True,
    resume: Path | None = None,
    cfg_override: BrainConfigV12 | None = None,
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
    val_p = data_dir / "pretrain_val.bin"
    val_mm = np.memmap(val_p, dtype=np.uint16, mode="r") if val_p.exists() and val_p.stat().st_size > seq_len * 4 else None

    if cfg_override is not None:
        cfg = cfg_override
    else:
        kw = BRAIN_PRESETS_V12.get(preset, BRAIN_PRESETS_V12["local45m"])
        cfg = BrainConfigV12(vocab_size=tok.vocab_size, max_seq_len=max(seq_len + 64, 512), use_checkpoint=(use_cuda and use_checkpoint), **kw)
    model = RelationalBrainV12(cfg).to(dev)
    ema = model.make_ema_encoder().to(dev)
    opt = HybridMuonAdamWV12(model, lr=lr, weight_decay=0.10, betas=(0.9, 0.95), use_cuda=use_cuda, use_muon=(optimizer_name == "muon"))

    start_step = 1
    curve: list[dict[str, float]] = []
    best_val_ppl = float("inf")
    if resume and resume.exists():
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        if "ema_enc" in ck:
            ema.load_state_dict(ck["ema_enc"])
        if "opt" in ck and isinstance(ck["opt"], dict) and ck["opt"].get("use_muon") == opt.use_muon:
            try:
                opt.load_state_dict(ck["opt"])
            except Exception as e:
                print(f"  [WARN] Could not restore optimizer state on resume: {e}", flush=True)
        if ck.get("stage") == "pretrain_v12_dual" and int(ck.get("step", 0)) < steps:
            start_step = int(ck["step"]) + 1
            curve = list(ck.get("curve", []))
            best_val_ppl = float(ck.get("best_val_ppl", float("inf")))
            print(f"[Pretrain v12] Resuming from step {start_step}/{steps} (best_val_ppl={best_val_ppl:.2f})", flush=True)

    def _sample_batch(mm: np.memmap, batch_rng: random.Random | None = None) -> torch.Tensor:
        r = batch_rng or rng
        hi = len(mm) - (seq_len + 2)
        starts = [r.randint(0, max(0, hi)) for _ in range(micro_batch)]
        batch = np.stack([mm[s : s + seq_len + 1].astype(np.int64) for s in starts], axis=0)
        try:
            t = torch.from_numpy(batch)
        except RuntimeError:
            t = torch.tensor(batch.tolist(), dtype=torch.long)
        return t.to(dev, non_blocking=True)

    @torch.no_grad()
    def _eval_val() -> float | None:
        if val_mm is None:
            return None
        model.eval()
        vrng = random.Random(99912)
        n_batches = min(8, max(2, len(val_mm) // max(1, micro_batch * seq_len)))
        tot_lm = 0.0
        for _ in range(n_batches):
            xb = _sample_batch(val_mm, batch_rng=vrng)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                _, mv = model.forward_pretrain(xb, ema_enc=ema, split_mode=False, compute_erank=False)
            tot_lm += float(mv["lm"])
        model.train()
        return math.exp(min(20.0, tot_lm / max(1, n_batches)))

    t0 = time.perf_counter()
    decay_start = int(steps * 0.80)
    log_every = max(1, min(100, steps))
    ckpt_every = max(1, min(500, steps))
    val_cadence = max(1, min(eval_every, steps))
    toks_per_step = micro_batch * grad_accum * seq_len
    model.train()

    for step in range(start_step, steps + 1):
        lr_scale = _wsd_lr(step, steps, 1.0)
        opt.set_lr_scale(lr_scale)
        in_anneal = (step > decay_start) and (anneal_mm is not None)
        src_mm = anneal_mm if in_anneal else train_mm
        opt.zero_grad(set_to_none=True)
        lm_acc, jepa_acc, erank_last = 0.0, 0.0, 0.0
        want_erank = (step % log_every == 0 or step == steps)
        for ga in range(grad_accum):
            xb = _sample_batch(src_mm)
            use_split = (rng.random() < split_prob)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                loss, m = model.forward_pretrain(xb, ema_enc=ema, split_mode=use_split, compute_erank=(ga == 0 and want_erank))
                loss = loss / grad_accum
            loss.backward()
            lm_acc += m["lm"] / grad_accum
            jepa_acc += m.get("jepa", 0.0) / grad_accum
            if ga == 0 and "concept_erank" in m:
                erank_last = float(m["concept_erank"])
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        RelationalBrainV12.update_ema_encoder(ema, model.encoder, decay=0.996)

        val_ppl: float | None = None
        if step % val_cadence == 0 or step == steps:
            val_ppl = _eval_val()
            if val_ppl is not None and val_ppl < best_val_ppl:
                best_val_ppl = val_ppl
                torch.save(
                    dict(
                        stage="pretrain_v12_dual",
                        cfg=cfg.to_dict(),
                        model=model.state_dict(),
                        ema_enc=ema.state_dict(),
                        step=step,
                        best_val_ppl=round(best_val_ppl, 3),
                    ),
                    out_dir / "brain_v12_pretrain_best.pt",
                )

        if step % log_every == 0 or step == steps:
            elapsed = max(0.1, time.perf_counter() - t0)
            tok_s = ((step - start_step + 1) * toks_per_step) / elapsed
            rec: dict[str, float] = dict(
                step=step,
                lm=round(lm_acc, 4),
                ppl=round(math.exp(min(20.0, lm_acc)), 2),
                jepa=round(jepa_acc, 4),
                erank=round(erank_last, 2),
                tok_s=round(tok_s, 0),
                sec=round(elapsed, 1),
            )
            if val_ppl is not None:
                rec["val_ppl"] = round(val_ppl, 2)
            curve.append(rec)
            vp_str = f" val_ppl={val_ppl:.2f}" if val_ppl is not None else ""
            print(
                f"  [Pretrain v12] step {step}/{steps} ({'ANNEAL' if in_anneal else 'MAIN'}) "
                f"lm={lm_acc:.4f} ppl={rec['ppl']:.2f}{vp_str} jepa={jepa_acc:.3f} erank={erank_last:.1f} tok/s={tok_s:,.0f}",
                flush=True,
            )

        if step % ckpt_every == 0 or step == steps:
            torch.save(
                dict(
                    stage="pretrain_v12_dual",
                    cfg=cfg.to_dict(),
                    model=model.state_dict(),
                    ema_enc=ema.state_dict(),
                    opt=opt.state_dict(),
                    step=step,
                    best_val_ppl=(round(best_val_ppl, 3) if best_val_ppl < float("inf") else None),
                    curve=curve[-100:],
                ),
                out_dir / "brain_v12_pretrain.pt",
            )

    rep = dict(
        stage="pretrain_v12_dual",
        optimizer=optimizer_name,
        muon_params=opt.muon_param_count,
        adamw_params=opt.adamw_param_count,
        params=sum(p.numel() for p in model.parameters()),
        steps=steps,
        resumed_from=(start_step - 1 if start_step > 1 else 0),
        best_val_ppl=(round(best_val_ppl, 3) if best_val_ppl < float("inf") else None),
        curve=curve,
    )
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
    optimizer_name: str = "muon",
    resume: Path | None = None,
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
    opt = HybridMuonAdamWV12(model, lr=lr, weight_decay=0.05, betas=(0.9, 0.98), use_cuda=use_cuda, use_muon=(optimizer_name == "muon"))

    start_step = 1
    curve: list[dict[str, float]] = []
    if resume and resume.exists():
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        if "opt" in ck and isinstance(ck["opt"], dict) and ck["opt"].get("use_muon") == opt.use_muon:
            try:
                opt.load_state_dict(ck["opt"])
            except Exception as e:
                print(f"  [WARN] Could not restore MathNet optimizer state: {e}", flush=True)
        if ck.get("stage") == "mathnet_v12_sft" and int(ck.get("step", 0)) < steps:
            start_step = int(ck["step"]) + 1
            curve = list(ck.get("curve", []))

    t0 = time.perf_counter()
    model.train()

    for step in range(start_step, steps + 1):
        opt.set_lr_scale(_wsd_lr(step, steps, 1.0))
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
            torch.save(dict(stage="mathnet_v12_sft", cfg=cfg.to_dict(), model=model.state_dict(), opt=opt.state_dict(), step=step, curve=curve[-100:]), out_dir / "mathnet_v12.pt")

    rep = dict(stage="mathnet_v12_sft", optimizer=optimizer_name, params=sum(p.numel() for p in model.parameters()), steps=steps, curve=curve)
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
    ap.add_argument("--optimizer", choices=("muon", "adamw"), default="muon")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--no-checkpoint", action="store_true")
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    if args.stage == "pretrain":
        train_brain_pretrain_v12(args.data, args.out, steps=args.steps, seq_len=args.seq_len, micro_batch=args.micro_batch, grad_accum=args.grad_accum, lr=args.lr, preset=args.preset, optimizer_name=args.optimizer, eval_every=args.eval_every, use_checkpoint=not args.no_checkpoint, resume=args.resume, device=args.device)
    elif args.stage == "math":
        train_mathnet_v12(args.out, steps=args.steps, batch_size=args.micro_batch, lr=args.lr, math_preset=args.math_preset, optimizer_name=args.optimizer, resume=args.resume, device=args.device)
    elif args.stage == "sft":
        train_brain_sft_v12(args.data, args.resume or (args.out / "brain_v12_pretrain.pt"), args.out, steps=args.steps, micro_batch=args.micro_batch, grad_accum=args.grad_accum, lr=args.lr, use_checkpoint=not args.no_checkpoint, device=args.device)
    elif args.stage == "joint-callosum":
        train_joint_callosum_v12(args.data, args.resume or (args.out / "brain_v12.pt"), args.math_ckpt or (args.out / "mathnet_v12.pt"), args.out, steps=args.steps, batch_size=args.micro_batch, lr=args.lr, device=args.device)
    else:
        train_brain_dpo_v12(args.data, args.resume or (args.out / "brain_v12_callosum.pt"), args.out, steps=args.steps, micro_batch=args.micro_batch, grad_accum=args.grad_accum, lr=args.lr, device=args.device)


if __name__ == "__main__":
    main()
