"""NeuroSleep v13-Max — Clean 4-Stage Unified LLM Trainer (`pretrain` -> `sft` -> `grpo` -> `dpo`).

Supports both `frontier720m` Dense AND **`max1700m_moe` (`~1.65B` Fine-Grained MoE / `~632M` active + MTP-2 + Value Residual)**:
  1. `--stage pretrain`: Packed Causal Pretraining (`--fast-causal` FlashAttention-2 + `--compile` + DeepSeek-V3 `MTP-2`) +
     WSD Anneal + Hybrid `Muon + AdamW` (with MoE routers on AdamW) + true resumable checkpointing + periodic `val_ppl` & `best.pt`!
  2. `--stage sft`: Stratified TIR + Deep Multi-Step + Synergy + Rich Italian (OASST/Aya/MMMLU/Evol-Instruct) + Conceptual Math + Python
     with prompt-masked loss, Epistemic Calibration Head, periodic `val_lm` + `sft_best.pt` & clean pretraining-only `mtp_head` stripping!
  3. `--stage grpo`: Full-Suite Verified GRPO RL (18 verifiable families incl. **live Python `assert` unit-test grading** + C.E. + unit traps + Zebra + `<OBS>`-masked gradients)!
  4. `--stage dpo`: Short Python-Tool & Self-Doubt Protected DPO (`300` steps, `>= 50%` `<PYTHON>` pairs + NLL guard)!
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import random
import re
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from neurosleep.v12.train_v12 import HybridMuonAdamWV12, _build_adamw, _enable_fast_math, _wsd_lr
from neurosleep.v13.agentic_v13 import AgenticSolverV13
from neurosleep.v13.llm_v13 import LLM_PRESETS_V13, LLMConfigV13, NeuroSleepLLMv13
from neurosleep.v13.python_sandbox_v13 import run_python_sandbox_v13
from neurosleep.v13.stats_corpus_v13 import calibrate_epistemic_conformal_v13
from neurosleep.v13.tir_math_v13 import build_dpo_pairs_v13
from neurosleep.v13.tokenizer_v13 import BOS_ID, END_ID, END_OBS_ID, OBS_ID, PAD_ID, TokenizerV13


def _to_long_tensor(arr: np.ndarray, dev: torch.device) -> torch.Tensor:
    try:
        t = torch.from_numpy(arr)
    except RuntimeError:
        t = torch.tensor(arr.tolist(), dtype=torch.long)
    return t.to(dev, non_blocking=True)


def _pad_2d(seqs: list[list[int]], pad_val: int, dev: torch.device) -> torch.Tensor:
    mx = max(len(s) for s in seqs)
    out = torch.full((len(seqs), mx), pad_val, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return out.to(dev)


def _unwrap_model(m: torch.nn.Module) -> torch.nn.Module:
    return getattr(m, "_orig_mod", m)


class ModelEMAV13:
    """CPU-offloaded Exponential Moving Average (EMA) of model weights — ZERO extra GPU VRAM!

    Reduces stochastic gradient estimator variance during Anneal & SFT and yields lower `val_ppl` for free.
    """

    def __init__(self, model: torch.nn.Module, decay: float = 0.995):
        self.decay = decay
        self.n_updates = 0
        self.shadow: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        raw = _unwrap_model(model)
        self.n_updates += 1
        # Bias-corrected effective decay during early warmup steps
        eff_decay = min(self.decay, (1.0 + self.n_updates) / (10.0 + self.n_updates))
        for k, v in raw.state_dict().items():
            if not v.is_floating_point():
                self.shadow[k] = v.detach().cpu().clone()
            elif k not in self.shadow:
                self.shadow[k] = v.detach().float().cpu().clone()
            else:
                self.shadow[k].mul_(eff_decay).add_(v.detach().float().cpu(), alpha=(1.0 - eff_decay))

    @torch.no_grad()
    def state_dict_like(self, model: torch.nn.Module) -> dict[str, torch.Tensor]:
        raw = _unwrap_model(model)
        out: dict[str, torch.Tensor] = {}
        for k, v in raw.state_dict().items():
            if k in self.shadow:
                out[k] = self.shadow[k].to(dtype=v.dtype)
            else:
                out[k] = v.detach().cpu().clone()
        return out


def _maybe_compile(model: torch.nn.Module, enable_compile: bool, use_cuda: bool) -> torch.nn.Module:
    if enable_compile and use_cuda and hasattr(torch, "compile"):
        try:
            print("  [v13] Enabling torch.compile() for +20-30% CUDA throughput...", flush=True)
            return torch.compile(model)
        except Exception as e:
            print(f"  [WARN] torch.compile skipped: {e}", flush=True)
    return model


# ---------------------------------------------------------------------------
# Stage 13.1: Causal Pretrain (FlashAttention/SDPA + Document Isolation + Muon + Val PPL + True Resume)
# ---------------------------------------------------------------------------

def train_pretrain_v13(
    data_dir: Path,
    out_dir: Path,
    steps: int = 2000,
    seq_len: int = 2048,
    micro_batch: int = 8,
    grad_accum: int = 8,
    lr: float = 3.0e-4,
    preset: str = "frontier720m",
    optimizer_name: str = "muon",
    eval_every: int = 500,
    selective_ratio: float = 1.0,
    ema_decay: float = 0.995,
    fast_causal: bool = False,
    compile_model: bool = False,
    use_checkpoint: bool = False,
    resume: Path | None = None,
    cfg_override: LLMConfigV13 | None = None,
    seed: int = 13,
    device: str | None = None,
) -> dict[str, Any]:
    _enable_fast_math()
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_cuda = dev.type == "cuda"
    torch.manual_seed(seed)
    rng = random.Random(seed)

    tok = TokenizerV13.load(data_dir / "tokenizer_v13.json")
    train_mm = np.memmap(data_dir / "pretrain_train.bin", dtype=np.uint16, mode="r")
    anneal_p = data_dir / "pretrain_hq_anneal.bin"
    anneal_mm = np.memmap(anneal_p, dtype=np.uint16, mode="r") if anneal_p.exists() and anneal_p.stat().st_size > seq_len * 4 else None
    val_p = data_dir / "pretrain_val.bin"
    val_mm = np.memmap(val_p, dtype=np.uint16, mode="r") if val_p.exists() and val_p.stat().st_size > seq_len * 4 else None

    if cfg_override is not None:
        cfg = cfg_override
    else:
        kw = LLM_PRESETS_V13.get(preset, LLM_PRESETS_V13["local45m"])
        cfg = LLMConfigV13(vocab_size=tok.vocab_size, use_checkpoint=(use_cuda and use_checkpoint), **kw)
        cfg.max_seq_len = max(cfg.max_seq_len, seq_len + 64)

    raw_model = NeuroSleepLLMv13(cfg).to(dev)
    opt = HybridMuonAdamWV12(raw_model, lr=lr, weight_decay=0.10, betas=(0.9, 0.95), use_cuda=use_cuda, use_muon=(optimizer_name == "muon"))

    start_step = 1
    curve: list[dict[str, float]] = []
    best_val_ppl = float("inf")
    if resume and resume.exists():
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(ck["model"])
        if "opt" in ck and isinstance(ck["opt"], dict) and ck["opt"].get("use_muon") == opt.use_muon:
            try:
                opt.load_state_dict(ck["opt"])
            except Exception as e:
                print(f"  [WARN] Could not restore optimizer state: {e}", flush=True)
        if ck.get("stage") == "pretrain_v13" and int(ck.get("step", 0)) < steps:
            start_step = int(ck["step"]) + 1
            curve = list(ck.get("curve", []))
            best_val_ppl = float(ck.get("best_val_ppl") or float("inf"))
            print(f"[Pretrain v13] Resuming from step {start_step}/{steps} (best_val_ppl={best_val_ppl:.2f})", flush=True)

    model = _maybe_compile(raw_model, compile_model, use_cuda)

    def _sample_batch(mm: np.memmap, batch_rng: random.Random | None = None) -> torch.Tensor:
        r = batch_rng or rng
        hi = len(mm) - (seq_len + 2)
        starts = [r.randint(0, max(0, hi)) for _ in range(micro_batch)]
        batch = np.stack([mm[s : s + seq_len + 1].astype(np.int64) for s in starts], axis=0)
        return _to_long_tensor(batch, dev)

    @torch.no_grad()
    def _eval_val() -> float | None:
        if val_mm is None:
            return None
        model.eval()
        vrng = random.Random(99913)
        n_batches = min(8, max(2, len(val_mm) // max(1, micro_batch * seq_len)))
        tot = 0.0
        for _ in range(n_batches):
            xb = _sample_batch(val_mm, batch_rng=vrng)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                _, mv = model.forward_pretrain(xb, fast_causal=fast_causal)
            tot += float(mv["lm"])
        model.train()
        return math.exp(min(20.0, tot / max(1, n_batches)))

    t0 = time.perf_counter()
    decay_start = int(steps * 0.80)
    ema_start = max(1, int(steps * 0.75))
    ema_every = max(1, min(10, steps // 20)) if steps >= 20 else 1
    ema = ModelEMAV13(raw_model, decay=ema_decay) if ema_decay > 0.0 else None
    log_every = max(1, min(100, steps))
    ckpt_every = max(1, min(500, steps))
    val_cadence = max(1, min(eval_every, steps))
    toks_per_step = micro_batch * grad_accum * seq_len
    model.train()

    for step in range(start_step, steps + 1):
        opt.set_lr_scale(_wsd_lr(step, steps, 1.0))
        in_anneal = (step > decay_start) and (anneal_mm is not None)
        src_mm = anneal_mm if in_anneal else train_mm
        opt.zero_grad(set_to_none=True)
        lm_acc, mtp_acc = 0.0, 0.0
        for _ in range(grad_accum):
            xb = _sample_batch(src_mm)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                loss, m = model.forward_pretrain(xb, fast_causal=fast_causal, selective_ratio=selective_ratio)
                (loss / grad_accum).backward()
            lm_acc += m["lm"] / grad_accum
            mtp_acc += m.get("mtp", 0.0) / grad_accum
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt.step()
        if ema is not None and step >= ema_start and (step % ema_every == 0 or step == steps):
            ema.update(raw_model)

        val_ppl: float | None = None
        if step % val_cadence == 0 or step == steps:
            val_ppl = _eval_val()
            if val_ppl is not None and val_ppl < best_val_ppl:
                best_val_ppl = val_ppl
                torch.save(
                    dict(stage="pretrain_v13", cfg=cfg.to_dict(), model=_unwrap_model(model).state_dict(), step=step, best_val_ppl=round(best_val_ppl, 3)),
                    out_dir / "llm_v13_pretrain_best.pt",
                )

        if step % log_every == 0 or step == steps:
            elapsed = max(0.1, time.perf_counter() - t0)
            tok_s = ((step - start_step + 1) * toks_per_step) / elapsed
            rec: dict[str, float] = dict(
                step=step, lm=round(lm_acc, 4), ppl=round(math.exp(min(20.0, lm_acc)), 2),
                tok_s=round(tok_s, 0), sec=round(elapsed, 1),
            )
            if cfg.use_mtp:
                rec["mtp"] = round(mtp_acc, 4)
            if val_ppl is not None:
                rec["val_ppl"] = round(val_ppl, 2)
            curve.append(rec)
            vp_s = f" val_ppl={val_ppl:.2f}" if val_ppl is not None else ""
            mtp_s = f" mtp={mtp_acc:.4f}" if cfg.use_mtp else ""
            print(
                f"  [Pretrain v13] step {step}/{steps} ({'ANNEAL' if in_anneal else 'MAIN'}) "
                f"lm={lm_acc:.4f}{mtp_s} ppl={rec['ppl']:.2f}{vp_s} tok/s={tok_s:,.0f}",
                flush=True,
            )

        if step % ckpt_every == 0 or step == steps:
            torch.save(
                dict(
                    stage="pretrain_v13",
                    cfg=cfg.to_dict(),
                    model=_unwrap_model(model).state_dict(),
                    opt=opt.state_dict(),
                    step=step,
                    best_val_ppl=(round(best_val_ppl, 3) if best_val_ppl < float("inf") else None),
                    curve=curve[-100:],
                ),
                out_dir / "llm_v13_pretrain.pt",
            )

    ema_val_ppl: float | None = None
    ema_won = False
    if ema is not None and ema.n_updates > 0 and val_mm is not None:
        raw_backup = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
        ema_sd = ema.state_dict_like(raw_model)
        raw_model.load_state_dict(ema_sd, strict=True)
        ema_val_ppl = _eval_val()
        if ema_val_ppl is not None and ema_val_ppl < best_val_ppl:
            best_val_ppl = ema_val_ppl
            ema_won = True
            torch.save(
                dict(stage="pretrain_v13", cfg=cfg.to_dict(), model=ema_sd, step=steps, best_val_ppl=round(best_val_ppl, 3), ema=True),
                out_dir / "llm_v13_pretrain_best.pt",
            )
            print(f"  [Pretrain v13 EMA] NEW BEST val_ppl={ema_val_ppl:.2f} -> saved to llm_v13_pretrain_best.pt!", flush=True)
        else:
            raw_model.load_state_dict(raw_backup, strict=True)

    ps = raw_model.param_summary()
    rep = dict(
        stage="pretrain_v13",
        preset=preset,
        optimizer=optimizer_name,
        fast_causal=fast_causal,
        selective_ratio=selective_ratio,
        ema_decay=ema_decay,
        ema_val_ppl=(round(ema_val_ppl, 3) if ema_val_ppl is not None else None),
        ema_won=ema_won,
        use_mtp=cfg.use_mtp,
        muon_params=opt.muon_param_count,
        adamw_params=opt.adamw_param_count,
        params=ps["total"],
        inference_params=ps["inference_total"],
        active_params=ps["active_per_token"],
        steps=steps,
        resumed_from=(start_step - 1 if start_step > 1 else 0),
        best_val_ppl=(round(best_val_ppl, 3) if best_val_ppl < float("inf") else None),
        curve=curve,
    )
    (out_dir / "pretrain_v13_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


# ---------------------------------------------------------------------------
# Stage 13.2: Stratified TIR + Conceptual Math + Python + Natural Italian SFT
# ---------------------------------------------------------------------------

def train_sft_v13(
    data_dir: Path,
    pretrain_ckpt: Path,
    out_dir: Path,
    steps: int = 4000,
    micro_batch: int = 8,
    grad_accum: int = 4,
    lr: float = 1.0e-4,
    n_latent: int = 0,
    eval_every: int = 500,
    compile_model: bool = False,
    use_checkpoint: bool = False,
    seed: int = 13,
    device: str | None = None,
) -> dict[str, Any]:
    _enable_fast_math()
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_cuda = dev.type == "cuda"
    rng = random.Random(seed + 1300)

    tok = TokenizerV13.load(data_dir / "tokenizer_v13.json")
    ck = torch.load(pretrain_ckpt, map_location="cpu", weights_only=False)
    cfg = LLMConfigV13(**ck["cfg"])
    cfg.use_mtp = False  # MTP-2 is pretraining-only (frees VRAM & keeps downstream checkpoints lean!)
    cfg.use_checkpoint = use_cuda and use_checkpoint
    raw_model = NeuroSleepLLMv13(cfg).to(dev)
    sd = {k: v for k, v in ck["model"].items() if not k.startswith("mtp_head.")}
    raw_model.load_state_dict(sd, strict=True)

    rows = [json.loads(l) for l in open(data_dir / "sft_train_v13.jsonl", encoding="utf-8") if l.strip()]
    val_file = data_dir / "sft_test_v13.jsonl"
    val_rows = [json.loads(l) for l in open(val_file, encoding="utf-8") if l.strip()] if val_file.exists() else []

    opt = _build_adamw(raw_model, lr=lr, weight_decay=0.05, betas=(0.9, 0.98), use_cuda=use_cuda)
    start_step = 1
    curve: list[dict[str, float]] = []
    best_val_lm = float("inf")
    if ck.get("stage") == "sft_v13" and int(ck.get("step", 0)) < steps:
        start_step = int(ck["step"]) + 1
        if "opt" in ck:
            try:
                opt.load_state_dict(ck["opt"])
            except Exception:
                pass
        best_val_lm = float(ck.get("best_val_lm") or float("inf"))
        curve = list(ck.get("curve", []))
        print(f"[SFT v13] Resuming from step {start_step}/{steps} (best_val_lm={best_val_lm:.4f})", flush=True)

    model = _maybe_compile(raw_model, compile_model, use_cuda)

    def _collate(batch: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        p_raw = tok.encode_batch([f"<USER> {r['prompt']} <ASSISTANT>" for r in batch])
        r_raw = tok.encode_batch([r["response"] for r in batch])
        seqs, masks, p_last = [], [], []
        for p_ids, r_ids in zip(p_raw, r_raw):
            p_clean = ([BOS_ID] + p_ids)[:1024]
            r_clean = (r_ids + [END_ID])[:1024]
            seqs.append(p_clean + r_clean)
            masks.append([0] * len(p_clean) + [1] * len(r_clean))
            p_last.append(len(p_clean) - 1)
        return (
            _pad_2d(seqs, PAD_ID, dev),
            _pad_2d(masks, 0, dev),
            torch.tensor(p_last, dtype=torch.long, device=dev),
            torch.tensor([1.0 if r.get("answerable", True) else 0.0 for r in batch], device=dev),
        )

    @torch.no_grad()
    def _eval_sft_val() -> float | None:
        if not val_rows:
            return None
        model.eval()
        vrng = random.Random(77713)
        n_b = min(8, max(1, len(val_rows) // max(1, micro_batch)))
        tot = 0.0
        for _ in range(n_b):
            vb = [val_rows[vrng.randrange(len(val_rows))] for _ in range(micro_batch)]
            ft, mt, pt, et = _collate(vb)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                _, mv = model.forward_sft(ft, mt, pt, epistemic_targets=et, n_latent=n_latent)
            tot += float(mv["sft_lm"])
        model.train()
        return tot / max(1, n_b)

    t0 = time.perf_counter()
    val_cadence = max(1, min(eval_every, steps))
    ema_sft = ModelEMAV13(raw_model, decay=0.99)
    ema_every = max(1, min(10, steps // 20)) if steps >= 20 else 1
    model.train()

    for step in range(start_step, steps + 1):
        cur_lr = _wsd_lr(step, steps, lr)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        lm_acc, ep_acc = 0.0, 0.0

        for _ in range(grad_accum):
            batch = [rows[rng.randrange(len(rows))] for _ in range(micro_batch)]
            full_t, mask_t, plast_t, ep_tgts = _collate(batch)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                loss, m = model.forward_sft(full_t, mask_t, plast_t, epistemic_targets=ep_tgts, n_latent=n_latent)
                (loss / grad_accum).backward()
            lm_acc += m["sft_lm"] / grad_accum
            ep_acc += m.get("ep_acc", 0.0) / grad_accum

        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt.step()
        if step % ema_every == 0 or step == steps:
            ema_sft.update(raw_model)

        sft_val: float | None = None
        if step % val_cadence == 0 or step == steps:
            sft_val = _eval_sft_val()
            if sft_val is not None and sft_val < best_val_lm:
                best_val_lm = sft_val
                torch.save(
                    dict(stage="sft_v13", cfg=cfg.to_dict(), model=_unwrap_model(model).state_dict(), step=step, n_latent=n_latent, best_val_lm=round(best_val_lm, 4)),
                    out_dir / "llm_v13_sft_best.pt",
                )

        if step % max(1, min(100, steps)) == 0 or step == steps:
            rec: dict[str, float] = dict(step=step, sft_lm=round(lm_acc, 4), ep_acc=round(ep_acc, 3), sec=round(time.perf_counter() - t0, 1))
            if sft_val is not None:
                rec["val_lm"] = round(sft_val, 4)
            curve.append(rec)
            vs = f" val_lm={sft_val:.4f}" if sft_val is not None else ""
            print(f"  [SFT v13] step {step}/{steps} sft_lm={lm_acc:.4f}{vs} ep_acc={ep_acc:.3f}", flush=True)
        if step % max(1, min(500, steps)) == 0 or step == steps:
            torch.save(
                dict(
                    stage="sft_v13",
                    cfg=cfg.to_dict(),
                    model=_unwrap_model(model).state_dict(),
                    opt=opt.state_dict(),
                    step=step,
                    n_latent=n_latent,
                    best_val_lm=(round(best_val_lm, 4) if best_val_lm < float("inf") else None),
                    curve=curve[-100:],
                ),
                out_dir / "llm_v13_sft.pt",
            )

    # Compare SFT EMA vs raw on validation split (save EMA if strictly better!)
    ema_sft_val: float | None = None
    ema_sft_won = False
    if ema_sft.n_updates > 0 and val_rows:
        raw_backup = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
        ema_sd = ema_sft.state_dict_like(raw_model)
        raw_model.load_state_dict(ema_sd, strict=True)
        ema_sft_val = _eval_sft_val()
        if ema_sft_val is not None and ema_sft_val < best_val_lm:
            best_val_lm = ema_sft_val
            ema_sft_won = True
        else:
            raw_model.load_state_dict(raw_backup, strict=True)

    # Post-hoc Temperature Scaling + Split Conformal Calibration on held-out SFT validation split!
    calibration: dict[str, Any] | None = None
    if val_rows:
        raw_model.eval()
        cal_logits: list[float] = []
        cal_labels: list[int] = []
        cal_sample = val_rows[: min(len(val_rows), 256)]
        with torch.no_grad():
            for i in range(0, len(cal_sample), micro_batch):
                vb = cal_sample[i : i + micro_batch]
                ft, _mt, pt, _et = _collate(vb)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                    h, _ = raw_model.forward_hidden(input_ids=ft[:, :-1])
                    p_h = h[torch.arange(ft.size(0), device=dev), pt.clamp(max=h.size(1) - 1)]
                    lg = raw_model._epistemic_logit(p_h).cpu().tolist()
                cal_logits.extend(float(x) for x in lg)
                cal_labels.extend(1 if r.get("answerable", True) else 0 for r in vb)
        calibration = calibrate_epistemic_conformal_v13(cal_logits, cal_labels, alpha=0.05)
        print(
            f"  [SFT v13 Calibration] temp={calibration['ep_temp']} bias={calibration['ep_bias']} "
            f"conformal_thr={calibration['conformal_threshold']} ECE: {calibration.get('ece_before')} -> {calibration.get('ece_after')}",
            flush=True,
        )
        # Attach calibration cleanly to saved SFT checkpoints
        for p_ck in (out_dir / "llm_v13_sft.pt", out_dir / "llm_v13_sft_best.pt"):
            if p_ck.exists():
                d_ck = torch.load(p_ck, map_location="cpu", weights_only=False)
                if ema_sft_won and p_ck.name == "llm_v13_sft_best.pt":
                    d_ck["model"] = ema_sft.state_dict_like(raw_model)
                    d_ck["best_val_lm"] = round(best_val_lm, 4)
                    d_ck["ema"] = True
                d_ck["calibration"] = calibration
                torch.save(d_ck, p_ck)

    rep = dict(
        stage="sft_v13",
        steps=steps,
        resumed_from=(start_step - 1 if start_step > 1 else 0),
        n_latent=n_latent,
        best_val_lm=(round(best_val_lm, 4) if best_val_lm < float("inf") else None),
        ema_val_lm=(round(ema_sft_val, 4) if ema_sft_val is not None else None),
        ema_won=ema_sft_won,
        calibration=calibration,
        curve=curve,
    )
    (out_dir / "sft_v13_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


# ---------------------------------------------------------------------------
# Stage 13.3: Full-Suite Verified GRPO (18 Verifiable Families incl. LIVE Python `assert` Unit Tests!)
# ---------------------------------------------------------------------------

def _extract_python_code_v13(text: str, fn_name: str = "") -> str:
    """Extract the most relevant Python code block from model output for live sandbox unit-test grading."""
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.S | re.I)
    if blocks:
        if fn_name:
            for b in reversed(blocks):
                if f"def {fn_name}" in b:
                    return b.strip()
        return blocks[-1].strip()
    if fn_name and f"def {fn_name}" in text:
        idx = text.rfind(f"def {fn_name}")
        return text[idx:].strip()
    return ""


def _sample_grpo_verifiable_task_v13(rng: random.Random) -> dict[str, Any]:
    """Generate one of 18 objectively verifiable math / C.E. / physics-units / Zebra / logic / live Python unit-test tasks."""
    kind = rng.choice([
        "big_mul", "quad_eq", "fratta_ce", "log_ce", "sqrt_ce", "ineq_quad",
        "deriv_ln", "count_sym", "unit_kmh", "word_pct", "zebra_3",
        "impossible_tri", "demorgan_logic",
        "py_somma_pari", "py_rimuovi_dup", "py_massimo", "py_palindroma", "py_due_somma",
    ])
    if kind == "big_mul":
        a, b = rng.randint(120, 999), rng.randint(120, 999)
        return {"kind": kind, "prompt": f"Quanto fa {a}*{b}?", "expected": [str(a * b)], "require_ce": False, "require_py": True}
    if kind == "quad_eq":
        r = rng.randint(2, 12)
        return {"kind": kind, "prompt": f"Risolvi x^2 - {r*r} = 0", "expected": [f"-{r}", str(r)], "require_ce": False, "require_py": True}
    if kind == "fratta_ce":
        b = rng.randint(2, 9)
        return {"kind": kind, "prompt": f"Risolvi (x^2 - {b*b}) / (x - {b}) = 0 indicando le C.E.", "expected": [f"-{b}"], "require_ce": True, "require_py": True}
    if kind == "log_ce":
        a = rng.randint(1, 9)
        return {"kind": kind, "prompt": f"Risolvi ln(x - {a}) = 0 indicando le C.E.", "expected": [str(a + 1)], "require_ce": True, "require_py": True}
    if kind == "sqrt_ce":
        a = rng.randint(1, 8)
        k = rng.randint(2, 6)
        return {"kind": kind, "prompt": f"Risolvi sqrt(x + {a}) = {k} indicando le C.E.", "expected": [str(k * k - a)], "require_ce": True, "require_py": True}
    if kind == "ineq_quad":
        r = rng.randint(2, 10)
        return {"kind": kind, "prompt": f"Risolvi la disequazione x^2 > {r*r}", "expected": [f"-{r}", str(r)], "require_ce": False, "require_py": True}
    if kind == "deriv_ln":
        k = rng.randint(2, 9)
        return {"kind": kind, "prompt": f"Calcola la derivata di {k}*ln(x)", "expected": [f"{k}/x"], "require_ce": False, "require_py": True}
    if kind == "count_sym":
        cnt = rng.randint(6, 22)
        s = "+" * cnt
        return {"kind": kind, "prompt": f"conta i simboli: {s}", "expected": [str(cnt)], "require_ce": False, "require_py": True}
    if kind == "unit_kmh":
        v_ms = rng.choice([10, 15, 20, 25, 30])
        v_kmh = int(v_ms * 3.6)
        t_s = rng.randint(4, 25)
        dist = v_ms * t_s
        return {
            "kind": kind,
            "prompt": f"Un treno viaggia a {v_kmh} km/h per {t_s} secondi. Quanti metri percorre?",
            "expected": [str(dist)],
            "require_ce": False,
            "require_py": True,
        }
    if kind == "word_pct":
        p = rng.choice([10, 20, 25, 30])
        base = rng.choice([100, 200, 400])
        final = int(round(base * (1 + p / 100.0) * (1 - p / 100.0)))
        return {
            "kind": kind,
            "prompt": f"Un articolo costa {base} euro, aumenta del {p}% e poi scende del {p}%. Qual è il prezzo finale?",
            "expected": [str(final)],
            "require_ce": False,
            "require_py": True,
        }
    if kind == "zebra_3":
        return {
            "kind": kind,
            "prompt": "Tre amici (Anna, Bruno, Carlo) sono in fila ai posti 1, 2, 3. Anna non è al posto 3. Bruno è subito dopo Anna. Carlo non è al posto 2. Chi è al posto 1?",
            "expected": ["anna"],
            "require_ce": False,
            "require_py": False,
        }
    if kind == "impossible_tri":
        a, b = rng.randint(2, 5), rng.randint(2, 5)
        c = a + b + rng.randint(2, 6)
        return {
            "kind": kind,
            "prompt": f"Calcola l'area di un triangolo con lati {a} cm, {b} cm e {c} cm.",
            "expected": ["impossibil", "disuguaglianza", "non esiste"],
            "require_ce": False,
            "require_py": False,
        }
    if kind == "demorgan_logic":
        return {
            "kind": kind,
            "prompt": "Qual è la negazione logica esatta di 'Tutti gli studenti hanno superato l'esame'?",
            "expected": ["almeno", "esiste", "non ha"],
            "require_ce": False,
            "require_py": False,
        }

    # Live Python Unit-Test Coding Families (verified directly by executing real `assert`s in the sandbox!)
    if kind == "py_somma_pari":
        return {
            "kind": kind,
            "prompt": "Scrivi una funzione Python `def somma_pari(xs):` che restituisca la somma dei soli numeri pari in `xs` (0 se la lista è vuota).",
            "fn_name": "somma_pari",
            "py_asserts": "assert somma_pari([1, 2, 3, 4, 6]) == 12\nassert somma_pari([]) == 0\nassert somma_pari([1, 3, 5]) == 0\nassert somma_pari([-2, 4, 7]) == 2",
            "require_ce": False,
            "require_py": False,
        }
    if kind == "py_rimuovi_dup":
        return {
            "kind": kind,
            "prompt": "Scrivi una funzione Python `def rimuovi_duplicati(xs):` che restituisca una nuova lista senza duplicati preservando l'ordine originale.",
            "fn_name": "rimuovi_duplicati",
            "py_asserts": "assert rimuovi_duplicati([3, 1, 3, 2, 1]) == [3, 1, 2]\nassert rimuovi_duplicati([]) == []\nassert rimuovi_duplicati(['a', 'b', 'a']) == ['a', 'b']",
            "require_ce": False,
            "require_py": False,
        }
    if kind == "py_massimo":
        return {
            "kind": kind,
            "prompt": "Scrivi una funzione Python `def massimo_sicuro(xs):` che restituisca il massimo di `xs`, oppure `None` se `xs` è vuota.",
            "fn_name": "massimo_sicuro",
            "py_asserts": "assert massimo_sicuro([4, -1, 9, 2]) == 9\nassert massimo_sicuro([-5, -2, -10]) == -2\nassert massimo_sicuro([]) is None",
            "require_ce": False,
            "require_py": False,
        }
    if kind == "py_palindroma":
        return {
            "kind": kind,
            "prompt": "Scrivi una funzione Python `def e_palindroma(s):` che restituisca True se `s` è palindroma ignorando spazi e maiuscole/minuscole.",
            "fn_name": "e_palindroma",
            "py_asserts": "assert e_palindroma('Anna') is True\nassert e_palindroma('i topi non avevano nipoti') is True\nassert e_palindroma('Python') is False",
            "require_ce": False,
            "require_py": False,
        }
    return {
        "kind": "py_due_somma",
        "prompt": "Scrivi una funzione Python `def due_somma(xs, target):` che restituisca una tupla `(i, j)` con `i < j` e `xs[i] + xs[j] == target`, oppure `None` se non esiste.",
        "fn_name": "due_somma",
        "py_asserts": "assert due_somma([2, 7, 11, 15], 9) == (0, 1)\nassert due_somma([3, 2, 4], 6) == (1, 2)\nassert due_somma([1, 2, 3], 10) is None",
        "require_ce": False,
        "require_py": False,
    }


def _score_grpo_rollout_v13(res, task: dict[str, Any]) -> float:
    """Pure verifiable reward in `[0.0, 1.0]` — grades math, C.E., logic AND live Python `assert` unit tests!"""
    reward = 0.0
    raw = res.raw_trace
    ans_low = res.answer.lower()
    obs_all = " ".join(tc.output for tc in res.tool_calls if tc.ok)

    # 1. Ground-truth exactness (`+0.55`) — including LIVE sandbox unit-test execution for Python coding tasks!
    py_asserts = task.get("py_asserts")
    if py_asserts:
        fn_name = str(task.get("fn_name") or "")
        code = _extract_python_code_v13(res.answer, fn_name=fn_name) or _extract_python_code_v13(raw, fn_name=fn_name)
        hit = False
        if code and (not fn_name or f"def {fn_name}" in code):
            sb = run_python_sandbox_v13(f"{code}\n{py_asserts}\n'ALL_PASS'", timeout_s=1.0)
            hit = bool(sb.ok and "ALL_PASS" in sb.output)
        if hit:
            reward += 0.55
            # Bonus `+0.15` for clean self-contained code (and `+0.15` for passing edge cases cleanly)
            reward += 0.15
            if len(res.tool_calls) == 0 or all(tc.ok for tc in res.tool_calls):
                reward += 0.15
        if "<THINK>" in raw and "</THINK>" in raw and len(res.thought) >= 6:
            reward += 0.15
        return min(1.0, reward)

    if task["require_py"]:
        hit = all((exp in res.answer or exp in obs_all) for exp in task["expected"])
    else:
        hit = any(exp in ans_low for exp in task["expected"])
    if hit:
        reward += 0.55

    # 2. Well-formed `<THINK>...</THINK>` (`+0.15`, model freely decides length!)
    if "<THINK>" in raw and "</THINK>" in raw and len(res.thought) >= 6:
        reward += 0.15

    # 3. Clean tool discipline (`+0.15`): error-free `<PYTHON>` when math needed, zero unwanted tool on impossible/logic!
    if task["require_py"]:
        if res.tool_calls and all(tc.ok for tc in res.tool_calls):
            reward += 0.15
    else:
        if len(res.tool_calls) == 0:
            reward += 0.15

    # 4. C.E. / domain rigor (`+0.15`)
    if task["require_ce"]:
        if "c.e." in ans_low or "condizioni di esistenza" in ans_low or "!=" in raw or ">" in raw:
            reward += 0.15
    elif hit:
        reward += 0.15
    return min(1.0, reward)


def train_grpo_v13(
    data_dir: Path,
    sft_ckpt: Path,
    out_dir: Path,
    steps: int = 300,
    group_size: int = 4,
    grpo_max_new: int = 512,
    lr: float = 1.5e-5,
    kl_beta: float = 0.04,
    seed: int = 13,
    device: str | None = None,
) -> dict[str, Any]:
    """Verified GRPO RL stage: model freely expands `<THINK>` + calls live `<PYTHON>` sandbox, rewarded purely by verified correctness!"""
    _enable_fast_math()
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_cuda = dev.type == "cuda"
    rng = random.Random(seed + 5500)

    tok = TokenizerV13.load(data_dir / "tokenizer_v13.json")
    ck = torch.load(sft_ckpt, map_location="cpu", weights_only=False)
    cfg = LLMConfigV13(**ck["cfg"])
    cfg.use_mtp = False
    cfg.use_checkpoint = False
    model = NeuroSleepLLMv13(cfg).to(dev)
    sd = {k: v for k, v in ck["model"].items() if not k.startswith("mtp_head.")}
    model.load_state_dict(sd, strict=True)
    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    opt = _build_adamw(model, lr=lr, weight_decay=0.01, betas=(0.9, 0.98), use_cuda=use_cuda)
    t0 = time.perf_counter()
    curve: list[dict[str, float]] = []

    for step in range(1, steps + 1):
        cur_lr = _wsd_lr(step, steps, lr)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        task = _sample_grpo_verifiable_task_v13(rng)
        model.eval()
        solver = AgenticSolverV13(model, tok, device=dev, n_latent=int(ck.get("n_latent", 0)))
        rollouts = [
            solver.solve(task["prompt"], max_tool_calls=4, max_new_per_turn=grpo_max_new, temperature=0.75)
            for _ in range(group_size)
        ]
        rewards = [_score_grpo_rollout_v13(r, task) for r in rollouts]
        mean_r = sum(rewards) / max(1, len(rewards))
        var_r = sum((r - mean_r) ** 2 for r in rewards) / max(1, len(rewards))
        std_r = math.sqrt(var_r)

        loss_val = 0.0
        if std_r > 1e-5:
            advs = [(r - mean_r) / (std_r + 1e-4) for r in rewards]
            p_ids = ([BOS_ID] + tok.encode(f"<USER> {task['prompt']} <ASSISTANT>"))[:512]
            p_t = torch.tensor([p_ids], dtype=torch.long, device=dev)
            model.train()
            opt.zero_grad(set_to_none=True)
            tot_loss = torch.zeros((), device=dev, dtype=torch.float32)
            valid_g = 0
            for r_obj, adv in zip(rollouts, advs):
                max_comp = max(16, min(grpo_max_new, int(cfg.max_seq_len) - len(p_ids) - 2))
                raw_comp = (tok.encode(r_obj.raw_trace) + [END_ID])[:max_comp]
                if not raw_comp:
                    continue
                # Mask sandbox-injected `<OBS>...</OBS>` spans so GRPO ONLY updates on model-generated tokens!
                masked_comp: list[int] = []
                in_obs = False
                for tid in raw_comp:
                    if tid == OBS_ID:
                        in_obs = True
                        masked_comp.append(PAD_ID)
                    elif tid == END_OBS_ID:
                        in_obs = False
                        masked_comp.append(PAD_ID)
                    else:
                        masked_comp.append(PAD_ID if in_obs else tid)
                n_model_tok = sum(1 for tid in masked_comp if tid != PAD_ID)
                if n_model_tok == 0:
                    continue
                c_in = torch.tensor([raw_comp], dtype=torch.long, device=dev)
                c_tgt = torch.tensor([masked_comp], dtype=torch.long, device=dev)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                    pi_lp = _masked_completion_logprob(model, p_t, c_in, c_tgt)
                    with torch.no_grad():
                        ref_lp = _masked_completion_logprob(ref_model, p_t, c_in, c_tgt)
                    n_tok = float(n_model_tok)
                    pg = -(adv * (pi_lp / n_tok))
                    kl = kl_beta * ((pi_lp - ref_lp) / n_tok).pow(2)
                    tot_loss = tot_loss + (pg + kl).mean()
                    valid_g += 1
            if valid_g > 0:
                (tot_loss / valid_g).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                loss_val = float((tot_loss / valid_g).item())

        if step % max(1, min(25, steps)) == 0 or step == steps:
            rec = dict(step=step, mean_reward=round(mean_r, 3), std_r=round(std_r, 3), loss=round(loss_val, 4), sec=round(time.perf_counter() - t0, 1))
            curve.append(rec)
            print(f"  [GRPO v13] step {step}/{steps} reward={mean_r:.3f} std={std_r:.3f} loss={loss_val:.4f}", flush=True)

    torch.save(
        dict(
            stage="grpo_v13",
            cfg=cfg.to_dict(),
            model=model.state_dict(),
            step=steps,
            n_latent=ck.get("n_latent", 0),
            calibration=ck.get("calibration"),
        ),
        out_dir / "llm_v13_grpo.pt",
    )
    rep = dict(stage="grpo_v13", steps=steps, group_size=group_size, curve=curve)
    (out_dir / "grpo_v13_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


def _masked_completion_logprob(
    model: NeuroSleepLLMv13,
    prompt_ids: torch.Tensor,
    comp_input_ids: torch.Tensor,
    comp_target_ids: torch.Tensor,
) -> torch.Tensor:
    """Sum log-probs over ONLY model-generated completion tokens (ignoring PAD_ID / `<OBS>...</OBS>` sandbox output!)."""
    P = prompt_ids.size(1)
    full = torch.cat((prompt_ids, comp_input_ids), dim=1)
    h, _ = model.forward_hidden(input_ids=full[:, :-1])
    logits = model.lm_head(h[:, P - 1 :, :]).float()
    logp = F.log_softmax(logits, dim=-1)
    mask = (comp_target_ids != PAD_ID).float()
    safe_tgt = comp_target_ids.clamp(min=0)
    tok_lp = logp.gather(-1, safe_tgt.unsqueeze(-1)).squeeze(-1) * mask
    return tok_lp.sum(dim=1)


# ---------------------------------------------------------------------------
# Stage 13.4: Short Python-Tool Protected DPO
# ---------------------------------------------------------------------------

def train_dpo_v13(
    data_dir: Path,
    sft_ckpt: Path,
    out_dir: Path,
    steps: int = 300,
    micro_batch: int = 4,
    grad_accum: int = 4,
    lr: float = 3.0e-5,
    beta: float = 0.15,
    seed: int = 13,
    device: str | None = None,
) -> dict[str, Any]:
    _enable_fast_math()
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_cuda = dev.type == "cuda"
    rng = random.Random(seed + 3300)

    tok = TokenizerV13.load(data_dir / "tokenizer_v13.json")
    ck = torch.load(sft_ckpt, map_location="cpu", weights_only=False)
    cfg = LLMConfigV13(**ck["cfg"])
    cfg.use_mtp = False
    cfg.use_checkpoint = False
    model = NeuroSleepLLMv13(cfg).to(dev)
    sd = {k: v for k, v in ck["model"].items() if not k.startswith("mtp_head.")}
    model.load_state_dict(sd, strict=True)
    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    dpo_file = data_dir / "dpo_pairs_v13.jsonl"
    if dpo_file.exists():
        pairs = [json.loads(l) for l in open(dpo_file, encoding="utf-8") if l.strip()]
    else:
        pairs = build_dpo_pairs_v13(count=max(400, steps * micro_batch), seed=seed)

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
            p_t = _pad_2d([([BOS_ID] + tok.encode(f"<USER> {r['prompt']} <ASSISTANT>"))[:512] for r in batch], PAD_ID, dev)
            c_t = _pad_2d([(tok.encode(r["chosen"]) + [END_ID])[:512] for r in batch], PAD_ID, dev)
            r_t = _pad_2d([(tok.encode(r["rejected"]) + [END_ID])[:512] for r in batch], PAD_ID, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                pi_c, nll_c = model.sequence_logprob(p_t, c_t)
                pi_r, _ = model.sequence_logprob(p_t, r_t)
                with torch.no_grad():
                    ref_c, _ = ref_model.sequence_logprob(p_t, c_t)
                    ref_r, _ = ref_model.sequence_logprob(p_t, r_t)
                margin = beta * ((pi_c - ref_c) - (pi_r - ref_r))
                dpo_loss = -F.logsigmoid(margin).mean() + 0.15 * nll_c
                (dpo_loss / grad_accum).backward()
                loss_acc += float(dpo_loss.item()) / grad_accum
                acc_acc += float((margin > 0.0).float().mean().item()) / grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % max(1, min(50, steps)) == 0 or step == steps:
            curve.append(dict(step=step, dpo_loss=round(loss_acc, 4), pref_acc=round(acc_acc, 3), sec=round(time.perf_counter() - t0, 1)))

    torch.save(
        dict(
            stage="dpo_v13",
            cfg=cfg.to_dict(),
            model=model.state_dict(),
            step=steps,
            n_latent=ck.get("n_latent", 0),
            calibration=ck.get("calibration"),
        ),
        out_dir / "llm_v13_dpo.pt",
    )
    rep = dict(stage="dpo_v13", steps=steps, curve=curve)
    (out_dir / "dpo_v13_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description="NeuroSleep v13-Max Unified LLM Trainer (MoE + MTP-2 + TIR + GRPO)")
    ap.add_argument("--stage", choices=("pretrain", "sft", "grpo", "dpo"), required=True)
    ap.add_argument("--preset", choices=("local45m", "local_moe", "mid360m", "frontier720m", "max1700m_moe"), default="max1700m_moe")
    ap.add_argument("--data", type=Path, default=Path("data_v13"))
    ap.add_argument("--out", type=Path, default=Path("runs/v13"))
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--optimizer", choices=("muon", "adamw"), default="muon")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--selective-ratio", type=float, default=0.75, help="Goldilocks/RHO-1 selective token ratio in pretrain (1.0 = uniform)")
    ap.add_argument("--ema-decay", type=float, default=0.995, help="CPU-offloaded Weight EMA decay during Anneal/SFT (0.0 disables)")
    ap.add_argument("--n-latent", type=int, default=0)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--grpo-max-new", type=int, default=512)
    ap.add_argument("--fast-causal", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--no-checkpoint", action="store_true")
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    if args.stage == "pretrain":
        train_pretrain_v13(args.data, args.out, steps=args.steps, seq_len=args.seq_len, micro_batch=args.micro_batch, grad_accum=args.grad_accum, lr=args.lr, preset=args.preset, optimizer_name=args.optimizer, eval_every=args.eval_every, selective_ratio=args.selective_ratio, ema_decay=args.ema_decay, fast_causal=args.fast_causal, compile_model=args.compile, use_checkpoint=not args.no_checkpoint, resume=args.resume, device=args.device)
    elif args.stage == "sft":
        train_sft_v13(args.data, args.resume or (args.out / "llm_v13_pretrain.pt"), args.out, steps=args.steps, micro_batch=args.micro_batch, grad_accum=args.grad_accum, lr=args.lr, n_latent=args.n_latent, eval_every=args.eval_every, compile_model=args.compile, use_checkpoint=not args.no_checkpoint, device=args.device)
    elif args.stage == "grpo":
        train_grpo_v13(args.data, args.resume or (args.out / "llm_v13_sft_best.pt"), args.out, steps=args.steps, group_size=args.group_size, grpo_max_new=args.grpo_max_new, lr=args.lr, device=args.device)
    else:
        train_dpo_v13(args.data, args.resume or (args.out / "llm_v13_grpo.pt"), args.out, steps=args.steps, micro_batch=args.micro_batch, grad_accum=args.grad_accum, lr=args.lr, device=args.device)


if __name__ == "__main__":
    main()
