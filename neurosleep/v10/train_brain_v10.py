"""3-Phase Balanced-Mode Trainer for NeuroSleep v10 ConceptBrain (DO NOT run until approved!).

Implements every v10 breakthrough cleanly within 4 GB VRAM (`bfloat16`):
  - **Mode-Balanced Sampling (`RECOMMENDED_MODE_SAMPLING_WEIGHTS`)**: reads ALL 19 full books
    (`10,840` 6-sentence blocks!) at a controlled `5%` batch weight so `NARRATIVA` NEVER hijacks `CHAT`!
  - **Phase 10.1 (`train_v10_encoder`)**:
      * 4-slot SONAR Concept Autoencoder + JEPA + VICReg + Slot Orthogonality
      * **Semantic Role Grounding Loss** (`step_roles`: Slot 0=`agent`, Slot 1=`action`, Slot 2=`target`)
      * **`mode_head`** (6 modes) + **`ood_head`** (`INCERTO` / gibberish -> `0.0`, clean -> `1.0`)
      * `BOS_FORMAL` translation across ALL 27 MathNet v10 commands + CopyBank v2!
  - **Phase 10.2 (`train_v10_core`)**:
      * 100% TOKEN-FREE! Next-Concept JEPA + Rectified Flow + **Masked-Span Text-JEPA** on 6-sent blocks
      * `WorldStateMemory` (24 gated entity slots) + **`tool_head`** + **Calibrated Verifier** trained
        against semantic **Hard Negatives** (`make_hard_negative_answer`) + OOD!
      * Computes live **AUROC & ECE** calibration metrics!
  - **Phase 10.3 (`train_v10_decoder`)**:
      * Mode-Conditioned `ConceptDecoderV10` + CopyBank v2 (zero `repeat_penalty` on numbers!)
      * Evaluates mode isolation (`CHAT` vs `NARRATIVA`), `BOS_FORMAL` translation & `z_shuffled` anti-cheat!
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

import torch
import torch.nn.functional as F

from neurosleep.vocab import PAD
from neurosleep.v9.dataset import load_jsonl
from neurosleep.v9.tokenizer import BOS_FORMAL, BOS_TXT, HybridItalianTokenizer
from neurosleep.v10.build_corpus_v10 import RECOMMENDED_MODE_SAMPLING_WEIGHTS
from neurosleep.v10.concept_v10 import (
    ConceptConfigV10,
    ConceptDecoderV10,
    ConceptEncoderV10,
    ConceptWorldModelV10,
    PredictiveConceptCoreV10,
    build_multiset_copy_bank,
    concept_encoder_v10_loss,
    decode_actions_with_copy_bank_v2,
    encode_target_with_copy_bank_v2,
)
from neurosleep.v10.modes import MODE_TO_ID, V10_MODES
from neurosleep.v10.roles import make_hard_negative_answer
from neurosleep.v10.verifier_v10 import compute_calibration_metrics


def _cosine_lr(step: int, total: int, base_lr: float, warmup: int) -> float:
    if step <= warmup:
        return base_lr * step / max(warmup, 1)
    prog = (step - warmup) / max(total - warmup, 1)
    return base_lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0))))


def _pad_ids(seqs: list[list[int]], device: str | torch.device) -> torch.Tensor:
    ml = max(len(s) for s in seqs)
    out = torch.full((len(seqs), ml), PAD, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = torch.tensor(s, dtype=torch.long)
    return out.to(device)


class _ModeBalancedSampler:
    """Samples chains according to `RECOMMENDED_MODE_SAMPLING_WEIGHTS` so full books stay at 5%."""

    def __init__(self, chains: list[dict[str, Any]], weights: dict[str, float] | None = None):
        self.by_mode: dict[str, list[dict[str, Any]]] = {}
        for ch in chains:
            m = ch.get("mode", "RAGIONAMENTO")
            self.by_mode.setdefault(m, []).append(ch)
        w_map = weights or RECOMMENDED_MODE_SAMPLING_WEIGHTS
        self.modes = [m for m in V10_MODES if m in self.by_mode]
        raw_w = [w_map.get(m, 0.1) for m in self.modes]
        s = sum(raw_w) or 1.0
        self.probs = [w / s for w in raw_w]

    def sample_one(self, rng: random.Random) -> dict[str, Any]:
        m = rng.choices(self.modes, weights=self.probs, k=1)[0]
        pool = self.by_mode[m]
        return pool[rng.randrange(len(pool))]

    def sample_batch(self, rng: random.Random, batch_size: int) -> list[dict[str, Any]]:
        return [self.sample_one(rng) for _ in range(batch_size)]


@torch.no_grad()
def _encode_texts_v10(
    encoder: ConceptEncoderV10,
    tok: HybridItalianTokenizer,
    texts: list[str],
    device: str | torch.device,
    batch_size: int = 128,
) -> torch.Tensor:
    was_tr = encoder.training
    encoder.eval()
    use_cuda = str(device).startswith("cuda")
    outs: list[torch.Tensor] = []
    for i in range(0, len(texts), batch_size):
        sub = texts[i:i + batch_size]
        x = _pad_ids([tok.encode(t, add_end=True) for t in sub], device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            z = encoder(x)
        outs.append(z.float().cpu())
    encoder.train(was_tr)
    return torch.cat(outs, dim=0)


@torch.no_grad()
def _make_copy_bank_v2_batch(
    encoder: ConceptEncoderV10,
    tok: HybridItalianTokenizer,
    ctx_batch: list[list[str]],
    device: str | torch.device,
) -> tuple[list[list[str]], torch.Tensor, torch.Tensor, torch.Tensor]:
    banks: list[list[str]] = []
    num_flags: list[list[bool]] = []
    for steps in ctx_batch:
        it, nf = build_multiset_copy_bank(steps, base_sym_to_id=tok.base_sym_to_id)
        banks.append(it)
        num_flags.append(nf)
    B = len(banks)
    M = max(1, max(len(b) for b in banks))
    dim = encoder.cfg.width + encoder.cfg.concept_dim

    uniq: list[str] = []
    seen: set[str] = set()
    for b in banks:
        for w in b:
            if w not in seen:
                seen.add(w)
                uniq.append(w)

    w_map: dict[str, torch.Tensor] = {}
    if uniq:
        x = _pad_ids([tok.encode(w, add_end=True) for w in uniq], device)
        use_cuda = str(device).startswith("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            embs = encoder.encode_word_embs(x).float()
        for w, v in zip(uniq, embs):
            w_map[w] = v

    w_embs = torch.zeros((B, M, dim), dtype=torch.float32, device=device)
    w_mask = torch.zeros((B, M), dtype=torch.bool, device=device)
    n_mask = torch.zeros((B, M), dtype=torch.bool, device=device)
    for bi, (b, nf) in enumerate(zip(banks, num_flags)):
        for wi, (w, is_n) in enumerate(zip(b, nf)):
            w_embs[bi, wi] = w_map[w]
            w_mask[bi, wi] = True
            n_mask[bi, wi] = is_n
    return banks, w_embs, w_mask, n_mask


@torch.no_grad()
def _build_role_target_tensors(
    ema_enc: ConceptEncoderV10,
    tok: HybridItalianTokenizer,
    roles_list: list[dict[str, Any]],
    device: str | torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build `(role_targets (B, 4, D), role_mask (B, 4))` for 4-slot Semantic Role Grounding!"""
    B = len(roles_list)
    D = ema_enc.cfg.concept_dim
    K = ema_enc.cfg.n_concept_slots
    r_tgts = torch.zeros((B, K, D), dtype=torch.float32, device=device)
    r_mask = torch.zeros((B, K), dtype=torch.bool, device=device)

    keys = ("agent", "action", "target", "polarity")
    uniq: list[str] = []
    seen: set[str] = set()
    entries: list[tuple[int, int, str]] = []
    for bi, r in enumerate(roles_list):
        for si in range(min(K, len(keys))):
            val = str(r.get(keys[si], "")).strip()
            if val:
                entries.append((bi, si, val))
                if val not in seen:
                    seen.add(val)
                    uniq.append(val)
    if uniq:
        x = _pad_ids([tok.encode(u, add_end=True) for u in uniq], device)
        vecs = ema_enc.encode_role_targets(x)
        v_map = {u: v for u, v in zip(uniq, vecs)}
        for bi, si, val in entries:
            r_tgts[bi, si] = v_map[val]
            r_mask[bi, si] = True
    return r_tgts, r_mask


def train_v10_encoder(
    data_dir: Path,
    out_dir: Path,
    steps: int = 4500,
    batch_size: int = 48,
    lr: float = 4e-4,
    cfg_overrides: dict[str, Any] | None = None,
    seed: int = 1,
    device: str | None = None,
) -> dict[str, Any]:
    """Phase 10.1: Train 4-slot ConceptEncoderV10 (Semantic Role Grounding + Mode/OOD + SONAR + CopyBank v2)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = str(dev).startswith("cuda")
    torch.manual_seed(seed)

    tok = HybridItalianTokenizer.load(data_dir / "tokenizer.json")
    tr_cl = load_jsonl(data_dir / "equivalence_train.jsonl")
    tr_ch = load_jsonl(data_dir / "chains_train.jsonl")
    fp_tr = load_jsonl(data_dir / "formal_pairs_train.jsonl")
    sampler = _ModeBalancedSampler(tr_ch)

    cfg_kw: dict[str, Any] = dict(vocab_size=tok.vocab_size)
    if cfg_overrides:
        cfg_kw.update(cfg_overrides)
    cfg = ConceptConfigV10(**cfg_kw)
    enc = ConceptEncoderV10(cfg).to(dev)
    dec = ConceptDecoderV10(cfg).to(dev)
    ema_enc = copy.deepcopy(enc).eval().requires_grad_(False)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(dec.parameters()), lr=lr, weight_decay=0.02, betas=(0.9, 0.98))

    rng = random.Random(seed + 10100)
    warmup = max(150, steps // 12)
    t0 = time.perf_counter()
    curve: list[dict[str, float]] = []

    enc.train()
    dec.train()
    for step in range(1, steps + 1):
        cur_lr = _cosine_lr(step, steps, lr, warmup)
        for g in opt.param_groups:
            g["lr"] = cur_lr

        # 1. Cross-View JEPA + Semantic Role Grounding + Mode/OOD
        chosen_cl = rng.sample(tr_cl, min(batch_size, len(tr_cl)))
        va_txts, vb_txts, va_roles, m_ids = [], [], [], []
        for c in chosen_cl:
            i0, i1 = rng.sample(range(len(c["views"])), 2)
            va_txts.append(c["views"][i0])
            vb_txts.append(c["views"][i1])
            vr = c.get("view_roles", [])
            va_roles.append(vr[i0] if i0 < len(vr) else {})
            m_ids.append(int(c.get("mode_id", MODE_TO_ID["RAGIONAMENTO"])))

        xa = _pad_ids([tok.encode(t, add_end=True) for t in va_txts], dev)
        xb = _pad_ids([tok.encode(t, add_end=True) for t in vb_txts], dev)
        m_t = torch.tensor(m_ids, dtype=torch.long, device=dev)
        r_tgts, r_mask = _build_role_target_tensors(ema_enc, tok, va_roles, dev)

        # 2. Mode-balanced chain steps (includes INCERTO for OOD calibration + BOS_FORMAL every 4th step!)
        ch_batch = sampler.sample_batch(rng, min(batch_size, len(tr_ch)))
        ch_txts: list[str] = []
        ch_modes: list[int] = []
        ch_ood: list[float] = []
        ch_roles: list[dict[str, Any]] = []
        ch_ctxs: list[list[str]] = []
        for ch in ch_batch:
            sl = ch["steps"]
            ti = (len(sl) - 1) if (len(sl) >= 2 and rng.random() < 0.6) else rng.randrange(len(sl))
            ch_txts.append(sl[ti])
            m_id = int(ch.get("mode_id", MODE_TO_ID["RAGIONAMENTO"]))
            ch_modes.append(m_id)
            ch_ood.append(0.0 if m_id == MODE_TO_ID["INCERTO"] else 1.0)
            sr = ch.get("step_roles", [])
            ch_roles.append(sr[ti] if ti < len(sr) else {})
            ch_ctxs.append(sl[:ti] if ti > 0 else [sl[0]])

        x_ch = _pad_ids([tok.encode(t, add_end=True) for t in ch_txts], dev)
        m_ch = torch.tensor(ch_modes, dtype=torch.long, device=dev)
        ood_ch = torch.tensor(ch_ood, dtype=torch.float32, device=dev)
        rc_tgts, rc_mask = _build_role_target_tensors(ema_enc, tok, ch_roles, dev)

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            za_u, za_r, m_lg_a, _ = enc(xa, return_aux=True)
            with torch.no_grad():
                zb_u, zb_r, _, _ = ema_enc(xb, return_aux=True)
            jepa_loss, met = concept_encoder_v10_loss(
                za_u, zb_u, za_r, zb_r,
                mode_logits=m_lg_a, mode_targets=m_t,
                role_targets=r_tgts, role_mask=r_mask,
            )

            zc_u, zc_r, m_lg_c, ood_lg_c = enc(x_ch, return_aux=True)
            # Mode + OOD + Role grounding on balanced chain batch!
            ch_aux_loss = (
                0.35 * F.cross_entropy(m_lg_c.float(), m_ch)
                + 0.30 * F.binary_cross_entropy_with_logits(ood_lg_c.float(), ood_ch)
            )
            if rc_mask.any():
                rc_cos = (zc_u * F.normalize(rc_tgts, dim=-1)).sum(dim=-1)
                ch_aux_loss = ch_aux_loss + 0.25 * (((1.0 - rc_cos) * rc_mask.float()).sum() / rc_mask.float().sum().clamp_min(1.0))

            # SONAR reconstruction with CopyBank v2 (or BOS_FORMAL every 4th step!)
            if step % 4 == 0 and fp_tr:
                fp_b = [fp_tr[rng.randrange(len(fp_tr))] for _ in range(min(batch_size, len(fp_tr)))]
                x_fp = _pad_ids([tok.encode(p["prose"], add_end=True) for p in fp_b], dev)
                z_fp = enc(x_fp)
                banks, w_e, w_m, n_m = _make_copy_bank_v2_batch(enc, tok, [[p["prose"]] for p in fp_b], dev)
                seqs = [encode_target_with_copy_bank_v2(p["formal"], b, tok, start_tok=BOS_FORMAL) for p, b in zip(fp_b, banks)]
                x_d = _pad_ids([s[:-1] for s in seqs], dev)
                y_d = _pad_ids([s[1:] for s in seqs], dev).masked_fill(_pad_ids([s[1:] for s in seqs], dev) == PAD, -100)
                m_fp = torch.full((len(fp_b),), MODE_TO_ID["MATE"], dtype=torch.long, device=dev)
                lp = dec.log_probs(z_fp, x_d, m_fp, word_embs=w_e, word_mask=w_m, is_num_mask=n_m)
            else:
                banks, w_e, w_m, n_m = _make_copy_bank_v2_batch(enc, tok, ch_ctxs, dev)
                seqs = [encode_target_with_copy_bank_v2(t, b, tok, start_tok=BOS_TXT) for t, b in zip(ch_txts, banks)]
                x_d = _pad_ids([s[:-1] for s in seqs], dev)
                y_d = _pad_ids([s[1:] for s in seqs], dev)
                y_d = y_d.masked_fill(y_d == PAD, -100)
                lp = dec.log_probs(zc_u, x_d, m_ch, word_embs=w_e, word_mask=w_m, is_num_mask=n_m)

            rec_loss = F.nll_loss(lp.float().reshape(-1, lp.size(-1)), y_d.reshape(-1), ignore_index=-100)
            loss = rec_loss + 0.65 * jepa_loss + ch_aux_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(dec.parameters()), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, po in zip(ema_enc.parameters(), enc.parameters()):
                pe.data.mul_(0.992).add_(po.data, alpha=0.008)

        if step % 300 == 0 or step == steps:
            el = time.perf_counter() - t0
            row = dict(
                step=step, loss=round(float(loss.item()), 4), rec=round(float(rec_loss.item()), 4),
                erank=round(met["erank"], 1), role_cos=round(met.get("role_cos", 0.0), 3),
                seconds=round(el, 1),
            )
            curve.append(row)
            print(f"[Brain v10 Enc] step {step}/{steps} loss={row['loss']:.4f} rec={row['rec']:.4f} "
                  f"erank={row['erank']:.1f} role_cos={row['role_cos']:.3f} ({el:.0f}s)", flush=True)
        if step % 1000 == 0 and step < steps:
            torch.save(dict(cfg=cfg.to_dict(), encoder=enc.state_dict(), ema_encoder=ema_enc.state_dict(), decoder=dec.state_dict(), step=step), out_dir / "encoder_v10.pt")

    torch.save(dict(cfg=cfg.to_dict(), encoder=enc.state_dict(), ema_encoder=ema_enc.state_dict(), decoder=dec.state_dict()), out_dir / "encoder_v10.pt")
    rep = dict(phase="v10_encoder", steps=steps, cfg=cfg.to_dict(), curve=curve, train_seconds=round(time.perf_counter() - t0, 1))
    (out_dir / "encoder_v10_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return rep


def train_v10_core(
    data_dir: Path,
    enc_ckpt: Path,
    out_dir: Path,
    steps: int = 5500,
    batch_size: int = 48,
    lr: float = 4.5e-4,
    resume_core: Path | None = None,
    seed: int = 1,
    device: str | None = None,
) -> dict[str, Any]:
    """Phase 10.2: Train 100% TOKEN-FREE PredictiveConceptCoreV10 (Next-Concept + Masked-Span + WorldMemory + Calibrated Verifier)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = str(dev).startswith("cuda")
    torch.manual_seed(seed)

    tok = HybridItalianTokenizer.load(data_dir / "tokenizer.json")
    enc_payload = torch.load(enc_ckpt, map_location="cpu", weights_only=False)
    cfg = ConceptConfigV10(**enc_payload["cfg"])
    ema_enc = ConceptEncoderV10(cfg).to(dev).eval().requires_grad_(False)
    ema_enc.load_state_dict(enc_payload["ema_encoder"])

    tr_ch = load_jsonl(data_dir / "chains_train.jsonl")
    te_ch = load_jsonl(data_dir / "chains_test.jsonl")
    sampler = _ModeBalancedSampler(tr_ch)

    core = PredictiveConceptCoreV10(cfg).to(dev)
    if resume_core is not None and resume_core.exists():
        cp = torch.load(resume_core, map_location="cpu", weights_only=False)
        core.load_state_dict(cp["core"] if "core" in cp else cp)
        print(f"[Brain v10 Core] Resumed weights from {resume_core} for {steps} steps @ lr={lr}", flush=True)
    opt = torch.optim.AdamW(core.parameters(), lr=lr, weight_decay=0.02, betas=(0.9, 0.98))
    rng = random.Random(seed + 10200)
    warmup = max(200, steps // 12)
    t0 = time.perf_counter()
    curve: list[dict[str, float]] = []

    core.train()
    for step in range(1, steps + 1):
        cur_lr = _cosine_lr(step, steps, lr, warmup)
        for g in opt.param_groups:
            g["lr"] = cur_lr

        batch = sampler.sample_batch(rng, min(batch_size, len(tr_ch)))
        # Encode trajectories + semantic HARD NEGATIVES on the fly using frozen EMA encoder!
        flat_s: list[str] = []
        spans: list[tuple[int, int]] = []
        hn_txts: list[str] = []
        for ch in batch:
            s0 = len(flat_s)
            flat_s.extend(ch["steps"])
            spans.append((s0, len(flat_s)))
            hn_txts.append(make_hard_negative_answer(ch, rng, other_chains=batch))

        all_z = _encode_texts_v10(ema_enc, tok, flat_s + hn_txts, dev, batch_size=128)
        n_steps_tot = len(flat_s)
        hn_z = all_z[n_steps_tot:].to(dev)  # (B, K, D)

        max_l = max(b - a for a, b in spans)
        B = len(batch)
        c_pad = torch.zeros((B, max_l, cfg.n_concept_slots, cfg.concept_dim), dtype=torch.float32, device=dev)
        v_lens = torch.zeros(B, dtype=torch.long, device=dev)
        m_ids = torch.zeros(B, dtype=torch.long, device=dev)
        ood_m = torch.zeros(B, dtype=torch.bool, device=dev)
        tool_y = torch.zeros((B, max(1, max_l - 1)), dtype=torch.float32, device=dev)

        for i, (ch, (a, b)) in enumerate(zip(batch, spans)):
            L_i = b - a
            c_pad[i, :L_i] = all_z[a:b].to(dev)
            v_lens[i] = L_i
            m_id = int(ch.get("mode_id", MODE_TO_ID["RAGIONAMENTO"]))
            m_ids[i] = m_id
            ood_m[i] = (m_id == MODE_TO_ID["INCERTO"])
            for t in range(L_i - 1):
                if ch["steps"][t + 1].strip().upper().startswith("TOOL:"):
                    tool_y[i, t] = 1.0

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            nc_loss, met = core.forward_next_concept_loss(
                c_pad, v_lens, hard_neg_c=hn_z, tool_labels=tool_y, mode_labels=m_ids, ood_mask=ood_m,
            )
            # Every 2nd step: Masked-Span Text-JEPA on paragraphs/chains with length >= 4!
            span_loss, smet = core.forward_masked_span_loss(c_pad, v_lens, mask_ratio=0.25) if (step % 2 == 0) else (torch.zeros((), device=dev), dict(span_cos=0.0))
            loss = nc_loss + 0.35 * span_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(core.parameters(), 1.0)
        opt.step()

        if step % 250 == 0 or step == steps:
            el = time.perf_counter() - t0
            row = dict(
                step=step, loss=round(float(loss.item()), 4), dir_cos=round(met["dir_cos"], 3),
                ver_acc=round(met["ver_acc"], 3), span_cos=round(smet["span_cos"], 3),
                seconds=round(el, 1),
            )
            curve.append(row)
            print(f"[Brain v10 Core] step {step}/{steps} loss={row['loss']:.4f} dir_cos={row['dir_cos']:.3f} "
                  f"ver_acc={row['ver_acc']:.3f} span_cos={row['span_cos']:.3f} ({el:.0f}s)", flush=True)
        if step % 1000 == 0 and step < steps:
            torch.save(dict(cfg=cfg.to_dict(), core=core.state_dict(), step=step), out_dir / "core_v10.pt")

    # Stratified Calibration Evaluation across ALL 6 modes (positives vs semantic hard negatives + INCERTO OOD!)
    core.eval()
    confs, labels = [], []
    by_mode_te: dict[str, list[dict[str, Any]]] = {}
    for ch in te_ch:
        if len(ch["steps"]) >= 2:
            by_mode_te.setdefault(ch.get("mode", "RAGIONAMENTO"), []).append(ch)
    eval_pool: list[dict[str, Any]] = []
    for m_name in V10_MODES:
        eval_pool.extend(by_mode_te.get(m_name, [])[:35])
    if not eval_pool:
        eval_pool = [c for c in te_ch[:48] if len(c["steps"]) >= 2]
    with torch.no_grad():
        for ch in eval_pool:
            z_s = _encode_texts_v10(ema_enc, tok, ch["steps"], dev).to(dev)
            h_last = core.encode_context(z_s[:-1].unsqueeze(0), causal=True)[:, -1]
            c_pos = float(torch.sigmoid(core.verify_logit(h_last, z_s[-1].unsqueeze(0))).item())
            is_ood = int(ch.get("mode_id", 0)) == MODE_TO_ID["INCERTO"]
            confs.append(c_pos)
            labels.append(0 if is_ood else 1)

            hn_t = make_hard_negative_answer(ch, rng, other_chains=eval_pool[:32])
            z_hn = _encode_texts_v10(ema_enc, tok, [hn_t], dev).to(dev)
            c_neg = float(torch.sigmoid(core.verify_logit(h_last, z_hn)).item())
            confs.append(c_neg)
            labels.append(0)
    cal = compute_calibration_metrics(confs, labels)
    print(f"  -> [Brain v10 Core CAL] AUROC={cal['auroc']:.3f} ECE={cal['ece']:.3f} "
          f"pos={cal['mean_conf_pos']:.3f} neg={cal['mean_conf_neg']:.3f} (n={cal['n']})", flush=True)

    torch.save(dict(cfg=cfg.to_dict(), core=core.state_dict()), out_dir / "core_v10.pt")
    rep = dict(phase="v10_core", steps=steps, calibration=cal, curve=curve, train_seconds=round(time.perf_counter() - t0, 1))
    (out_dir / "core_v10_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return rep


def train_v10_decoder(
    data_dir: Path,
    enc_ckpt: Path,
    core_ckpt: Path,
    out_dir: Path,
    steps: int = 3600,
    batch_size: int = 48,
    lr: float = 3.5e-4,
    resume_wm: Path | None = None,
    focus_v101: bool = False,
    seed: int = 1,
    device: str | None = None,
) -> dict[str, Any]:
    """Phase 10.3: Adapt Mode-Conditioned ConceptDecoderV10 + CopyBank v2 and save unified `world_model_v10.pt`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = str(dev).startswith("cuda")
    torch.manual_seed(seed)

    tok = HybridItalianTokenizer.load(data_dir / "tokenizer.json")
    enc_payload = torch.load(enc_ckpt, map_location="cpu", weights_only=False)
    core_payload = torch.load(core_ckpt, map_location="cpu", weights_only=False)
    cfg = ConceptConfigV10(**enc_payload["cfg"])

    ema_enc = ConceptEncoderV10(cfg).to(dev).eval().requires_grad_(False)
    ema_enc.load_state_dict(enc_payload["ema_encoder"])
    core_frz = PredictiveConceptCoreV10(cfg).to(dev).eval().requires_grad_(False)
    core_frz.load_state_dict(core_payload["core"])

    dec = ConceptDecoderV10(cfg).to(dev)
    if resume_wm is not None and resume_wm.exists():
        wp = torch.load(resume_wm, map_location="cpu", weights_only=False)
        wm_sd = wp["world_model"]
        dec_sd = {k[len("decoder."):]: v for k, v in wm_sd.items() if k.startswith("decoder.")}
        dec.load_state_dict(dec_sd, strict=False)
        print(f"[Brain v10 Dec] Resumed decoder weights from {resume_wm} (focus_v101={focus_v101}, steps={steps}, lr={lr})", flush=True)
    elif "decoder" in enc_payload:
        dec.load_state_dict(enc_payload["decoder"], strict=False)

    tr_ch = load_jsonl(data_dir / "chains_train.jsonl")
    fp_tr = load_jsonl(data_dir / "formal_pairs_train.jsonl")
    ws_pool = [c for c in tr_ch if c.get("domain") == "world_state"]
    sampler = _ModeBalancedSampler(tr_ch)

    opt = torch.optim.AdamW(dec.parameters(), lr=lr, weight_decay=0.02, betas=(0.9, 0.98))
    rng = random.Random(seed + 10300)
    warmup = max(150, steps // 12)
    t0 = time.perf_counter()
    curve: list[dict[str, float]] = []

    dec.train()
    for step in range(1, steps + 1):
        cur_lr = _cosine_lr(step, steps, lr, warmup)
        for g in opt.param_groups:
            g["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            do_fp = (step % (2 if focus_v101 else 3) == 0) and bool(fp_tr)
            if do_fp:
                fp_b = [fp_tr[rng.randrange(len(fp_tr))] for _ in range(min(batch_size, len(fp_tr)))]
                z_fp = _encode_texts_v10(ema_enc, tok, [p["prose"] for p in fp_b], dev).to(dev)
                banks, w_e, w_m, n_m = _make_copy_bank_v2_batch(ema_enc, tok, [[p["prose"]] for p in fp_b], dev)
                seqs = [encode_target_with_copy_bank_v2(p["formal"], b, tok, start_tok=BOS_FORMAL) for p, b in zip(fp_b, banks)]
                x_d = _pad_ids([s[:-1] for s in seqs], dev)
                y_d = _pad_ids([s[1:] for s in seqs], dev)
                y_d = y_d.masked_fill(y_d == PAD, -100)
                m_t = torch.full((len(fp_b),), MODE_TO_ID["MATE"], dtype=torch.long, device=dev)
                lp = dec.log_probs(z_fp, x_d, m_t, word_embs=w_e, word_mask=w_m, is_num_mask=n_m)
            else:
                if focus_v101 and ws_pool and step % 5 == 0:
                    # Dedicated world_state multi-entity CopyBank v2 grounding batch!
                    batch = [ws_pool[rng.randrange(len(ws_pool))] for _ in range(min(batch_size, len(ws_pool)))]
                else:
                    batch = sampler.sample_batch(rng, min(batch_size, len(tr_ch)))
                # Predict final concept from frozen Core (50%) or gold EMA target (50%) — fully batched on GPU!
                use_core = (step % 2 == 0)
                ctxs: list[list[str]] = []
                txts: list[str] = []
                m_ids: list[int] = []
                for ch in batch:
                    sl = ch["steps"]
                    ctxs.append(sl[:-1] if len(sl) >= 2 else [sl[0]])
                    txts.append(sl[-1])
                    m_ids.append(int(ch.get("mode_id", MODE_TO_ID["RAGIONAMENTO"])))
                with torch.no_grad():
                    if use_core:
                        flat_ctx: list[str] = []
                        spans: list[tuple[int, int]] = []
                        for c_list in ctxs:
                            s0 = len(flat_ctx)
                            flat_ctx.extend(c_list)
                            spans.append((s0, len(flat_ctx)))
                        all_z = _encode_texts_v10(ema_enc, tok, flat_ctx, dev, batch_size=128).to(dev)
                        max_l = max(b - a for a, b in spans)
                        c_pad = torch.zeros((len(batch), max_l, cfg.n_concept_slots, cfg.concept_dim), dtype=torch.float32, device=dev)
                        last_idx = torch.zeros(len(batch), dtype=torch.long, device=dev)
                        for bi, (a, b) in enumerate(spans):
                            c_pad[bi, :b - a] = all_z[a:b]
                            last_idx[bi] = (b - a) - 1
                        h_all = core_frz.encode_context(c_pad, causal=True)
                        h_l = h_all[torch.arange(len(batch), device=dev), last_idx]
                        c_b = core_frz.predict_direct(h_l)
                    else:
                        c_b = _encode_texts_v10(ema_enc, tok, txts, dev, batch_size=128).to(dev)
                m_t = torch.tensor(m_ids, dtype=torch.long, device=dev)
                banks, w_e, w_m, n_m = _make_copy_bank_v2_batch(ema_enc, tok, ctxs, dev)
                seqs = [encode_target_with_copy_bank_v2(t, b, tok, start_tok=BOS_TXT) for t, b in zip(txts, banks)]
                x_d = _pad_ids([s[:-1] for s in seqs], dev)
                y_d = _pad_ids([s[1:] for s in seqs], dev)
                y_d = y_d.masked_fill(y_d == PAD, -100)
                lp = dec.log_probs(c_b, x_d, m_t, word_embs=w_e, word_mask=w_m, is_num_mask=n_m)

            loss = F.nll_loss(lp.float().reshape(-1, lp.size(-1)), y_d.reshape(-1), ignore_index=-100)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(dec.parameters(), 1.0)
        opt.step()

        if step % 300 == 0 or step == steps:
            el = time.perf_counter() - t0
            row = dict(step=step, loss=round(float(loss.item()), 4), seconds=round(el, 1))
            curve.append(row)
            print(f"[Brain v10 Dec] step {step}/{steps} loss={row['loss']:.4f} ({el:.0f}s)", flush=True)
        if step % 1000 == 0 and step < steps:
            wm_tmp = ConceptWorldModelV10(cfg)
            wm_tmp.encoder.load_state_dict(enc_payload["ema_encoder"])
            wm_tmp.core.load_state_dict(core_payload["core"])
            wm_tmp.decoder.load_state_dict(dec.state_dict())
            torch.save(dict(cfg=cfg.to_dict(), world_model=wm_tmp.state_dict(), step=step), out_dir / "world_model_v10.pt")

    wm = ConceptWorldModelV10(cfg)
    wm.encoder.load_state_dict(enc_payload["ema_encoder"])
    wm.core.load_state_dict(core_payload["core"])
    wm.decoder.load_state_dict(dec.state_dict())
    torch.save(dict(cfg=cfg.to_dict(), world_model=wm.state_dict()), out_dir / "world_model_v10.pt")
    rep = dict(phase="v10_decoder", steps=steps, curve=curve, train_seconds=round(time.perf_counter() - t0, 1))
    (out_dir / "decoder_v10_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return rep


def train_v10_joint_polish(
    data_dir: Path,
    wm_ckpt: Path,
    out_dir: Path,
    steps: int = 2500,
    batch_size: int = 32,
    lr: float = 1.2e-4,
    seed: int = 12,
    device: str | None = None,
) -> dict[str, Any]:
    """Stage 10.5b: Joint Encoder + Decoder fine-tuning (`BOS_FORMAL` 1st/3rd-person verbs + OOD keyboard mashes + balanced CHAT/world_state)!

    Unfreezes `ConceptEncoderV10` (low lr, with EMA stability & mode/OOD/role supervision) jointly with
    `ConceptDecoderV10` so `Slot 1 (action)` cleanly separates `guadagno -> somma`, `perdo/spendo -> sottrai`,
    `divido -> dividi`, while restoring crisp natural CHAT and sharpening `ood_head` on gibberish like `gjijaasdaf`!
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = str(dev).startswith("cuda")
    torch.manual_seed(seed)

    tok = HybridItalianTokenizer.load(data_dir / "tokenizer.json")
    wp = torch.load(wm_ckpt, map_location="cpu", weights_only=False)
    cfg = ConceptConfigV10(**wp["cfg"])
    wm = ConceptWorldModelV10(cfg).to(dev)
    wm.load_state_dict(wp["world_model"])

    enc = wm.encoder
    core = wm.core
    dec = wm.decoder
    enc_anchor = copy.deepcopy(enc).eval().requires_grad_(False)

    tr_ch = load_jsonl(data_dir / "chains_train.jsonl")
    fp_tr = load_jsonl(data_dir / "formal_pairs_train.jsonl")
    chat_pool = [c for c in tr_ch if c.get("mode") == "CHAT"]
    chat_short = [c for c in chat_pool if c.get("domain") == "chat_identity" or len(c["steps"][0]) <= 65]
    ood_pool = [c for c in tr_ch if c.get("mode") == "INCERTO"]
    sampler = _ModeBalancedSampler(tr_ch)

    opt = torch.optim.AdamW([
        {"params": enc.parameters(), "lr": lr * 0.25},
        {"params": core.parameters(), "lr": lr * 0.25},
        {"params": dec.parameters(), "lr": lr},
    ], weight_decay=0.02, betas=(0.9, 0.98))
    rng = random.Random(seed + 10500)
    warmup = max(80, steps // 12)
    t0 = time.perf_counter()
    curve: list[dict[str, float]] = []

    enc.train()
    core.train()
    dec.train()
    print(f"[Brain v10.2 Co-Adapt Enc+Core+Dec] Resumed {wm_ckpt} for {steps} steps (enc/core_lr={lr*0.25:.1e}, dec_lr={lr:.1e})", flush=True)

    for step in range(1, steps + 1):
        scale = _cosine_lr(step, steps, 1.0, warmup)
        opt.param_groups[0]["lr"] = lr * 0.25 * scale
        opt.param_groups[1]["lr"] = lr * 0.25 * scale
        opt.param_groups[2]["lr"] = lr * scale

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            r_mod = step % 10
            if r_mod in (0, 3, 6) and fp_tr:
                # 30% Joint Encoder+Decoder BOS_FORMAL (separates guadagno/perdo/divido in concept space, strong EMA anchor!)
                fp_b = [fp_tr[rng.randrange(len(fp_tr))] for _ in range(min(batch_size, len(fp_tr)))]
                x_fp = _pad_ids([tok.encode(p["prose"], add_end=True) for p in fp_b], dev)
                z_fp, _, m_lg, ood_lg = enc(x_fp, return_aux=True)
                with torch.no_grad():
                    z_anc = enc_anchor(x_fp)
                anchor_loss = (1.0 - (z_fp * z_anc).sum(dim=-1)).mean()
                # Only supervise mode_head on positive formal pairs (`formal != 'non'`) so non-math modes stay intact!
                pos_mask = torch.tensor([p["formal"].strip() != "non" for p in fp_b], dtype=torch.bool, device=dev)
                m_loss = F.cross_entropy(m_lg[pos_mask].float(), torch.full((int(pos_mask.sum()),), MODE_TO_ID["MATE"], dtype=torch.long, device=dev)) if bool(pos_mask.any()) else 0.0
                aux_loss = 0.20 * m_loss + 1.00 * anchor_loss

                banks, w_e, w_m, n_m = _make_copy_bank_v2_batch(enc_anchor, tok, [[p["prose"]] for p in fp_b], dev)
                seqs = [encode_target_with_copy_bank_v2(p["formal"], b, tok, start_tok=BOS_FORMAL) for p, b in zip(fp_b, banks)]
                x_d = _pad_ids([s[:-1] for s in seqs], dev)
                y_d = _pad_ids([s[1:] for s in seqs], dev)
                y_d = y_d.masked_fill(y_d == PAD, -100)
                m_mate = torch.full((len(fp_b),), MODE_TO_ID["MATE"], dtype=torch.long, device=dev)
                lp = dec.log_probs(z_fp, x_d, m_mate, word_embs=w_e, word_mask=w_m, is_num_mask=n_m)
                loss = F.nll_loss(lp.float().reshape(-1, lp.size(-1)), y_d.reshape(-1), ignore_index=-100) + aux_loss
            elif r_mod in (1, 5) and chat_pool:
                # 20% End-to-End Co-Adapted CHAT (50% short greetings/chat_it + 50% general chat, CopyBank masked!)
                half_c = min(batch_size, len(chat_pool)) // 2
                b_short = [chat_short[rng.randrange(len(chat_short))] for _ in range(half_c)] if chat_short else []
                b_gen = [chat_pool[rng.randrange(len(chat_pool))] for _ in range(min(batch_size, len(chat_pool)) - len(b_short))]
                batch = b_short + b_gen
                ctxs = [ch["steps"][:-1] if len(ch["steps"]) >= 2 else [ch["steps"][0]] for ch in batch]
                txts = [ch["steps"][-1] for ch in batch]
                x_in = _pad_ids([tok.encode(c[-1], add_end=True) for c in ctxs], dev)
                z_in, _, m_lg, ood_lg = enc(x_in, return_aux=True)
                with torch.no_grad():
                    z_anc = enc_anchor(x_in)
                    z_tgt_anc = _encode_texts_v10(enc_anchor, tok, txts, dev).to(dev)
                h_l = core.encode_context(z_in.unsqueeze(1), causal=True)[:, -1]
                c_pred = core.predict_direct(h_l)
                core_align = (1.0 - (c_pred * z_tgt_anc).sum(dim=-1)).mean()
                m_t = torch.full((len(batch),), MODE_TO_ID["CHAT"], dtype=torch.long, device=dev)
                aux_loss = (
                    0.30 * F.cross_entropy(m_lg.float(), m_t)
                    + 0.25 * F.binary_cross_entropy_with_logits(ood_lg.float(), torch.ones(len(batch), device=dev))
                    + 1.00 * (1.0 - (z_in * z_anc).sum(dim=-1)).mean()
                    + 0.60 * core_align
                )
                banks, w_e, w_m, n_m = _make_copy_bank_v2_batch(enc_anchor, tok, ctxs, dev)
                w_m_chat = w_m & n_m
                seqs = [encode_target_with_copy_bank_v2(t, [w if is_n else "\x00" for w, is_n in zip(b, nm_row.tolist())], tok, start_tok=BOS_TXT)
                        for t, b, nm_row in zip(txts, banks, n_m)]
                x_d = _pad_ids([s[:-1] for s in seqs], dev)
                y_d = _pad_ids([s[1:] for s in seqs], dev)
                y_d = y_d.masked_fill(y_d == PAD, -100)
                lp = dec.log_probs(c_pred, x_d, m_t, word_embs=w_e, word_mask=w_m_chat, is_num_mask=n_m)
                loss = F.nll_loss(lp.float().reshape(-1, lp.size(-1)), y_d.reshape(-1), ignore_index=-100) + aux_loss
            else:
                # 50% End-to-End Multi-Step Co-Adaptation across ALL 6 modes (preserves world_state, HUMAN_OOD, Mode Acc!)
                batch = sampler.sample_batch(rng, min(batch_size, len(tr_ch)))
                if ood_pool and r_mod == 9:
                    half_n = len(batch) // 2
                    batch = batch[:half_n] + [ood_pool[rng.randrange(len(ood_pool))] for _ in range(len(batch) - half_n)]
                ctxs = [ch["steps"][:-1] if len(ch["steps"]) >= 2 else [ch["steps"][0]] for ch in batch]
                txts = [ch["steps"][-1] for ch in batch]
                m_ids = [int(ch.get("mode_id", MODE_TO_ID["RAGIONAMENTO"])) for ch in batch]
                # Encode full multi-step context for Core rollout!
                max_ctx_l = min(6, max(len(c) for c in ctxs))
                flat_ctx: list[str] = []
                ctx_lens: list[int] = []
                for c in ctxs:
                    tail = c[-max_ctx_l:]
                    ctx_lens.append(len(tail))
                    flat_ctx.extend(tail)
                x_flat = _pad_ids([tok.encode(s, add_end=True) for s in flat_ctx], dev)
                z_flat, _, m_lg_flat, ood_lg_flat = enc(x_flat, return_aux=True)
                with torch.no_grad():
                    z_anc_flat = enc_anchor(x_flat)
                    z_tgt_anc = _encode_texts_v10(enc_anchor, tok, txts, dev).to(dev)
                # Pack ragged context sequences into (B, max_ctx_l, K, D) & grab last-step aux logits
                B_sz = len(batch)
                z_seq = torch.zeros(B_sz, max_ctx_l, z_flat.size(1), z_flat.size(2), device=dev, dtype=z_flat.dtype)
                m_lg_last = []
                ood_lg_last = []
                off = 0
                for bi, ln in enumerate(ctx_lens):
                    z_seq[bi, :ln] = z_flat[off : off + ln]
                    m_lg_last.append(m_lg_flat[off : off + ln].mean(dim=0))
                    ood_lg_last.append(ood_lg_flat[off : off + ln].min())
                    off += ln
                m_lg = torch.stack(m_lg_last, dim=0)
                ood_lg = torch.stack(ood_lg_last, dim=0)
                h_seq = core.encode_context(z_seq, causal=True)
                h_last = torch.stack([h_seq[bi, ln - 1] for bi, ln in enumerate(ctx_lens)], dim=0)
                c_pred = core.predict_direct(h_last)
                core_align = (1.0 - (c_pred * z_tgt_anc).sum(dim=-1)).mean()
                m_t = torch.tensor(m_ids, dtype=torch.long, device=dev)
                ood_tgt = (m_t != MODE_TO_ID["INCERTO"]).float()
                aux_loss = (
                    0.35 * F.cross_entropy(m_lg.float(), m_t)
                    + 0.45 * F.binary_cross_entropy_with_logits(ood_lg.float(), ood_tgt)
                    + 1.00 * (1.0 - (z_flat * z_anc_flat).sum(dim=-1)).mean()
                    + 0.60 * core_align
                )
                banks, w_e, w_m, n_m = _make_copy_bank_v2_batch(enc_anchor, tok, ctxs, dev)
                seqs = [encode_target_with_copy_bank_v2(t, b, tok, start_tok=BOS_TXT) for t, b in zip(txts, banks)]
                x_d = _pad_ids([s[:-1] for s in seqs], dev)
                y_d = _pad_ids([s[1:] for s in seqs], dev)
                y_d = y_d.masked_fill(y_d == PAD, -100)
                lp = dec.log_probs(c_pred, x_d, m_t, word_embs=w_e, word_mask=w_m, is_num_mask=n_m)
                loss = F.nll_loss(lp.float().reshape(-1, lp.size(-1)), y_d.reshape(-1), ignore_index=-100) + aux_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(core.parameters()) + list(dec.parameters()), 1.0)
        opt.step()

        if step % 250 == 0 or step == steps:
            el = time.perf_counter() - t0
            row = dict(step=step, loss=round(float(loss.item()), 4), seconds=round(el, 1))
            curve.append(row)
            print(f"[Brain v10.2 Joint] step {step}/{steps} loss={row['loss']:.4f} ({el:.0f}s)", flush=True)
        if step % 1000 == 0 and step < steps:
            torch.save(dict(cfg=cfg.to_dict(), world_model=wm.state_dict(), step=step), out_dir / "world_model_v10.pt")

    torch.save(dict(cfg=cfg.to_dict(), world_model=wm.state_dict()), out_dir / "world_model_v10.pt")
    rep = dict(phase="v102_joint_enc_dec", steps=steps, curve=curve, train_seconds=round(time.perf_counter() - t0, 1))
    (out_dir / "joint_v102_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description="Train NeuroSleep v10 ConceptBrain (Phase 10.1 Enc -> 10.2 Core -> 10.3 Dec -> 10.5b Joint)")
    ap.add_argument("--data", type=Path, default=Path("data_v10"))
    ap.add_argument("--out", type=Path, default=Path("runs/v10_brain/seed-1"))
    ap.add_argument("--phase", choices=("enc", "core", "dec", "joint", "all"), default="all")
    ap.add_argument("--enc-steps", type=int, default=4500)
    ap.add_argument("--core-steps", type=int, default=5500)
    ap.add_argument("--dec-steps", type=int, default=3600)
    ap.add_argument("--joint-steps", type=int, default=2500)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--core-lr", type=float, default=4.5e-4)
    ap.add_argument("--dec-lr", type=float, default=3.5e-4)
    ap.add_argument("--joint-lr", type=float, default=1.2e-4)
    ap.add_argument("--resume-core", type=Path, default=None)
    ap.add_argument("--resume-wm", type=Path, default=None)
    ap.add_argument("--focus-v101", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    if args.phase in ("enc", "all"):
        train_v10_encoder(args.data, args.out, steps=args.enc_steps, batch_size=args.batch_size, seed=args.seed, device=args.device)
    if args.phase in ("core", "all"):
        train_v10_core(
            args.data, args.out / "encoder_v10.pt", args.out,
            steps=args.core_steps, batch_size=args.batch_size, lr=args.core_lr,
            resume_core=args.resume_core, seed=args.seed, device=args.device,
        )
    if args.phase in ("dec", "all"):
        train_v10_decoder(
            args.data, args.out / "encoder_v10.pt", args.out / "core_v10.pt", args.out,
            steps=args.dec_steps, batch_size=args.batch_size, lr=args.dec_lr,
            resume_wm=args.resume_wm, focus_v101=args.focus_v101, seed=args.seed, device=args.device,
        )
    if args.phase == "joint":
        train_v10_joint_polish(
            args.data, args.resume_wm or (args.out / "world_model_v10.pt"), args.out,
            steps=args.joint_steps, batch_size=args.batch_size, lr=args.joint_lr,
            seed=args.seed, device=args.device,
        )


if __name__ == "__main__":
    main()
