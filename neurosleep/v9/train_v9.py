"""3-Phase Modular Trainer for NeuroSleep v9 (Concept World Model — Next-Concept Prediction).

Phase 9.1 (`train_v9_encoder`):
  Trains `ConceptEncoder E_theta` + EMA `E_target` with Symmetric InfoNCE + VICReg anti-collapse
  on `equivalence_train.jsonl` (Italian paraphrases <-> formal math/logic).
  Evaluates held-out retrieval (`test` + `human_ood.jsonl`) and spectral Effective Rank (`eRank`).

Phase 9.2 (`train_v9_core`):
  Freezes `E_target`, pre-encodes conceptual trajectories `[c_1, ..., c_L]`, and trains
  `PredictiveConceptCore W_theta` STRICTLY in continuous concept space (Rectified Flow-Matching
  + Contrastive Verify Head + MoE load-balance; ZERO token embeddings, ZERO next-token loss!).

Phase 9.3 (`train_v9_decoder`):
  Trains lightweight outer `ConceptDecoder D_theta` to verbalize concepts into readable Italian
  (with Gaussian concept-noise augmentation for robust decoding of `W_theta` predictions) and
  evaluates full end-to-end Italian -> Pure Concept Thinking -> Italian reasoning!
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

from neurosleep.vocab import END, PAD
from neurosleep.v9.dataset import load_jsonl
from neurosleep.v9.model import (
    ConceptConfig,
    ConceptDecoder,
    ConceptEncoder,
    ConceptWorldModel,
    PredictiveConceptCore,
    concept_encoder_loss,
    effective_rank,
)
from neurosleep.v9.tokenizer import BOS_TXT, HybridItalianTokenizer


def _cosine_lr(step: int, total_steps: int, base_lr: float, warmup: int) -> float:
    if step <= warmup:
        return base_lr * step / max(warmup, 1)
    prog = (step - warmup) / max(total_steps - warmup, 1)
    return base_lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0))))


def _pad_ids(seqs: list[list[int]], device: str | torch.device) -> torch.Tensor:
    max_len = max(len(s) for s in seqs)
    x = torch.full((len(seqs), max_len), PAD, dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.tensor(s, dtype=torch.long)
    return x.to(device)


@torch.no_grad()
def _encode_texts_batched(
    encoder: ConceptEncoder,
    tok: HybridItalianTokenizer,
    texts: list[str],
    device: str | torch.device,
    batch_size: int = 128,
) -> torch.Tensor:
    was_training = encoder.training
    encoder.eval()
    use_cuda = str(device).startswith("cuda")
    outs: list[torch.Tensor] = []
    for i in range(0, len(texts), batch_size):
        chunk = [tok.encode(t, add_end=True) for t in texts[i:i + batch_size]]
        x = _pad_ids(chunk, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            z = encoder(x)
        outs.append(z.float().cpu())
    encoder.train(was_training)
    return torch.cat(outs, dim=0)


@torch.no_grad()
def evaluate_v9_encoder(
    encoder: ConceptEncoder,
    tok: HybridItalianTokenizer,
    clusters: list[dict[str, Any]],
    device: str | torch.device,
    max_eval: int = 256,
    seed: int = 99,
) -> dict[str, Any]:
    """Evaluate held-out semantic equivalence retrieval + spectral effective rank (anti-collapse)."""
    if not clusters:
        return dict(top1=0.0, top5=0.0, pos_cos=0.0, neg_cos=0.0, cos_margin=0.0, effective_rank=0.0, n=0)
    rng = random.Random(seed)
    items = [c for c in clusters if len(c.get("views", [])) >= 2]
    if len(items) > max_eval:
        items = rng.sample(items, max_eval)
    va_txt: list[str] = []
    vb_txt: list[str] = []
    for c in items:
        v0, v1 = rng.sample(c["views"], 2)
        va_txt.append(v0)
        vb_txt.append(v1)
    za = _encode_texts_batched(encoder, tok, va_txt, device)
    zb = _encode_texts_batched(encoder, tok, vb_txt, device)
    n = za.size(0)
    sim = za @ zb.T  # (n, n)
    diag = sim.diag()
    off_mask = ~torch.eye(n, dtype=torch.bool)
    pos_cos = float(diag.mean().item())
    neg_cos = float(sim[off_mask].mean().item()) if n > 1 else 0.0
    labels = torch.arange(n)
    top1 = float((sim.argmax(dim=-1) == labels).float().mean().item())
    k5 = min(5, n)
    top5 = float((sim.topk(k5, dim=-1).indices == labels[:, None]).any(dim=-1).float().mean().item())
    erank = effective_rank(torch.cat((za, zb), dim=0))
    return dict(
        n=n,
        top1=round(top1, 4),
        top5=round(top5, 4),
        pos_cos=round(pos_cos, 4),
        neg_cos=round(neg_cos, 4),
        cos_margin=round(pos_cos - neg_cos, 4),
        effective_rank=round(erank, 2),
    )


# ---------------------------------------------------------------------------
# Phase 9.1: Train ConceptEncoder E_theta (InfoNCE + VICReg + EMA Target)
# ---------------------------------------------------------------------------

def train_v9_encoder(
    data_dir: Path,
    out_dir: Path,
    steps: int = 2500,
    batch_size: int = 64,
    lr: float = 6e-4,
    seed: int = 1,
    cfg_overrides: dict[str, Any] | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = dev.startswith("cuda")
    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)

    tok = HybridItalianTokenizer.load(data_dir / "tokenizer.json")
    tr_clusters = load_jsonl(data_dir / "equivalence_train.jsonl")
    te_clusters = load_jsonl(data_dir / "equivalence_test.jsonl")
    hum_path = data_dir / "human_ood.jsonl"
    hum_clusters = load_jsonl(hum_path) if hum_path.exists() else []

    cfg_kw = dict(vocab_size=tok.vocab_size)
    if cfg_overrides:
        cfg_kw.update(cfg_overrides)
    cfg = ConceptConfig(**cfg_kw)
    encoder = ConceptEncoder(cfg).to(dev)
    ema_enc = copy.deepcopy(encoder).eval().requires_grad_(False)
    opt = torch.optim.AdamW(encoder.parameters(), lr=lr, weight_decay=0.02, betas=(0.9, 0.98))

    rng = random.Random(seed + 9100)
    warmup = max(150, steps // 12)
    t0 = time.perf_counter()
    curve: list[dict[str, float]] = []
    n_params = sum(p.numel() for p in encoder.parameters())
    print(f"[v9-encoder s={seed}] params={n_params:,} vocab={cfg.vocab_size} dim={cfg.concept_dim} "
          f"steps={steps} bs={batch_size} lr={lr}", flush=True)

    encoder.train()
    for step in range(1, steps + 1):
        cur_lr = _cosine_lr(step, steps, lr, warmup)
        for g in opt.param_groups:
            g["lr"] = cur_lr

        chosen = rng.sample(tr_clusters, min(batch_size, len(tr_clusters)))
        qa_ids: list[list[int]] = []
        qb_ids: list[list[int]] = []
        for c in chosen:
            v0, v1 = rng.sample(c["views"], 2)
            qa_ids.append(tok.encode(v0, add_end=True))
            qb_ids.append(tok.encode(v1, add_end=True))

        xa = _pad_ids(qa_ids, dev)
        xb = _pad_ids(qb_ids, dev)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            za_u, za_r = encoder(xa, return_raw=True)
            zb_u, zb_r = encoder(xb, return_raw=True)
        loss, met = concept_encoder_loss(za_u, zb_u, za_r, zb_r)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
        opt.step()

        # EMA update of target encoder (I-JEPA style stable concept anchor!)
        decay = 0.995 if step > warmup else 0.98
        with torch.no_grad():
            for p_ema, p in zip(ema_enc.parameters(), encoder.parameters()):
                p_ema.mul_(decay).add_(p, alpha=1.0 - decay)

        if step % 250 == 0 or step == steps:
            el = time.perf_counter() - t0
            row = dict(step=step, loss=round(float(loss.item()), 4), **{k: round(v, 4) for k, v in met.items()}, seconds=round(el, 1))
            curve.append(row)
            print(f"[v9-encoder] step {step}/{steps} loss={row['loss']:.4f} nce={row['nce']:.4f} "
                  f"cos={row['pos_cos']:.3f} top1={row['batch_top1']:.3f} ({el:.0f}s)", flush=True)

    eval_test = evaluate_v9_encoder(ema_enc, tok, te_clusters, dev, max_eval=256)
    eval_human = evaluate_v9_encoder(ema_enc, tok, hum_clusters, dev, max_eval=256) if hum_clusters else {}
    print(f"  -> [v9-encoder TEST] top1={eval_test['top1']:.3f} top5={eval_test['top5']:.3f} "
          f"margin={eval_test['cos_margin']:.3f} eRank={eval_test['effective_rank']:.1f}/{cfg.concept_dim}", flush=True)
    if eval_human:
        print(f"  -> [v9-encoder HUMAN_OOD] top1={eval_human['top1']:.3f} cos_margin={eval_human['cos_margin']:.3f}", flush=True)

    torch.save(dict(
        cfg=cfg.to_dict(),
        encoder=encoder.state_dict(),
        ema_encoder=ema_enc.state_dict(),
        steps=steps,
        seed=seed,
    ), out_dir / "encoder.pt")
    report = dict(
        phase="v9_encoder", seed=seed, steps=steps, params=n_params,
        train_seconds=round(time.perf_counter() - t0, 1),
        cfg=cfg.to_dict(), eval_test=eval_test, eval_human=eval_human, curve=curve,
    )
    (out_dir / "encoder_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# Phase 9.2: Train PredictiveConceptCore W_theta (100% Pure Concept Space!)
# ---------------------------------------------------------------------------

def _preencode_chains(
    ema_enc: ConceptEncoder,
    tok: HybridItalianTokenizer,
    chains: list[dict[str, Any]],
    device: str | torch.device,
) -> tuple[list[torch.Tensor], list[dict[str, Any]]]:
    flat_texts: list[str] = []
    spans: list[tuple[int, int]] = []
    for ch in chains:
        s0 = len(flat_texts)
        flat_texts.extend(ch["steps"])
        spans.append((s0, len(flat_texts)))
    all_z = _encode_texts_batched(ema_enc, tok, flat_texts, device, batch_size=256)  # (N_steps, D) on CPU
    tensors = [all_z[a:b] for a, b in spans]
    return tensors, chains


@torch.no_grad()
def evaluate_v9_core(
    core: PredictiveConceptCore,
    chain_tensors: list[torch.Tensor],
    device: str | torch.device,
    max_eval: int = 192,
    seed: int = 999,
) -> dict[str, Any]:
    """Evaluate pure Next-Concept Prediction on held-out concept trajectories (ZERO tokens!)."""
    if not chain_tensors:
        return dict(n=0, final_cos=0.0, top1_retrieval=0.0, top5_retrieval=0.0, mean_cycles=0.0)
    was_training = core.training
    core.eval()
    rng = random.Random(seed)
    sel = [t for t in chain_tensors if t.size(0) >= 2]
    if len(sel) > max_eval:
        sel = rng.sample(sel, max_eval)

    preds: list[torch.Tensor] = []
    tgts: list[torch.Tensor] = []
    cycles_used: list[int] = []
    for seq in sel:
        # Predict final conceptual answer step from all preceding concept steps!
        c_in = seq[:-1].unsqueeze(0).to(device)      # (1, L-1, D)
        c_hat, _, cyc = core.predict_next_concept(c_in, n_flow_steps=8, deterministic=True)
        preds.append(c_hat.squeeze(0).cpu())
        tgts.append(seq[-1].cpu())
        cycles_used.append(cyc)

    P = torch.stack(preds, dim=0)  # (N, D)
    T = torch.stack(tgts, dim=0)   # (N, D)
    n = P.size(0)
    sim = P @ T.T
    final_cos = float(sim.diag().mean().item())
    labels = torch.arange(n)
    top1 = float((sim.argmax(dim=-1) == labels).float().mean().item())
    k5 = min(5, n)
    top5 = float((sim.topk(k5, dim=-1).indices == labels[:, None]).any(dim=-1).float().mean().item())
    core.train(was_training)
    return dict(
        n=n,
        final_cos=round(final_cos, 4),
        top1_retrieval=round(top1, 4),
        top5_retrieval=round(top5, 4),
        mean_cycles=round(sum(cycles_used) / max(len(cycles_used), 1), 3),
    )


def train_v9_core(
    data_dir: Path,
    enc_ckpt: Path,
    out_dir: Path,
    steps: int = 3500,
    batch_size: int = 64,
    lr: float = 5e-4,
    seed: int = 1,
    device: str | None = None,
) -> dict[str, Any]:
    """Train PredictiveConceptCore W_theta purely in continuous concept space (ZERO next-token loss!)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = dev.startswith("cuda")
    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)

    tok = HybridItalianTokenizer.load(data_dir / "tokenizer.json")
    enc_payload = torch.load(enc_ckpt, map_location="cpu", weights_only=False)
    cfg = ConceptConfig(**enc_payload["cfg"])
    ema_enc = ConceptEncoder(cfg).to(dev).eval().requires_grad_(False)
    ema_enc.load_state_dict(enc_payload["ema_encoder"])

    tr_chains_raw = load_jsonl(data_dir / "chains_train.jsonl")
    te_chains_raw = load_jsonl(data_dir / "chains_test.jsonl")
    hum_path = data_dir / "human_ood.jsonl"
    hum_chains_raw = [r for r in load_jsonl(hum_path) if len(r.get("steps", [])) >= 2] if hum_path.exists() else []

    t_enc0 = time.perf_counter()
    tr_tensors, _ = _preencode_chains(ema_enc, tok, tr_chains_raw, dev)
    te_tensors, _ = _preencode_chains(ema_enc, tok, te_chains_raw, dev)
    hum_tensors, _ = _preencode_chains(ema_enc, tok, hum_chains_raw, dev) if hum_chains_raw else ([], [])
    print(f"[v9-core] Pre-encoded {len(tr_tensors)} train + {len(te_tensors)} test chains into pure concept vectors "
          f"in {time.perf_counter() - t_enc0:.1f}s!", flush=True)

    core = PredictiveConceptCore(cfg).to(dev)
    opt = torch.optim.AdamW(core.parameters(), lr=lr, weight_decay=0.02, betas=(0.9, 0.98))
    rng = random.Random(seed + 9200)
    warmup = max(150, steps // 12)
    t0 = time.perf_counter()
    curve: list[dict[str, float]] = []
    n_params = sum(p.numel() for p in core.parameters())
    print(f"[v9-core s={seed}] params={n_params:,} (ZERO vocab/token params!) loops={cfg.core_loops} "
          f"slots={cfg.n_memory_slots} experts={cfg.core_moe_experts}xtop{cfg.core_moe_top_k} steps={steps} bs={batch_size}", flush=True)

    core.train()
    for step in range(1, steps + 1):
        cur_lr = _cosine_lr(step, steps, lr, warmup)
        for g in opt.param_groups:
            g["lr"] = cur_lr

        batch_seqs = rng.sample(tr_tensors, min(batch_size, len(tr_tensors)))
        max_l = max(s.size(0) for s in batch_seqs)
        B = len(batch_seqs)
        c_pad = torch.zeros((B, max_l, cfg.concept_dim), dtype=torch.float32)
        v_lens = torch.tensor([s.size(0) for s in batch_seqs], dtype=torch.long)
        for i, s in enumerate(batch_seqs):
            c_pad[i, :s.size(0)] = s
        c_pad = c_pad.to(dev)
        v_lens = v_lens.to(dev)

        # Variable thinking depth during training (K in {core_loops, core_loops+1}) -> supports test-time scaling!
        k_loops = cfg.core_loops if rng.random() < 0.75 else (cfg.core_loops + 1)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            loss, met = core.forward_loss(c_pad, v_lens, n_cycles=k_loops)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(core.parameters(), 1.0)
        opt.step()

        if step % 350 == 0 or step == steps:
            el = time.perf_counter() - t0
            row = dict(step=step, loss=round(float(loss.item()), 4), **{k: round(v, 4) for k, v in met.items()}, seconds=round(el, 1))
            curve.append(row)
            print(f"[v9-core] step {step}/{steps} loss={row['loss']:.4f} mse={row['flow_mse']:.4f} "
                  f"c1_cos={row['c1_cos']:.3f} ver_acc={row['verify_acc']:.3f} ({el:.0f}s)", flush=True)

    eval_test = evaluate_v9_core(core, te_tensors, dev, max_eval=192)
    eval_human = evaluate_v9_core(core, hum_tensors, dev, max_eval=192) if hum_tensors else {}
    print(f"  -> [v9-core TEST] final_cos={eval_test['final_cos']:.3f} top1={eval_test['top1_retrieval']:.3f} "
          f"top5={eval_test['top5_retrieval']:.3f} cyc={eval_test['mean_cycles']:.2f}", flush=True)
    if eval_human:
        print(f"  -> [v9-core HUMAN_OOD] final_cos={eval_human['final_cos']:.3f} top1={eval_human['top1_retrieval']:.3f}", flush=True)

    torch.save(dict(cfg=cfg.to_dict(), core=core.state_dict(), steps=steps, seed=seed), out_dir / "core.pt")
    report = dict(
        phase="v9_core", seed=seed, steps=steps, params=n_params,
        train_seconds=round(time.perf_counter() - t0, 1),
        cfg=cfg.to_dict(), eval_test=eval_test, eval_human=eval_human, curve=curve,
    )
    (out_dir / "core_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# Phase 9.3: Train ConceptDecoder D_theta ("Mouth") & End-to-End Concept Eval
# ---------------------------------------------------------------------------

def train_v9_decoder(
    data_dir: Path,
    enc_ckpt: Path,
    core_ckpt: Path | None,
    out_dir: Path,
    steps: int = 3000,
    batch_size: int = 64,
    lr: float = 6e-4,
    concept_noise_std: float = 0.05,
    seed: int = 1,
    device: str | None = None,
) -> dict[str, Any]:
    """Train outer ConceptDecoder D_theta to verbalize concept vectors into Italian / symbols."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = dev.startswith("cuda")
    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)

    tok = HybridItalianTokenizer.load(data_dir / "tokenizer.json")
    enc_payload = torch.load(enc_ckpt, map_location="cpu", weights_only=False)
    cfg = ConceptConfig(**enc_payload["cfg"])
    ema_enc = ConceptEncoder(cfg).to(dev).eval().requires_grad_(False)
    ema_enc.load_state_dict(enc_payload["ema_encoder"])

    tr_clusters = load_jsonl(data_dir / "equivalence_train.jsonl")
    tr_chains = load_jsonl(data_dir / "chains_train.jsonl")
    te_chains = load_jsonl(data_dir / "chains_test.jsonl")

    # Collect unique training propositions/answers and pre-encode their concept vectors!
    all_tr_texts = list(dict.fromkeys(
        [v for c in tr_clusters for v in c["views"]]
        + [s for ch in tr_chains for s in ch["steps"]]
    ))
    all_tr_z = _encode_texts_batched(ema_enc, tok, all_tr_texts, dev, batch_size=256)
    all_tr_ids = [tok.encode(t, add_bos=True, add_end=True) for t in all_tr_texts]

    decoder = ConceptDecoder(cfg).to(dev)
    opt = torch.optim.AdamW(decoder.parameters(), lr=lr, weight_decay=0.02, betas=(0.9, 0.98))
    rng = random.Random(seed + 9300)
    warmup = max(150, steps // 12)
    t0 = time.perf_counter()
    curve: list[dict[str, float]] = []
    n_params = sum(p.numel() for p in decoder.parameters())
    print(f"[v9-decoder s={seed}] params={n_params:,} texts={len(all_tr_texts)} steps={steps} bs={batch_size} noise={concept_noise_std}", flush=True)

    decoder.train()
    n_pool = len(all_tr_texts)
    for step in range(1, steps + 1):
        cur_lr = _cosine_lr(step, steps, lr, warmup)
        for g in opt.param_groups:
            g["lr"] = cur_lr

        idxs = [rng.randrange(n_pool) for _ in range(min(batch_size, n_pool))]
        c_b = all_tr_z[idxs].to(dev)
        if concept_noise_std > 0.0:
            c_b = F.normalize(c_b + concept_noise_std * torch.randn_like(c_b), dim=-1)
        seqs = [all_tr_ids[i] for i in idxs]
        x_in = _pad_ids([s[:-1] for s in seqs], dev)
        y_tgt = _pad_ids([s[1:] for s in seqs], dev)
        y_tgt = y_tgt.masked_fill(y_tgt == PAD, -100)

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            logits = decoder(c_b, x_in)
        loss = F.cross_entropy(logits.float().reshape(-1, cfg.vocab_size), y_tgt.reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1.0)
        opt.step()

        if step % 300 == 0 or step == steps:
            el = time.perf_counter() - t0
            row = dict(step=step, loss=round(float(loss.item()), 4), seconds=round(el, 1))
            curve.append(row)
            print(f"[v9-decoder] step {step}/{steps} loss={row['loss']:.4f} ({el:.0f}s)", flush=True)

    # Quantitative Reconstruction & End-to-End Pure-Concept Reasoning Evaluation!
    #   1) recon_acc: D_theta(E_target(answer_step)) matches expected answer on unseen test chains
    #   2) e2e_answer_acc: Italian Premises -> E_target -> W_theta (pure concept ODE!) -> D_theta -> Italian Answer!
    e2e_samples: list[dict[str, str]] = []
    e2e_human_samples: list[dict[str, str]] = []
    recon_hits, recon_tot = 0, 0
    e2e_hits, e2e_tot = 0, 0
    e2e_by_domain: dict[str, list[int]] = {}
    hum_hits, hum_tot = 0, 0

    def _ans_match(pred_text: str, expected_ans: str) -> bool:
        p = pred_text.strip().lower()
        e = expected_ans.strip().lower().rstrip(".")
        return bool(e) and (e in p)

    wm = ConceptWorldModel(cfg)
    wm.encoder.load_state_dict(enc_payload["ema_encoder"])
    wm.decoder.load_state_dict(decoder.state_dict())
    dec_ev = decoder.eval()

    # Check reconstruction on 96 unseen test final steps
    eval_chains = te_chains[:96]
    if eval_chains:
        tgt_steps = [ch["steps"][-1] for ch in eval_chains]
        tgt_z = _encode_texts_batched(ema_enc, tok, tgt_steps, dev, batch_size=64).to(dev)
        rec_ids = dec_ev.generate_from_concept(tgt_z, max_new=40, use_cache=True)
        for ch, rids in zip(eval_chains, rec_ids):
            recon_tot += 1
            if _ans_match(tok.decode(rids), ch["answer"]):
                recon_hits += 1

    if core_ckpt is not None and core_ckpt.exists():
        core_payload = torch.load(core_ckpt, map_location="cpu", weights_only=False)
        wm.core.load_state_dict(core_payload["core"])
        core_ev = wm.core.to(dev).eval()
        for idx, ch in enumerate(eval_chains):
            c_steps = _encode_texts_batched(ema_enc, tok, ch["steps"][:-1], dev).unsqueeze(0).to(dev)
            c_hat, conf, cyc = core_ev.predict_next_concept(c_steps, n_flow_steps=8, deterministic=True)
            gen_ids = dec_ev.generate_from_concept(c_hat, max_new=40, use_cache=True)[0]
            pred_str = tok.decode(gen_ids)
            ok = _ans_match(pred_str, ch["answer"])
            e2e_tot += 1
            e2e_hits += int(ok)
            e2e_by_domain.setdefault(ch["domain"], []).append(int(ok))
            if idx < 12:
                e2e_samples.append(dict(
                    domain=ch["domain"],
                    ok=str(ok),
                    context=" | ".join(ch["steps"][:-1]),
                    expected=ch["steps"][-1],
                    predicted=pred_str,
                    conf=f"{float(conf.item()):.3f}",
                    cycles=str(cyc),
                ))

        # Also evaluate ALL human_ood.jsonl chains end-to-end!
        hum_path = data_dir / "human_ood.jsonl"
        if hum_path.exists():
            for ch in load_jsonl(hum_path):
                if len(ch.get("steps", [])) < 2:
                    continue
                c_steps = _encode_texts_batched(ema_enc, tok, ch["steps"][:-1], dev).unsqueeze(0).to(dev)
                c_hat, conf, cyc = core_ev.predict_next_concept(c_steps, n_flow_steps=8, deterministic=True)
                gen_ids = dec_ev.generate_from_concept(c_hat, max_new=40, use_cache=True)[0]
                pred_str = tok.decode(gen_ids)
                ok = _ans_match(pred_str, ch["answer"])
                hum_tot += 1
                hum_hits += int(ok)
                e2e_human_samples.append(dict(
                    id=ch.get("id", ""),
                    domain=ch.get("domain", ""),
                    ok=str(ok),
                    expected=ch["steps"][-1],
                    predicted=pred_str,
                    conf=f"{float(conf.item()):.3f}",
                    cycles=str(cyc),
                ))

    recon_acc = round(recon_hits / max(recon_tot, 1), 4)
    e2e_acc = round(e2e_hits / max(e2e_tot, 1), 4)
    hum_acc = round(hum_hits / max(hum_tot, 1), 4) if hum_tot > 0 else 0.0
    dom_acc = {d: round(sum(v) / max(len(v), 1), 4) for d, v in sorted(e2e_by_domain.items())}
    print(f"  -> [v9-decoder EVAL] recon_acc={recon_acc:.3f} ({recon_hits}/{recon_tot}) | "
          f"E2E_test_acc={e2e_acc:.3f} ({e2e_hits}/{e2e_tot}) | E2E_human_ood={hum_acc:.3f} ({hum_hits}/{hum_tot})", flush=True)
    if dom_acc:
        print(f"  -> [v9 E2E by domain] {dom_acc}", flush=True)

    torch.save(dict(
        cfg=cfg.to_dict(),
        world_model=wm.state_dict(),
        steps=steps,
        seed=seed,
    ), out_dir / "world_model.pt")
    report = dict(
        phase="v9_decoder", seed=seed, steps=steps, params=n_params,
        world_model_params=wm.param_breakdown(),
        recon_acc=recon_acc, e2e_test_acc=e2e_acc, e2e_by_domain=dom_acc,
        e2e_human_ood_acc=hum_acc,
        train_seconds=round(time.perf_counter() - t0, 1),
        cfg=cfg.to_dict(), curve=curve, e2e_samples=e2e_samples,
        e2e_human_samples=e2e_human_samples,
    )
    (out_dir / "decoder_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
