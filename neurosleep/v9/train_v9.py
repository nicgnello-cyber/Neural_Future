"""4-Phase Modular Trainer for NeuroSleep v9.4 (Multi-Slot Dual-Stream Concept World Model).

Phase 9.1 (`train_v9_encoder`):
  SONAR-style Joint Multi-Slot Concept Autoencoder + JEPA + Consistent BPE-Dropout + Slot Orthogonality
  Diversity + Global VICReg + Unordered Whole-Word/Number Copy Bank + `BOS_FORMAL` Translation!
  Maps every sentence into `K=3` orthogonal role-specialized concept slots `(B, K, D)` so object,
  location, relation, and operands stay cleanly disentangled even on 100% unseen test words!

Phase 9.2 (`train_v9_core`):
  Freezes `E_target`, pre-encodes clean + BPE-dropout multi-slot trajectories `(L, K, D)`, and trains
  `PredictiveConceptCore W_theta` STRICTLY in continuous concept space (step-causal block attention +
  Looped SparseMoE + 16-slot Conceptual RAM + per-slot Direct JEPA + Rectified Flow + Verify + Stop;
  ZERO vocabulary, ZERO token embeddings, ZERO token loss!).

Phase 9.3 (`train_v9_decoder`):
  Adapts `ConceptDecoder D_theta` (Slot-Selective Bounded-Cosine Copy Pointer + Causal Coverage +
  dual `BOS_TXT` / `BOS_FORMAL` modes) to frozen `E_target` & `W_theta` predictions, then runs
  6 STRICT honest evaluations:
    1. Strict reconstruction (`recon_acc`, `recon_copy_acc`)
    2. Strict 1-step E2E with Unordered Whole-Word Copy Bank (`e2e_test_acc`, `e2e_by_domain`, `e2e_human_ood_acc`)
    3. Strict 1-step E2E WITHOUT Copy Bank (`e2e_pure_nocopy_acc`)
    4. Mathematical Anti-Cheat Ablation (`z_shuffled_ablation_acc`: same word bank, shuffled `c_slots`!)
    5. Autonomous Multi-Step Concept Rollout (`think_until_answer` via `stop_head`, premises-only!)
    6. Zero-Shot Free-Prose -> Formal Formula Translation (`formal_translation_test_acc` on unseen prose & numbers!)
"""
from __future__ import annotations

import copy
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from neurosleep.vocab import END, PAD
from neurosleep.v9.dataset import _num_split, load_jsonl
from neurosleep.v9.model import (
    ConceptConfig,
    ConceptDecoder,
    ConceptEncoder,
    ConceptWorldModel,
    DensePointerBridge,
    PredictiveConceptCore,
    build_unordered_word_bank,
    concept_encoder_loss,
    decode_actions_with_word_bank,
    effective_rank,
    encode_target_with_word_bank,
    flatten_concept_slots,
    slot_diversity_loss,
    vicreg_regularization,
)
from neurosleep.v9.tokenizer import BOS_FORMAL, BOS_TXT, HybridItalianTokenizer

_FORMAL_MATH_PREFIXES = ("somma ", "sottrai ", "moltiplica ", "dividi ", "confronta ", "risolvi ")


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
def _make_word_bank_tensors(
    encoder: ConceptEncoder,
    tok: HybridItalianTokenizer,
    context_steps_batch: list[list[str]],
    device: str | torch.device,
    bpe_dropout: float = 0.0,
    rng: random.Random | None = None,
    word_cache: dict[str, torch.Tensor] | None = None,
    max_words: int = 48,
    include_numbers: bool = True,
) -> tuple[list[list[str]], torch.Tensor, torch.Tensor]:
    """Build padded unordered Whole-Word/Number Copy Bank tensors `(bank_words_batch, word_embs, word_mask)`."""
    banks: list[list[str]] = [
        build_unordered_word_bank(
            steps, base_sym_to_id=tok.base_sym_to_id, max_words=max_words, include_numbers=include_numbers,
        )
        for steps in context_steps_batch
    ]
    B = len(banks)
    M = max(1, max(len(b) for b in banks))
    dim = encoder.cfg.width + encoder.cfg.concept_dim

    use_cache = (word_cache is not None) and (bpe_dropout <= 0.0)
    unique_words: list[str] = []
    seen: set[str] = set()
    for b in banks:
        for w in b:
            if w in seen:
                continue
            if use_cache and w in word_cache:  # type: ignore[operator]
                continue
            seen.add(w)
            unique_words.append(w)

    local_map: dict[str, torch.Tensor] = {}
    if unique_words:
        sub_seqs = [
            tok.encode(w, add_end=True, bpe_dropout=bpe_dropout, rng=rng)
            for w in unique_words
        ]
        sub_pad = _pad_ids(sub_seqs, device)
        use_cuda = str(device).startswith("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            embs = encoder.encode_word_embs(sub_pad).float()
        if use_cache:
            embs_cpu = embs.cpu()
            for w, vec in zip(unique_words, embs_cpu):
                word_cache[w] = vec  # type: ignore[index]
        else:
            for w, vec in zip(unique_words, embs):
                local_map[w] = vec

    word_embs = torch.zeros((B, M, dim), dtype=torch.float32, device=device)
    word_mask = torch.zeros((B, M), dtype=torch.bool, device=device)
    for bi, b in enumerate(banks):
        for wi, w in enumerate(b):
            vec = word_cache[w].to(device) if (use_cache and w in word_cache) else local_map[w]  # type: ignore[index, operator]
            word_embs[bi, wi] = vec
            word_mask[bi, wi] = True
    return banks, word_embs, word_mask


def _norm_text(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"\s+([.,!?;:])", r"\1", s)
    s = re.sub(r"\s+", " ", s)
    return s.rstrip(". ")


def _ans_match_strict(pred_text: str, expected_ans: str) -> bool:
    """Strict word-boundary answer matcher (ZERO substring false positives!)."""
    p = _norm_text(pred_text)
    e = _norm_text(expected_ans)
    if not p or not e:
        return False
    if "risposta:" in p:
        p_ans = p.split("risposta:", 1)[1].strip()
    else:
        p_ans = p
    if p_ans == e:
        return True
    return re.search(rf"(?<![\-0-9a-zà-öø-ÿ]){re.escape(e)}(?![0-9a-zà-öø-ÿ])", p_ans) is not None


_CANONICAL_BIN_RE = re.compile(r"^(?:somma|sottrai|moltiplica|dividi|confronta)\s+-?\d+\s+-?\d+$")


def _build_formal_pairs(
    clusters: list[dict[str, Any]],
    chains: list[dict[str, Any]],
    seed: int = 9399,
) -> list[tuple[str, str]]:
    """Build balanced `(italian_prose_or_infix, canonical_formal_or_non)` pairs strictly from train split!
    Balances ~75% positive math/algebra prose -> formal commands and ~25% negative non-math -> 'non'.
    """
    pos_pairs: list[tuple[str, str]] = []
    neg_pairs: list[tuple[str, str]] = []
    for c in clusters:
        f_txt = c.get("formal", "").strip().lower()
        is_math = f_txt.startswith(_FORMAL_MATH_PREFIXES)
        for v in c.get("views", []):
            v_low = v.strip().lower()
            if is_math:
                # Keep ALL natural Italian prose AND infix forms (`2+2`, `somma 2 + 2`, `sottrai 5 da 12`, `3x+7=34`)!
                if v_low != f_txt and not _CANONICAL_BIN_RE.match(v_low):
                    pos_pairs.append((v, f_txt))
            else:
                if not v_low.startswith(("deduci ", "fallacia ", "logica ", "sillogismo ", "stato ", "causa ")):
                    neg_pairs.append((v, "non"))
    for ch in chains:
        dom = ch.get("domain", "")
        steps = ch.get("steps", [])
        if dom == "algebra_prose" and len(steps) >= 2 and "risolvi " in steps[1].lower():
            f_cmd = steps[1].lower().split("forma simbolica:", 1)[-1].strip()
            pos_pairs.append((steps[0], f_cmd))
        elif dom in (
            "world_state", "causal_prose", "syllogism_prose", "logic_prose",
            "paraphrase_it", "nli_it", "reading_qa_it", "custom_text_it",
        ) and steps:
            neg_pairs.append((steps[0], "non"))
    rng = random.Random(seed)
    target_neg = min(len(neg_pairs), max(1, len(pos_pairs) // 3))
    if len(neg_pairs) > target_neg:
        neg_pairs = rng.sample(neg_pairs, target_neg)
    out = pos_pairs + neg_pairs
    rng.shuffle(out)
    return out


@torch.no_grad()
def _encode_texts_batched(
    encoder: ConceptEncoder,
    tok: HybridItalianTokenizer,
    texts: list[str],
    device: str | torch.device,
    batch_size: int = 128,
    bpe_dropout: float = 0.0,
    word_seeds: list[int | None] | None = None,
) -> torch.Tensor:
    was_training = encoder.training
    encoder.eval()
    use_cuda = str(device).startswith("cuda")
    outs: list[torch.Tensor] = []
    for i in range(0, len(texts), batch_size):
        sub = texts[i:i + batch_size]
        if word_seeds is not None:
            ws_sub = word_seeds[i:i + batch_size]
            chunk = [tok.encode(t, add_end=True, bpe_dropout=bpe_dropout, word_dropout_seed=w) for t, w in zip(sub, ws_sub)]
        else:
            chunk = [tok.encode(t, add_end=True, bpe_dropout=bpe_dropout) for t in sub]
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
    """Evaluate held-out semantic equivalence retrieval + spectral effective rank + slot orthogonality."""
    if not clusters:
        return dict(top1=0.0, top5=0.0, pos_cos=0.0, neg_cos=0.0, cos_margin=0.0, effective_rank=0.0, slot_div=0.0, n=0)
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
    fa = flatten_concept_slots(za)
    fb = flatten_concept_slots(zb)
    n = fa.size(0)
    sim = fa @ fb.T
    diag = sim.diag()
    off_mask = ~torch.eye(n, dtype=torch.bool)
    pos_cos = float(diag.mean().item())
    neg_cos = float(sim[off_mask].mean().item()) if n > 1 else 0.0
    labels = torch.arange(n)
    top1 = float((sim.argmax(dim=-1) == labels).float().mean().item())
    k5 = min(5, n)
    top5 = float((sim.topk(k5, dim=-1).indices == labels[:, None]).any(dim=-1).float().mean().item())
    erank = effective_rank(torch.cat((za, zb), dim=0))
    sdiv = float(slot_diversity_loss(torch.cat((za, zb), dim=0)).item())
    return dict(
        n=n,
        top1=round(top1, 4),
        top5=round(top5, 4),
        pos_cos=round(pos_cos, 4),
        neg_cos=round(neg_cos, 4),
        cos_margin=round(pos_cos - neg_cos, 4),
        effective_rank=round(erank, 2),
        slot_div=round(sdiv, 4),
    )


@torch.no_grad()
def evaluate_formal_translation(
    encoder: ConceptEncoder,
    decoder: ConceptDecoder,
    tok: HybridItalianTokenizer,
    te_clusters: list[dict[str, Any]],
    device: str | torch.device,
    max_eval: int = 120,
    word_cache: dict[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Evaluate zero-shot free-prose Italian -> canonical formal command (`BOS_FORMAL`) on held-out test clusters!"""
    math_items = [
        c for c in te_clusters
        if c.get("formal", "").strip().lower().startswith(_FORMAL_MATH_PREFIXES)
    ]
    non_math = [
        c for c in te_clusters
        if not c.get("formal", "").strip().lower().startswith(_FORMAL_MATH_PREFIXES)
    ]
    eval_math = math_items[:max_eval]
    eval_non = non_math[:max(20, max_eval // 4)]

    m_hits, m_tot = 0, 0
    nm_hits, nm_tot = 0, 0
    samples: list[dict[str, str]] = []
    dec_ev = decoder.eval()

    for idx, c in enumerate(eval_math):
        prose_views = [v for v in c["views"] if not v.strip().lower().startswith(_FORMAL_MATH_PREFIXES)]
        if not prose_views:
            continue
        prose = prose_views[0]
        expected = _norm_text(c["formal"])
        z = _encode_texts_batched(encoder, tok, [prose], device).to(device)
        b_list, w_embs, w_mask = _make_word_bank_tensors(encoder, tok, [[prose]], device, word_cache=word_cache)
        g_ids = dec_ev.generate_from_concept(
            z, max_new=24, use_cache=True, word_embs=w_embs, word_mask=w_mask, start_tok=BOS_FORMAL,
        )[0]
        pred = _norm_text(decode_actions_with_word_bank(g_ids, b_list[0], tok))
        # Commutative equivalence for somma/moltiplica (`somma b a` == `somma a b`)
        ok = (pred == expected)
        if not ok and expected.startswith(("somma ", "moltiplica ")):
            ep = expected.split()
            pp = pred.split()
            if len(ep) == 3 and len(pp) == 3 and ep[0] == pp[0] and {ep[1], ep[2]} == {pp[1], pp[2]}:
                ok = True
        m_tot += 1
        m_hits += int(ok)
        if idx < 10:
            samples.append(dict(prose=prose, expected=expected, predicted=pred, ok=str(ok)))

    for c in eval_non:
        prose = c["views"][0]
        z = _encode_texts_batched(encoder, tok, [prose], device).to(device)
        b_list, w_embs, w_mask = _make_word_bank_tensors(encoder, tok, [[prose]], device, word_cache=word_cache)
        g_ids = dec_ev.generate_from_concept(
            z, max_new=12, use_cache=True, word_embs=w_embs, word_mask=w_mask, start_tok=BOS_FORMAL,
        )[0]
        pred = _norm_text(decode_actions_with_word_bank(g_ids, b_list[0], tok))
        nm_tot += 1
        nm_hits += int(pred == "non" or not pred.startswith(_FORMAL_MATH_PREFIXES))

    return dict(
        math_exact_acc=round(m_hits / max(m_tot, 1), 4),
        math_n=m_tot,
        non_math_reject_acc=round(nm_hits / max(nm_tot, 1), 4),
        non_math_n=nm_tot,
        samples=samples,
    )


# ---------------------------------------------------------------------------
# Phase 9.1: Multi-Slot High-Rank SONAR Encoder + Slot-Selective Copy Decoder
# ---------------------------------------------------------------------------

def train_v9_encoder(
    data_dir: Path,
    out_dir: Path,
    steps: int = 3000,
    batch_size: int = 64,
    lr: float = 6e-4,
    bpe_dropout: float = 0.25,
    seed: int = 1,
    cfg_overrides: dict[str, Any] | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """SONAR Multi-Slot Concept Autoencoder + JEPA + Global VICReg + Slot Orthogonality + BOS_FORMAL translation!"""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = dev.startswith("cuda")
    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)

    tok = HybridItalianTokenizer.load(data_dir / "tokenizer.json")
    tr_clusters = load_jsonl(data_dir / "equivalence_train.jsonl")
    te_clusters = load_jsonl(data_dir / "equivalence_test.jsonl")
    tr_chains = load_jsonl(data_dir / "chains_train.jsonl")
    te_chains = load_jsonl(data_dir / "chains_test.jsonl")
    hum_path = data_dir / "human_ood.jsonl"
    hum_clusters = load_jsonl(hum_path) if hum_path.exists() else []
    formal_pairs = _build_formal_pairs(tr_clusters, tr_chains)

    cfg_kw = dict(vocab_size=tok.vocab_size)
    if cfg_overrides:
        cfg_kw.update(cfg_overrides)
    cfg = ConceptConfig(**cfg_kw)
    encoder = ConceptEncoder(cfg).to(dev)
    decoder = ConceptDecoder(cfg).to(dev)
    ema_enc = copy.deepcopy(encoder).eval().requires_grad_(False)
    opt = torch.optim.AdamW(
        list(encoder.parameters()) + list(decoder.parameters()),
        lr=lr, weight_decay=0.02, betas=(0.9, 0.98),
    )

    rng = random.Random(seed + 9100)
    warmup = max(150, steps // 12)
    t0 = time.perf_counter()
    curve: list[dict[str, float]] = []
    n_enc_p = sum(p.numel() for p in encoder.parameters())
    n_dec_p = sum(p.numel() for p in decoder.parameters())
    print(f"[v9.4-encoder SONAR s={seed}] enc={n_enc_p:,} dec={n_dec_p:,} vocab={cfg.vocab_size} "
          f"slots={cfg.n_concept_slots}x{cfg.concept_dim} bpe_drop={bpe_dropout} formal_pairs={len(formal_pairs)} steps={steps}",
          flush=True)

    encoder.train()
    decoder.train()
    n_tr_ch = len(tr_chains)
    n_fp = len(formal_pairs)
    for step in range(1, steps + 1):
        cur_lr = _cosine_lr(step, steps, lr, warmup)
        for g in opt.param_groups:
            g["lr"] = cur_lr

        # 1. JEPA cross-view equivalence batch (50% consistent BPE-dropout)
        chosen = rng.sample(tr_clusters, min(batch_size, len(tr_clusters)))
        qa_ids: list[list[int]] = []
        qb_ids: list[list[int]] = []
        qa_dec: list[list[int]] = []
        for c in chosen:
            v0, v1 = rng.sample(c["views"], 2)
            dp_a = bpe_dropout if rng.random() < 0.50 else 0.0
            dp_b = bpe_dropout if rng.random() < 0.50 else 0.0
            ws_a = rng.randrange(1, 2**30) if dp_a > 0.0 else None
            ws_b = rng.randrange(1, 2**30) if dp_b > 0.0 else None
            qa_ids.append(tok.encode(v0, add_end=True, bpe_dropout=dp_a, word_dropout_seed=ws_a))
            qb_ids.append(tok.encode(v1, add_end=True, bpe_dropout=dp_b, word_dropout_seed=ws_b))
            qa_dec.append(tok.encode(v0, add_bos=True, add_end=True))

        # 2. Chain-step autoencoding (50% Whole-Word Copy Bank, 30% pure, 20% BOS_FORMAL prose->formula!)
        mode_s = step % 5
        st_enc: list[list[int]] = []
        word_embs = word_mask = None
        if mode_s == 4 and n_fp > 0:
            # BOS_FORMAL mode: Italian prose -> canonical formal v7/v8 command (or "non")!
            fp_batch = [formal_pairs[rng.randrange(n_fp)] for _ in range(min(batch_size, n_fp))]
            ctx_batch = [[p[0]] for p in fp_batch]
            for prose, _ in fp_batch:
                dp_s = bpe_dropout if rng.random() < 0.40 else 0.0
                st_enc.append(tok.encode(prose, add_end=True, bpe_dropout=dp_s, rng=rng))
            if cfg.use_copy_pointer:
                banks, word_embs, word_mask = _make_word_bank_tensors(
                    encoder, tok, ctx_batch, dev, bpe_dropout=(bpe_dropout if rng.random() < 0.30 else 0.0), rng=rng,
                )
                st_dec = [
                    encode_target_with_word_bank(ftxt, b, tok, add_bos=True, start_tok=BOS_FORMAL, add_end=True)
                    for (_, ftxt), b in zip(fp_batch, banks)
                ]
            else:
                st_dec = [[BOS_FORMAL] + tok.encode(ftxt, add_end=True) for _, ftxt in fp_batch]
        else:
            use_copy_this_step = (mode_s in (0, 2, 3)) and cfg.use_copy_pointer
            st_txts: list[str] = []
            ctx_batch = []
            for _ in range(min(batch_size, n_tr_ch)):
                ch = tr_chains[rng.randrange(n_tr_ch)]
                steps_list = ch["steps"]
                t_idx = (len(steps_list) - 1) if (len(steps_list) >= 2 and rng.random() < 0.65) else rng.randrange(len(steps_list))
                dp_s = bpe_dropout if rng.random() < 0.55 else 0.0
                ws_s = rng.randrange(1, 2**30) if dp_s > 0.0 else None
                t_txt = steps_list[t_idx]
                st_txts.append(t_txt)
                st_enc.append(tok.encode(t_txt, add_end=True, bpe_dropout=dp_s, word_dropout_seed=ws_s))
                if use_copy_this_step:
                    ctx_batch.append(steps_list[:t_idx] if t_idx > 0 else [t_txt])
            if use_copy_this_step:
                bank_dp = bpe_dropout if rng.random() < 0.35 else 0.0
                banks, word_embs, word_mask = _make_word_bank_tensors(
                    encoder, tok, ctx_batch, dev, bpe_dropout=bank_dp, rng=rng,
                )
                st_dec = [
                    encode_target_with_word_bank(txt, b, tok, add_bos=True, start_tok=BOS_TXT, add_end=True)
                    for txt, b in zip(st_txts, banks)
                ]
            else:
                st_dec = [tok.encode(txt, add_bos=True, add_end=True) for txt in st_txts]

        xa = _pad_ids(qa_ids, dev)
        xb = _pad_ids(qb_ids, dev)
        x_st = _pad_ids(st_enc, dev)

        dec_a_in = _pad_ids([s[:-1] for s in qa_dec], dev)
        dec_a_tg = _pad_ids([s[1:] for s in qa_dec], dev)
        dec_a_tg = dec_a_tg.masked_fill(dec_a_tg == PAD, -100)

        dec_s_in = _pad_ids([s[:-1] for s in st_dec], dev)
        dec_s_tg = _pad_ids([s[1:] for s in st_dec], dev)
        dec_s_tg = dec_s_tg.masked_fill(dec_s_tg == PAD, -100)

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            za_u, za_r = encoder(xa, return_raw=True)
            zb_u, zb_r = encoder(xb, return_raw=True)
            zs_u, zs_r = encoder(x_st, return_raw=True)

            za_noisy = F.normalize(za_u + 0.02 * torch.randn_like(za_u), dim=-1)
            zs_noisy = F.normalize(zs_u + 0.02 * torch.randn_like(zs_u), dim=-1)
            lp_a = decoder.log_probs(za_noisy, dec_a_in)
            lp_s = decoder.log_probs(zs_noisy, dec_s_in, word_embs=word_embs, word_mask=word_mask)

        jepa_l, met = concept_encoder_loss(za_u, zb_u, za_r, zb_r, tau=0.10, var_weight=0.0, cov_weight=0.0, slot_div_weight=0.0)
        all_raw = torch.cat((za_r, zb_r, zs_r), dim=0)
        all_u = torch.cat((za_u, zb_u, zs_u), dim=0)
        g_var, g_cov = vicreg_regularization(all_raw)
        g_sdiv = slot_diversity_loss(all_u)
        vic_l = 0.50 * g_var + 0.25 * g_cov + 0.30 * g_sdiv
        met["var"] = float(g_var.item())
        met["cov"] = float(g_cov.item())
        met["slot_div"] = float(g_sdiv.item())

        rec_a = F.nll_loss(lp_a.float().reshape(-1, lp_a.size(-1)), dec_a_tg.reshape(-1), ignore_index=-100)
        rec_s = F.nll_loss(lp_s.float().reshape(-1, lp_s.size(-1)), dec_s_tg.reshape(-1), ignore_index=-100)
        rec_l = 0.45 * rec_a + 0.55 * rec_s
        loss = rec_l + 0.35 * jepa_l + vic_l
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(decoder.parameters()), 1.0)
        opt.step()

        decay = 0.995 if step > warmup else 0.98
        with torch.no_grad():
            for p_ema, p in zip(ema_enc.parameters(), encoder.parameters()):
                p_ema.mul_(decay).add_(p, alpha=1.0 - decay)

        if step % 300 == 0 or step == steps:
            el = time.perf_counter() - t0
            er_batch = effective_rank(all_u)
            row = dict(
                step=step, loss=round(float(loss.item()), 4), rec=round(float(rec_l.item()), 4),
                erank=round(er_batch, 1),
                **{k: round(v, 4) for k, v in met.items()}, seconds=round(el, 1),
            )
            curve.append(row)
            print(f"[v9.4-encoder] step {step}/{steps} loss={row['loss']:.4f} rec={row['rec']:.4f} "
                  f"nce={row['nce']:.4f} cos={row['pos_cos']:.3f} sdiv={row['slot_div']:.3f} eRank={row['erank']:.1f} ({el:.0f}s)",
                  flush=True)

    # Evaluate held-out concept alignment, multi-slot reconstruction, AND BOS_FORMAL translation!
    eval_test = evaluate_v9_encoder(ema_enc, tok, te_clusters, dev, max_eval=256)
    eval_human = evaluate_v9_encoder(ema_enc, tok, hum_clusters, dev, max_eval=256) if hum_clusters else {}
    rec_hits, rec_copy_hits, rec_tot = 0, 0, 0
    dec_ev = decoder.eval()
    eval_ch = te_chains[:96]
    if eval_ch:
        tgt_steps = [ch["steps"][-1] for ch in eval_ch]
        tgt_z = _encode_texts_batched(ema_enc, tok, tgt_steps, dev, batch_size=64).to(dev)
        rec_ids = dec_ev.generate_from_concept(tgt_z, max_new=40, use_cache=True)
        banks, w_embs, w_mask = _make_word_bank_tensors(ema_enc, tok, [ch["steps"][:-1] for ch in eval_ch], dev)
        rec_copy_ids = dec_ev.generate_from_concept(
            tgt_z, max_new=40, use_cache=True, word_embs=w_embs, word_mask=w_mask,
        )
        for ch, rids, rcids, bwords in zip(eval_ch, rec_ids, rec_copy_ids, banks):
            rec_tot += 1
            if _ans_match_strict(tok.decode(rids), ch["answer"]):
                rec_hits += 1
            if _ans_match_strict(decode_actions_with_word_bank(rcids, bwords, tok), ch["answer"]):
                rec_copy_hits += 1
    recon_test_acc = round(rec_hits / max(rec_tot, 1), 4)
    recon_copy_acc = round(rec_copy_hits / max(rec_tot, 1), 4)
    eval_test["recon_answer_acc"] = recon_test_acc
    eval_test["recon_copy_answer_acc"] = recon_copy_acc
    eval_formal = evaluate_formal_translation(ema_enc, dec_ev, tok, te_clusters, dev, max_eval=80)
    eval_test["formal_math_exact"] = eval_formal["math_exact_acc"]

    print(f"  -> [v9.4-encoder TEST] top1={eval_test['top1']:.3f} top5={eval_test['top5']:.3f} "
          f"margin={eval_test['cos_margin']:.3f} sdiv={eval_test['slot_div']:.3f} eRank={eval_test['effective_rank']:.1f}/{cfg.concept_dim} "
          f"recon={recon_test_acc:.3f} recon_word_copy={recon_copy_acc:.3f} formal={eval_formal['math_exact_acc']:.3f}", flush=True)
    if eval_human:
        print(f"  -> [v9.4-encoder HUMAN_OOD] top1={eval_human['top1']:.3f} cos_margin={eval_human['cos_margin']:.3f}", flush=True)

    torch.save(dict(
        cfg=cfg.to_dict(),
        encoder=encoder.state_dict(),
        ema_encoder=ema_enc.state_dict(),
        decoder=decoder.state_dict(),
        steps=steps,
        seed=seed,
    ), out_dir / "encoder.pt")
    report = dict(
        phase="v9_encoder", seed=seed, steps=steps, params=n_enc_p, dec_params=n_dec_p,
        train_seconds=round(time.perf_counter() - t0, 1),
        cfg=cfg.to_dict(), eval_test=eval_test, eval_human=eval_human, eval_formal=eval_formal, curve=curve,
    )
    (out_dir / "encoder_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# Phase 9.2: Train PredictiveConceptCore W_theta (100% Pure Multi-Slot Concept Space!)
# ---------------------------------------------------------------------------

def _preencode_chains(
    ema_enc: ConceptEncoder,
    tok: HybridItalianTokenizer,
    chains: list[dict[str, Any]],
    device: str | torch.device,
    bpe_dropout: float = 0.0,
    seed_offset: int = 0,
) -> tuple[list[torch.Tensor], list[dict[str, Any]]]:
    flat_texts: list[str] = []
    flat_seeds: list[int | None] = []
    spans: list[tuple[int, int]] = []
    for idx, ch in enumerate(chains):
        s0 = len(flat_texts)
        ws = (seed_offset + idx * 1315423911) & 0x3FFFFFFF if bpe_dropout > 0.0 else None
        flat_texts.extend(ch["steps"])
        flat_seeds.extend([ws] * len(ch["steps"]))
        spans.append((s0, len(flat_texts)))
    all_z = _encode_texts_batched(
        ema_enc, tok, flat_texts, device, batch_size=128,
        bpe_dropout=bpe_dropout, word_seeds=flat_seeds if bpe_dropout > 0.0 else None,
    )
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
    """Evaluate pure Multi-Slot Next-Concept Prediction + Stop Head on held-out trajectories (ZERO tokens!)."""
    if not chain_tensors:
        return dict(n=0, final_cos=0.0, top1_retrieval=0.0, top5_retrieval=0.0, mean_cycles=0.0, stop_final_acc=0.0)
    was_training = core.training
    core.eval()
    rng = random.Random(seed)
    sel = [t for t in chain_tensors if t.size(0) >= 2]
    if len(sel) > max_eval:
        sel = rng.sample(sel, max_eval)

    preds: list[torch.Tensor] = []
    tgts: list[torch.Tensor] = []
    cycles_used: list[int] = []
    stop_hits = 0
    for seq in sel:
        c_in = seq[:-1].unsqueeze(0).to(device)
        c_hat, _, cyc = core.predict_next_concept(c_in, n_flow_steps=8, deterministic=True)
        h_last = core.encode_context(c_in, n_cycles=cyc)[:, -1]
        if float(torch.sigmoid(core.stop_logit(h_last, c_hat)).item()) >= 0.5:
            stop_hits += 1
        preds.append(c_hat.squeeze(0).cpu())
        tgts.append(seq[-1].cpu())
        cycles_used.append(cyc)

    P = flatten_concept_slots(torch.stack(preds, dim=0))
    T = flatten_concept_slots(torch.stack(tgts, dim=0))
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
        stop_final_acc=round(stop_hits / max(n, 1), 4),
        mean_cycles=round(sum(cycles_used) / max(len(cycles_used), 1), 3),
    )


def train_v9_core(
    data_dir: Path,
    enc_ckpt: Path,
    out_dir: Path,
    steps: int = 5000,
    batch_size: int = 64,
    lr: float = 5e-4,
    bpe_dropout: float = 0.25,
    seed: int = 1,
    device: str | None = None,
) -> dict[str, Any]:
    """Train Multi-Slot PredictiveConceptCore W_theta purely in continuous concept space (ZERO tokens!)."""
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
    tr_clean, _ = _preencode_chains(ema_enc, tok, tr_chains_raw, dev, bpe_dropout=0.0)
    tr_bpe, _ = _preencode_chains(ema_enc, tok, tr_chains_raw, dev, bpe_dropout=bpe_dropout, seed_offset=seed * 7919)
    tr_tensors = tr_clean + tr_bpe
    te_tensors, _ = _preencode_chains(ema_enc, tok, te_chains_raw, dev, bpe_dropout=0.0)
    hum_tensors, _ = _preencode_chains(ema_enc, tok, hum_chains_raw, dev) if hum_chains_raw else ([], [])
    print(f"[v9.4-core] Pre-encoded {len(tr_clean)} clean + {len(tr_bpe)} BPE-drop train & {len(te_tensors)} test chains "
          f"(slots={cfg.n_concept_slots}x{cfg.concept_dim}) in {time.perf_counter() - t_enc0:.1f}s!", flush=True)

    core = PredictiveConceptCore(cfg).to(dev)
    opt = torch.optim.AdamW(core.parameters(), lr=lr, weight_decay=0.02, betas=(0.9, 0.98))
    rng = random.Random(seed + 9200)
    warmup = max(200, steps // 14)
    t0 = time.perf_counter()
    curve: list[dict[str, float]] = []
    n_params = sum(p.numel() for p in core.parameters())
    print(f"[v9.4-core s={seed}] params={n_params:,} (ZERO vocab/token params!) slots={cfg.n_concept_slots} loops={cfg.core_loops} "
          f"ram={cfg.n_memory_slots} experts={cfg.core_moe_experts}xtop{cfg.core_moe_top_k} steps={steps} bs={batch_size}", flush=True)

    core.train()
    tail_shape = tr_tensors[0].shape[1:]  # (K, D) or (D,)
    for step in range(1, steps + 1):
        cur_lr = _cosine_lr(step, steps, lr, warmup)
        for g in opt.param_groups:
            g["lr"] = cur_lr

        batch_seqs = rng.sample(tr_tensors, min(batch_size, len(tr_tensors)))
        max_l = max(s.size(0) for s in batch_seqs)
        B = len(batch_seqs)
        c_pad = torch.zeros((B, max_l) + tail_shape, dtype=torch.float32)
        v_lens = torch.tensor([s.size(0) for s in batch_seqs], dtype=torch.long)
        for i, s in enumerate(batch_seqs):
            c_pad[i, :s.size(0)] = s
        c_pad = c_pad.to(dev)
        v_lens = v_lens.to(dev)

        k_loops = cfg.core_loops if rng.random() < 0.75 else (cfg.core_loops + 1)
        r_prob = 0.25 if step > warmup else 0.0
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            loss, met = core.forward_loss(c_pad, v_lens, n_cycles=k_loops, rollout_prob=r_prob, stop_weight=0.15)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(core.parameters(), 1.0)
        opt.step()

        if step % 500 == 0 or step == steps:
            el = time.perf_counter() - t0
            row = dict(step=step, loss=round(float(loss.item()), 4), **{k: round(v, 4) for k, v in met.items()}, seconds=round(el, 1))
            curve.append(row)
            print(f"[v9.4-core] step {step}/{steps} loss={row['loss']:.4f} dir_cos={row.get('dir_cos', 0):.3f} "
                  f"c_nce={row.get('c_nce', 0):.3f} mse={row['flow_mse']:.4f} ver={row['verify_acc']:.3f} "
                  f"stop={row.get('stop_acc', 0):.3f} ({el:.0f}s)", flush=True)

    eval_test = evaluate_v9_core(core, te_tensors, dev, max_eval=192)
    eval_human = evaluate_v9_core(core, hum_tensors, dev, max_eval=192) if hum_tensors else {}
    print(f"  -> [v9.4-core TEST] final_cos={eval_test['final_cos']:.3f} top1={eval_test['top1_retrieval']:.3f} "
          f"top5={eval_test['top5_retrieval']:.3f} stop={eval_test['stop_final_acc']:.3f} cyc={eval_test['mean_cycles']:.2f}", flush=True)
    if eval_human:
        print(f"  -> [v9.4-core HUMAN_OOD] final_cos={eval_human['final_cos']:.3f} top1={eval_human['top1_retrieval']:.3f} "
              f"stop={eval_human['stop_final_acc']:.3f}", flush=True)

    torch.save(dict(cfg=cfg.to_dict(), core=core.state_dict(), steps=steps, seed=seed), out_dir / "core.pt")
    report = dict(
        phase="v9_core", seed=seed, steps=steps, params=n_params,
        train_seconds=round(time.perf_counter() - t0, 1),
        cfg=cfg.to_dict(), eval_test=eval_test, eval_human=eval_human, curve=curve,
    )
    (out_dir / "core_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# Phase 9.3: Adapt Multi-Slot ConceptDecoder D_theta + 6 Strict Evaluations
# ---------------------------------------------------------------------------

def _premise_prefix_steps(ch: dict[str, Any]) -> list[str]:
    dom = ch.get("domain", "")
    steps = ch["steps"]
    if dom == "world_state":
        return steps[:-1]
    if dom == "causal_prose":
        return steps[:-2] if len(steps) >= 5 else steps[:-1]
    if dom == "syllogism_prose":
        prems = [s for s in steps[:-1] if s.startswith("Premessa")]
        return prems if prems else steps[:-1]
    if dom == "logic_prose":
        prems = [s for s in steps[:-1] if s.startswith(("Regola", "Fatto"))]
        return prems if prems else steps[:-1]
    if dom == "algebra_prose":
        return steps[:2] if len(steps) >= 4 else steps[:-1]
    if dom == "arith_prose":
        prems = [s for s in steps[:-1] if not s.startswith("Stato ")]
        return prems if prems else steps[:-1]
    if dom == "gsm8k_it":
        return steps[:1]
    return steps[:-1]


def train_v9_decoder(
    data_dir: Path,
    enc_ckpt: Path,
    core_ckpt: Path | None,
    out_dir: Path,
    steps: int = 3000,
    batch_size: int = 64,
    lr: float = 3.5e-4,
    concept_noise_std: float = 0.03,
    bpe_dropout: float = 0.25,
    seed: int = 1,
    device: str | None = None,
) -> dict[str, Any]:
    """Adapt Multi-Slot ConceptDecoder D_theta (BOS_TXT + BOS_FORMAL + Slot-Selective Whole-Word Copy Bank),
    and run 6 strict evaluations (recon, E2E copy, E2E pure, z-shuffled anti-cheat, autonomous rollout, formal translation).
    """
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

    decoder = ConceptDecoder(cfg).to(dev)
    if "decoder" in enc_payload:
        dec_sd = enc_payload["decoder"]
        own_sd = decoder.state_dict()
        matched = {k: v for k, v in dec_sd.items() if k in own_sd and own_sd[k].shape == v.shape}
        decoder.load_state_dict(matched, strict=False)
        print(f"[v9.4-decoder] Warm-started {len(matched)}/{len(own_sd)} tensors from Phase 9.1 decoder!", flush=True)

    core_frozen: PredictiveConceptCore | None = None
    if core_ckpt is not None and core_ckpt.exists():
        core_payload = torch.load(core_ckpt, map_location="cpu", weights_only=False)
        core_frozen = PredictiveConceptCore(cfg).to(dev).eval().requires_grad_(False)
        core_frozen.load_state_dict(core_payload["core"])

    tr_clusters = load_jsonl(data_dir / "equivalence_train.jsonl")
    te_clusters = load_jsonl(data_dir / "equivalence_test.jsonl")
    tr_chains = load_jsonl(data_dir / "chains_train.jsonl")
    te_chains = load_jsonl(data_dir / "chains_test.jsonl")

    all_tr_texts = list(dict.fromkeys(
        [v for c in tr_clusters for v in c["views"]]
        + [s for ch in tr_chains for s in ch["steps"]]
    ))
    rng_pool = random.Random(seed + 9301)
    if len(all_tr_texts) > 60000:
        all_tr_texts = rng_pool.sample(all_tr_texts, 60000)
    all_tr_z = _encode_texts_batched(ema_enc, tok, all_tr_texts, dev, batch_size=128)
    all_tr_ids = [tok.encode(t, add_bos=True, add_end=True) for t in all_tr_texts]

    sub_enc_ch = tr_chains[:6000]
    sub_enc_tgt_z = _encode_texts_batched(ema_enc, tok, [ch["steps"][-1] for ch in sub_enc_ch], dev, batch_size=128)

    # Pre-encode balanced BOS_FORMAL prose->formal pairs (75% math, 25% non-math reject)
    rng_fp = random.Random(seed + 9399)
    all_fp = _build_formal_pairs(tr_clusters, tr_chains, seed=seed + 9399)
    if len(all_fp) > 22000:
        all_fp = rng_fp.sample(all_fp, 22000)
    fp_z = _encode_texts_batched(ema_enc, tok, [p[0] for p in all_fp], dev, batch_size=128) if all_fp else None

    pred_z_pool: torch.Tensor | None = None
    pred_txt_pool: list[str] = []
    pred_ctx_pool: list[list[str]] = []

    if core_frozen is not None:
        sub_clean = tr_chains[:6000]
        sub_bpe = tr_chains[:3000]
        tr_ch_clean, _ = _preencode_chains(ema_enc, tok, sub_clean, dev, bpe_dropout=0.0)
        tr_ch_bpe, _ = _preencode_chains(ema_enc, tok, sub_bpe, dev, bpe_dropout=bpe_dropout, seed_offset=seed * 104729)
        tail_sh = tr_ch_clean[0].shape[1:]

        def _predict_batch_pool(z_list: list[torch.Tensor]) -> torch.Tensor:
            pz_out: list[torch.Tensor] = []
            with torch.no_grad():
                for i in range(0, len(z_list), 64):
                    grp = z_list[i:i + 64]
                    ml = max(s.size(0) - 1 for s in grp)
                    cb = torch.zeros((len(grp), ml) + tail_sh, dtype=torch.float32, device=dev)
                    lens = torch.tensor([s.size(0) - 1 for s in grp], dtype=torch.long, device=dev)
                    pad_m = torch.arange(ml, device=dev)[None, :] >= lens[:, None]
                    for j, s in enumerate(grp):
                        cb[j, :s.size(0) - 1] = s[:-1].to(dev)
                    h_ctx = core_frozen.encode_context(cb, n_cycles=cfg.core_loops, pad_mask=pad_m)
                    last_h = h_ctx[torch.arange(len(grp), device=dev), lens - 1]
                    c_dir = F.normalize(core_frozen.direct_head(last_h.float()), dim=-1)
                    pz_out.append(c_dir.cpu())
            return torch.cat(pz_out, dim=0)

        pz_clean = _predict_batch_pool(tr_ch_clean)
        pz_bpe = _predict_batch_pool(tr_ch_bpe)
        pred_z_pool = torch.cat((pz_clean, pz_bpe), dim=0)
        for ch in sub_clean + sub_bpe:
            pred_txt_pool.append(ch["steps"][-1])
            pred_ctx_pool.append(ch["steps"][:-1])
        print(f"[v9.4-decoder] Pre-computed {len(pred_txt_pool)} frozen W_theta predictions + {len(all_fp)} BOS_FORMAL pairs!", flush=True)

    word_cache: dict[str, torch.Tensor] = {}
    word_cache_bpe: dict[str, torch.Tensor] = {}
    opt = torch.optim.AdamW(decoder.parameters(), lr=lr, weight_decay=0.02, betas=(0.9, 0.98))
    rng = random.Random(seed + 9300)
    warmup = max(150, steps // 12)
    t0 = time.perf_counter()
    curve: list[dict[str, float]] = []
    n_params = sum(p.numel() for p in decoder.parameters())
    print(f"[v9.4-decoder s={seed}] params={n_params:,} slots={cfg.n_concept_slots} texts={len(all_tr_texts)} steps={steps} bs={batch_size}", flush=True)

    decoder.train()
    n_pool = len(all_tr_texts)
    n_pred = len(pred_txt_pool)
    n_ech = len(sub_enc_ch)
    n_fp = len(all_fp)
    for step in range(1, steps + 1):
        cur_lr = _cosine_lr(step, steps, lr, warmup)
        for g in opt.param_groups:
            g["lr"] = cur_lr

        word_embs = word_mask = None
        mode = step % 6
        if pred_z_pool is not None and n_pred > 0 and mode in (0, 2):
            idxs = [rng.randrange(n_pred) for _ in range(min(batch_size, n_pred))]
            c_b = pred_z_pool[idxs].to(dev)
            if cfg.use_copy_pointer:
                use_bpe = rng.random() < 0.25
                banks, word_embs, word_mask = _make_word_bank_tensors(
                    ema_enc, tok, [pred_ctx_pool[i] for i in idxs], dev,
                    bpe_dropout=(bpe_dropout if use_bpe and not word_cache_bpe else 0.0),
                    rng=rng, word_cache=(word_cache_bpe if use_bpe else word_cache),
                )
                seqs = [encode_target_with_word_bank(pred_txt_pool[i], b, tok, start_tok=BOS_TXT) for i, b in zip(idxs, banks)]
            else:
                seqs = [tok.encode(pred_txt_pool[i], add_bos=True, add_end=True) for i in idxs]
        elif mode == 1 and cfg.use_copy_pointer and n_ech > 0:
            idxs = [rng.randrange(n_ech) for _ in range(min(batch_size, n_ech))]
            c_b = sub_enc_tgt_z[idxs].to(dev)
            if concept_noise_std > 0.0:
                c_b = F.normalize(c_b + concept_noise_std * torch.randn_like(c_b), dim=-1)
            use_bpe = rng.random() < 0.25
            banks, word_embs, word_mask = _make_word_bank_tensors(
                ema_enc, tok, [sub_enc_ch[i]["steps"][:-1] for i in idxs], dev,
                bpe_dropout=(bpe_dropout if use_bpe and not word_cache_bpe else 0.0),
                rng=rng, word_cache=(word_cache_bpe if use_bpe else word_cache),
            )
            seqs = [encode_target_with_word_bank(sub_enc_ch[i]["steps"][-1], b, tok, start_tok=BOS_TXT) for i, b in zip(idxs, banks)]
        elif mode in (3, 5) and fp_z is not None and n_fp > 0:
            # 33% of steps: BOS_FORMAL free-prose/infix Italian -> canonical v7/v8 formal command (with operand copy!)
            idxs = [rng.randrange(n_fp) for _ in range(min(batch_size, n_fp))]
            c_b = fp_z[idxs].to(dev)
            if concept_noise_std > 0.0:
                c_b = F.normalize(c_b + 0.015 * torch.randn_like(c_b), dim=-1)
            if cfg.use_copy_pointer:
                banks, word_embs, word_mask = _make_word_bank_tensors(
                    ema_enc, tok, [[all_fp[i][0]] for i in idxs], dev, word_cache=word_cache,
                )
                seqs = [
                    encode_target_with_word_bank(all_fp[i][1], b, tok, add_bos=True, start_tok=BOS_FORMAL, add_end=True)
                    for i, b in zip(idxs, banks)
                ]
            else:
                seqs = [[BOS_FORMAL] + tok.encode(all_fp[i][1], add_end=True) for i in idxs]
        else:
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
            lp = decoder.log_probs(c_b, x_in, word_embs=word_embs, word_mask=word_mask)
        loss = F.nll_loss(lp.float().reshape(-1, lp.size(-1)), y_tgt.reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1.0)
        opt.step()

        if step % 300 == 0 or step == steps:
            el = time.perf_counter() - t0
            row = dict(step=step, loss=round(float(loss.item()), 4), seconds=round(el, 1))
            curve.append(row)
            print(f"[v9.4-decoder] step {step}/{steps} loss={row['loss']:.4f} ({el:.0f}s)", flush=True)

    # -----------------------------------------------------------------------
    # 6 STRICT HONEST EVALUATIONS
    # -----------------------------------------------------------------------
    e2e_samples: list[dict[str, str]] = []
    e2e_human_samples: list[dict[str, str]] = []
    e2e_human_auto_samples: list[dict[str, str]] = []
    recon_hits, recon_copy_hits, recon_tot = 0, 0, 0
    e2e_hits, e2e_pure_hits, shuf_hits, auto_hits, e2e_tot = 0, 0, 0, 0, 0
    e2e_by_domain: dict[str, list[int]] = {}
    pure_by_domain: dict[str, list[int]] = {}
    shuf_by_domain: dict[str, list[int]] = {}
    auto_by_domain: dict[str, list[int]] = {}
    hum_hits, hum_auto_hits, hum_tot = 0, 0, 0

    wm = ConceptWorldModel(cfg)
    wm.encoder.load_state_dict(enc_payload["ema_encoder"])
    wm.decoder.load_state_dict(decoder.state_dict())
    dec_ev = decoder.eval()

    eval_chains = te_chains[:120]
    if eval_chains:
        tgt_steps = [ch["steps"][-1] for ch in eval_chains]
        tgt_z = _encode_texts_batched(ema_enc, tok, tgt_steps, dev, batch_size=64).to(dev)
        rec_ids = dec_ev.generate_from_concept(tgt_z, max_new=40, use_cache=True)
        ev_banks, ev_wembs, ev_wmask = _make_word_bank_tensors(
            ema_enc, tok, [ch["steps"][:-1] for ch in eval_chains], dev, word_cache=word_cache,
        )
        rec_c_ids = dec_ev.generate_from_concept(
            tgt_z, max_new=40, use_cache=True, word_embs=ev_wembs, word_mask=ev_wmask,
        )
        for ch, rids, rcids, bwords in zip(eval_chains, rec_ids, rec_c_ids, ev_banks):
            recon_tot += 1
            if _ans_match_strict(tok.decode(rids), ch["answer"]):
                recon_hits += 1
            if _ans_match_strict(decode_actions_with_word_bank(rcids, bwords, tok), ch["answer"]):
                recon_copy_hits += 1

    if core_frozen is not None:
        wm.core.load_state_dict(core_frozen.state_dict())
        test_chats: list[tuple[torch.Tensor, float, int]] = []
        for ch in eval_chains:
            c_steps = _encode_texts_batched(ema_enc, tok, ch["steps"][:-1], dev).unsqueeze(0).to(dev)
            c_hat, conf, cyc = core_frozen.predict_next_concept(c_steps, n_flow_steps=8, deterministic=True)
            test_chats.append((c_hat, float(conf.item()), cyc))

        n_ev = len(eval_chains)
        for idx, ch in enumerate(eval_chains):
            c_hat, conf_v, cyc = test_chats[idx]
            b_list, w_embs_1, w_mask_1 = _make_word_bank_tensors(
                ema_enc, tok, [ch["steps"][:-1]], dev, word_cache=word_cache,
            )
            bwords = b_list[0]

            # (A) E2E with Slot-Selective Unordered Whole-Word Copy Bank
            gen_ids = dec_ev.generate_from_concept(
                c_hat, max_new=40, use_cache=True, word_embs=w_embs_1, word_mask=w_mask_1,
            )[0]
            pred_str = decode_actions_with_word_bank(gen_ids, bwords, tok)
            ok = _ans_match_strict(pred_str, ch["answer"])

            # (B) Pure concept E2E (word_bank = None)
            gen_pure = dec_ev.generate_from_concept(c_hat, max_new=40, use_cache=True)[0]
            ok_pure = _ans_match_strict(tok.decode(gen_pure), ch["answer"])

            # (C) Anti-Cheat Ablation: EXACT SAME Whole-Word Bank, SHUFFLED `c_slots`!
            shuf_idx = (idx + 7) % n_ev if n_ev > 1 else 0
            c_shuf = test_chats[shuf_idx][0]
            gen_shuf = dec_ev.generate_from_concept(
                c_shuf, max_new=40, use_cache=True, word_embs=w_embs_1, word_mask=w_mask_1,
            )[0]
            ok_shuf = _ans_match_strict(decode_actions_with_word_bank(gen_shuf, bwords, tok), ch["answer"])

            # (D) Autonomous Multi-Step Concept Rollout (premises ONLY -> think_until_answer!)
            prem_steps = _premise_prefix_steps(ch)
            c_prem = _encode_texts_batched(ema_enc, tok, prem_steps, dev).unsqueeze(0).to(dev)
            c_auto, _, _, n_th, _ = core_frozen.think_until_answer(
                c_prem, max_thought_steps=4, stop_threshold=0.55, n_flow_steps=8, deterministic=True,
            )
            pb_list, pw_embs, pw_mask = _make_word_bank_tensors(
                ema_enc, tok, [prem_steps], dev, word_cache=word_cache,
            )
            gen_auto = dec_ev.generate_from_concept(
                c_auto, max_new=40, use_cache=True, word_embs=pw_embs, word_mask=pw_mask,
            )[0]
            pred_auto_str = decode_actions_with_word_bank(gen_auto, pb_list[0], tok)
            ok_auto = _ans_match_strict(pred_auto_str, ch["answer"])

            e2e_tot += 1
            e2e_hits += int(ok)
            e2e_pure_hits += int(ok_pure)
            shuf_hits += int(ok_shuf)
            auto_hits += int(ok_auto)
            e2e_by_domain.setdefault(ch["domain"], []).append(int(ok))
            pure_by_domain.setdefault(ch["domain"], []).append(int(ok_pure))
            shuf_by_domain.setdefault(ch["domain"], []).append(int(ok_shuf))
            auto_by_domain.setdefault(ch["domain"], []).append(int(ok_auto))

            if idx < 18:
                e2e_samples.append(dict(
                    domain=ch["domain"],
                    ok=str(ok),
                    ok_pure=str(ok_pure),
                    ok_auto=str(ok_auto),
                    auto_thoughts=str(n_th),
                    context=" | ".join(ch["steps"][:-1]),
                    expected=ch["steps"][-1],
                    predicted=pred_str,
                    predicted_auto=pred_auto_str,
                    conf=f"{conf_v:.3f}",
                    cycles=str(cyc),
                ))

        hum_path = data_dir / "human_ood.jsonl"
        if hum_path.exists():
            for ch in load_jsonl(hum_path):
                if len(ch.get("steps", [])) < 2:
                    continue
                c_steps = _encode_texts_batched(ema_enc, tok, ch["steps"][:-1], dev).unsqueeze(0).to(dev)
                hb_list, hw_embs, hw_mask = _make_word_bank_tensors(
                    ema_enc, tok, [ch["steps"][:-1]], dev, word_cache=word_cache,
                )
                hbwords = hb_list[0]

                c_hat, conf, cyc = core_frozen.predict_next_concept(c_steps, n_flow_steps=8, deterministic=True)
                gen_ids = dec_ev.generate_from_concept(
                    c_hat, max_new=40, use_cache=True, word_embs=hw_embs, word_mask=hw_mask,
                )[0]
                pred_str = decode_actions_with_word_bank(gen_ids, hbwords, tok)
                ok = _ans_match_strict(pred_str, ch["answer"])

                c_auto, conf_a, cyc_a, n_th, _ = core_frozen.think_until_answer(
                    c_steps, max_thought_steps=4, stop_threshold=0.55, n_flow_steps=8, deterministic=True,
                )
                gen_a = dec_ev.generate_from_concept(
                    c_auto, max_new=40, use_cache=True, word_embs=hw_embs, word_mask=hw_mask,
                )[0]
                pred_a = decode_actions_with_word_bank(gen_a, hbwords, tok)
                ok_a = _ans_match_strict(pred_a, ch["answer"])

                hum_tot += 1
                hum_hits += int(ok)
                hum_auto_hits += int(ok_a)
                e2e_human_samples.append(dict(
                    id=ch.get("id", ""),
                    domain=ch.get("domain", ""),
                    ok=str(ok),
                    expected=ch["steps"][-1],
                    predicted=pred_str,
                    conf=f"{float(conf.item()):.3f}",
                    cycles=str(cyc),
                ))
                e2e_human_auto_samples.append(dict(
                    id=ch.get("id", ""),
                    domain=ch.get("domain", ""),
                    ok=str(ok_a),
                    thoughts=str(n_th),
                    expected=ch["steps"][-1],
                    predicted=pred_a,
                    conf=f"{float(conf_a.item()):.3f}",
                    cycles=str(cyc_a),
                ))

    formal_eval = evaluate_formal_translation(ema_enc, dec_ev, tok, te_clusters, dev, max_eval=120, word_cache=word_cache)

    recon_acc = round(recon_hits / max(recon_tot, 1), 4)
    recon_copy_acc = round(recon_copy_hits / max(recon_tot, 1), 4)
    e2e_acc = round(e2e_hits / max(e2e_tot, 1), 4)
    e2e_pure_acc = round(e2e_pure_hits / max(e2e_tot, 1), 4)
    shuf_acc = round(shuf_hits / max(e2e_tot, 1), 4)
    auto_acc = round(auto_hits / max(e2e_tot, 1), 4)
    hum_acc = round(hum_hits / max(hum_tot, 1), 4) if hum_tot > 0 else 0.0
    hum_auto_acc = round(hum_auto_hits / max(hum_tot, 1), 4) if hum_tot > 0 else 0.0
    dom_acc = {d: round(sum(v) / max(len(v), 1), 4) for d, v in sorted(e2e_by_domain.items())}
    pure_dom_acc = {d: round(sum(v) / max(len(v), 1), 4) for d, v in sorted(pure_by_domain.items())}
    shuf_dom_acc = {d: round(sum(v) / max(len(v), 1), 4) for d, v in sorted(shuf_by_domain.items())}
    auto_dom_acc = {d: round(sum(v) / max(len(v), 1), 4) for d, v in sorted(auto_by_domain.items())}

    print(f"  -> [v9.4-decoder STRICT] recon={recon_acc:.3f} recon_word_copy={recon_copy_acc:.3f} | "
          f"E2E_test={e2e_acc:.3f} (pure_nocopy={e2e_pure_acc:.3f}) | "
          f"ANTI-CHEAT z_shuffled={shuf_acc:.3f} | "
          f"AUTO_multistep={auto_acc:.3f} | HUMAN={hum_acc:.3f} (auto={hum_auto_acc:.3f}) | "
          f"FORMAL_TRANSL={formal_eval['math_exact_acc']:.3f} (rej={formal_eval['non_math_reject_acc']:.3f})", flush=True)
    if dom_acc:
        print(f"  -> [v9.4 E2E by domain]      {dom_acc}", flush=True)
        print(f"  -> [v9.4 z-shuf ANTI-CHEAT]  {shuf_dom_acc}", flush=True)
        print(f"  -> [v9.4 AUTO multistep]     {auto_dom_acc}", flush=True)

    torch.save(dict(
        cfg=cfg.to_dict(),
        world_model=wm.state_dict(),
        steps=steps,
        seed=seed,
    ), out_dir / "world_model.pt")
    report = dict(
        phase="v9_decoder", seed=seed, steps=steps, params=n_params,
        world_model_params=wm.param_breakdown(),
        recon_acc=recon_acc,
        recon_copy_acc=recon_copy_acc,
        e2e_test_acc=e2e_acc,
        e2e_by_domain=dom_acc,
        e2e_pure_nocopy_acc=e2e_pure_acc,
        e2e_pure_nocopy_by_domain=pure_dom_acc,
        z_shuffled_ablation_acc=shuf_acc,
        z_shuffled_by_domain=shuf_dom_acc,
        e2e_autonomous_multistep_acc=auto_acc,
        e2e_autonomous_by_domain=auto_dom_acc,
        e2e_human_ood_acc=hum_acc,
        e2e_human_autonomous_acc=hum_auto_acc,
        formal_translation_eval=formal_eval,
        train_seconds=round(time.perf_counter() - t0, 1),
        cfg=cfg.to_dict(), curve=curve,
        e2e_samples=e2e_samples,
        e2e_human_samples=e2e_human_samples,
        e2e_human_auto_samples=e2e_human_auto_samples,
    )
    (out_dir / "decoder_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# Phase 9.4: DensePointerBridge (optional standalone dense co-processor)
# ---------------------------------------------------------------------------

_FORMAL_EXPR_RE = re.compile(
    r"(risolvi\s+\d+\s*\*\s*x\s*[+-]\s*\d+\s*=\s*-?\d+"
    r"|somma\s+-?\d+\s+-?\d+"
    r"|sottrai\s+-?\d+\s+-?\d+"
    r"|moltiplica\s+\d+\s+\d+"
    r"|dividi\s+\d+\s+\d+)",
    re.IGNORECASE,
)


def extract_formal_query(steps: list[str]) -> str | None:
    for s in reversed(steps):
        m = _FORMAL_EXPR_RE.search(s)
        if m is not None:
            return re.sub(r"\s+", " ", m.group(1).strip().lower())
    return None


def _sample_train_bridge_example(rng: random.Random) -> tuple[str, str]:
    def _tr_num(lo: int, hi: int) -> int:
        for _ in range(250):
            n = rng.randint(lo, hi)
            if _num_split(n) == "train":
                return n
        return rng.randint(lo, hi)

    op = rng.choice(("somma", "sottrai", "moltiplica", "dividi", "risolvi_plus", "risolvi_minus"))
    if op == "somma":
        a, b = _tr_num(1, 280), _tr_num(1, 280)
        return f"somma {a} {b} ?", str(a + b)
    if op == "sottrai":
        b = _tr_num(1, 140)
        a = b + _tr_num(0, 220)
        return f"sottrai {a} {b} ?", str(a - b)
    if op == "moltiplica":
        a, b = _tr_num(2, 25), _tr_num(2, 16)
        return f"moltiplica {a} {b} ?", str(a * b)
    if op == "dividi":
        b = rng.choice((2, 3, 4, 5, 6, 7, 8, 9))
        q = _tr_num(2, 45)
        return f"dividi {b * q} {b} ?", str(q)
    a = rng.choice((2, 3, 4, 5))
    x_v = _tr_num(2, 40)
    b = _tr_num(1, 35)
    if op == "risolvi_plus":
        c = a * x_v + b
        return f"risolvi {a} * x + {b} = {c} ?", str(x_v)
    c = a * x_v - b
    return f"risolvi {a} * x - {b} = {c} ?", str(x_v)


def train_v9_pointer_bridge(
    data_dir: Path,
    wm_ckpt: Path,
    out_dir: Path,
    steps: int = 2500,
    batch_size: int = 64,
    lr: float = 6e-4,
    seed: int = 1,
    device: str | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = dev.startswith("cuda")
    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)

    tok = HybridItalianTokenizer.load(data_dir / "tokenizer.json")
    payload = torch.load(wm_ckpt, map_location="cpu", weights_only=False)
    cfg = ConceptConfig(**payload["cfg"])
    wm = ConceptWorldModel(cfg).to(dev)
    wm.load_state_dict(payload["world_model"])
    wm.encoder.eval().requires_grad_(False)
    wm.core.eval().requires_grad_(False)
    wm.decoder.eval().requires_grad_(False)
    bridge: DensePointerBridge = wm.pointer_bridge
    bridge.train().requires_grad_(True)

    opt = torch.optim.AdamW(bridge.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.98))
    rng = random.Random(seed + 9400)
    warmup = max(120, steps // 12)
    t0 = time.perf_counter()
    curve: list[dict[str, float]] = []
    n_params = sum(p.numel() for p in bridge.parameters())

    for step in range(1, steps + 1):
        cur_lr = _cosine_lr(step, steps, lr, warmup)
        for g in opt.param_groups:
            g["lr"] = cur_lr

        prompts: list[str] = []
        full_seqs: list[list[int]] = []
        pfx_lens: list[int] = []
        for _ in range(batch_size):
            p_str, a_str = _sample_train_bridge_example(rng)
            p_ids = tok.encode(p_str, add_end=False)
            a_ids = tok.encode(a_str, add_end=True)
            prompts.append(p_str)
            pfx_lens.append(len(p_ids))
            full_seqs.append(p_ids + a_ids)

        x_in = _pad_ids([s[:-1] for s in full_seqs], dev)
        y_tgt = _pad_ids([s[1:] for s in full_seqs], dev)
        pfx_t = torch.tensor(pfx_lens, dtype=torch.long, device=dev)
        pos = torch.arange(y_tgt.size(1), device=dev)[None, :]
        ans_mask = (pos >= (pfx_t[:, None] - 1)) & (y_tgt != PAD)
        y_masked = y_tgt.masked_fill(~ans_mask, -100)

        with torch.no_grad():
            c_cond = _encode_texts_batched(wm.encoder, tok, prompts, dev, batch_size=batch_size).to(dev)

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            logits = bridge.forward_tokens(x_in, pfx_t, concept_cond=c_cond)
        loss = F.cross_entropy(logits.float().reshape(-1, cfg.vocab_size), y_masked.reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
        opt.step()

        if step % 250 == 0 or step == steps:
            el = time.perf_counter() - t0
            curve.append(dict(step=step, loss=round(float(loss.item()), 4), seconds=round(el, 1)))

    bridge.eval()
    te_chains = load_jsonl(data_dir / "chains_test.jsonl")[:120]
    word_cache: dict[str, torch.Tensor] = {}
    ds_hits, ds_tot = 0, 0
    ds_by_dom: dict[str, list[int]] = {}
    bridge_samples: list[dict[str, str]] = []
    for ch in te_chains:
        dom = ch["domain"]
        c_steps = _encode_texts_batched(wm.encoder, tok, ch["steps"][:-1], dev).unsqueeze(0).to(dev)
        c_hat, _, _ = wm.core.predict_next_concept(c_steps, n_flow_steps=8, deterministic=True)
        fq = extract_formal_query(ch["steps"][:-1]) if dom in ("arith_prose", "algebra_prose") else None
        if fq is not None:
            q_ids = tok.encode(fq + " ?", add_end=False)
            b_ids = bridge.generate_exact(q_ids, concept_cond=c_hat, max_new=16, device=dev)
            pred_str = "risposta: " + tok.decode(b_ids)
        else:
            b_list, w_embs, w_mask = _make_word_bank_tensors(wm.encoder, tok, [ch["steps"][:-1]], dev, word_cache=word_cache)
            g_ids = wm.decoder.generate_from_concept(c_hat, max_new=40, use_cache=True, word_embs=w_embs, word_mask=w_mask)[0]
            pred_str = decode_actions_with_word_bank(g_ids, b_list[0], tok)
        ok = _ans_match_strict(pred_str, ch["answer"])
        ds_tot += 1
        ds_hits += int(ok)
        ds_by_dom.setdefault(dom, []).append(int(ok))
        if fq is not None and len(bridge_samples) < 12:
            bridge_samples.append(dict(domain=dom, formal_query=fq, expected=ch["answer"], predicted=pred_str, ok=str(ok)))

    ds_acc = round(ds_hits / max(ds_tot, 1), 4)
    dom_acc = {d: round(sum(v) / max(len(v), 1), 4) for d, v in sorted(ds_by_dom.items())}
    torch.save(dict(cfg=cfg.to_dict(), world_model=wm.state_dict(), steps=steps, seed=seed), out_dir / "world_model.pt")
    report = dict(
        phase="v9_pointer_bridge", seed=seed, steps=steps, params=n_params,
        e2e_dual_stream_test_acc=ds_acc,
        e2e_dual_stream_by_domain=dom_acc,
        train_seconds=round(time.perf_counter() - t0, 1),
        curve=curve,
        bridge_samples=bridge_samples,
    )
    (out_dir / "bridge_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
