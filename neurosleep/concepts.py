"""JEPA-style Latent Concept Alignment & Cross-Representation Equivalence Benchmarks for NeuroSleep v8.

Forces syntactically distinct representations of the SAME mathematical concept to converge to the
same point in the Recurrent Concept Core's latent space via symmetric InfoNCE contrastive alignment
(mathematically immune to representation collapse), strictly partitioned via SHA-256 into train/test:

  1. `dec_frac`:       `decimale 0.5 + 0.25 =` <-> `frazione 1 / 2 + 1 / 4 =`
  2. `obj_digit`:      `somma ●●● , ●●●● =` <-> `somma 3 , 4 =` & `confronta ●●● , ●●●●● =` <-> `confronta 3 , 5 =`
  3. `op_equiv`:       `successivo n =` <-> `aggiungi unita n =` / `somma n , 1 =`
  4. `alg_sym`:        `risolvi a*x +/- b ~ c =` <-> `risolvi c ~ a*x +/- b =` & commuted binomials in `espandi`
  5. `logic_demorgan`: `logica non ( A o B ) =` <-> `logica ( non A ) e ( non B ) =` & `A implica B` <-> `(non A) o B`
  6. `nt_comm`:        `mcm a , b =` <-> `mcm b , a =` & `mcd a , b =` <-> `mcd b , a =`
"""
from __future__ import annotations

import hashlib
import random
from fractions import Fraction
from typing import Any

import torch
import torch.nn.functional as F

from neurosleep.models import MathNet
from neurosleep.tasks import risolvi_prompt
from neurosleep.tasks_advanced import decimale_prompt, frazione_op_prompt
from neurosleep.tasks_compositional import espandi_binom_prompt, mcm_prompt
from neurosleep.vocab import (
    ADD_PLACE, AND, CMP, EQ, FALSE, GCD_CMD, IMPLIES, LOGIC, LPAREN, NEXT, NOT, OBJ, OR, PAD,
    ROLE_IDS, RPAREN, SEP, SUM, TRUE, digits_of,
)

CONCEPT_BRIDGES: tuple[str, ...] = (
    "dec_frac",
    "obj_digit",
    "op_equiv",
    "alg_sym",
    "logic_demorgan",
    "nt_comm",
)

_DYADIC_POOL: tuple[tuple[int, int, int, int], ...] = (
    (1, 2, 5, 1), (1, 4, 25, 2), (3, 4, 75, 2),
    (1, 5, 2, 1), (2, 5, 4, 1), (3, 5, 6, 1), (4, 5, 8, 1),
    (1, 10, 1, 1), (3, 10, 3, 1), (7, 10, 7, 1), (9, 10, 9, 1),
)


def _bridge_split(key: str) -> str:
    b = hashlib.sha256(key.encode("utf-8")).digest()[0]
    return "test" if b < 42 else "train"


def sample_concept_pair(bridge: str, rng: random.Random,
                        split: str | None = "train") -> tuple[list[int], list[int]]:
    """Sample a strictly split-partitioned pair `(q_a, q_b)` representing the same underlying concept."""
    for _ in range(256):
        if bridge == "dec_frac":
            n1, d1, v1, s1 = rng.choice(_DYADIC_POOL)
            n2, d2, v2, s2 = rng.choice(_DYADIC_POOL)
            k1, k2 = rng.randint(0, 6), rng.randint(0, 6)
            f1 = Fraction(k1 * d1 + n1, d1)
            f2 = Fraction(k2 * d2 + n2, d2)
            a_int = k1 * (10 ** s1) + v1
            b_int = k2 * (10 ** s2) + v2
            op = "+" if (rng.random() < 0.6 or f1 < f2) else "-"
            key = f"df:{f1}:{op}:{f2}"
            if split is None or _bridge_split(key) == split:
                qa = decimale_prompt(a_int, s1, op, b_int, s2)
                qb = frazione_op_prompt(f1.numerator, f1.denominator, op, f2.numerator, f2.denominator)
                return qa, qb

        elif bridge == "obj_digit":
            a = rng.randint(1, 12)
            b = rng.randint(1, 12)
            kind = rng.choice(("sum", "cmp"))
            key = f"od:{kind}:{a}:{b}"
            if split is None or _bridge_split(key) == split:
                if kind == "sum":
                    qa = [SUM] + [OBJ] * a + [SEP] + [OBJ] * b + [EQ]
                    qb = [SUM] + digits_of(a) + [SEP] + digits_of(b) + [EQ]
                else:
                    qa = [CMP] + [OBJ] * a + [SEP] + [OBJ] * b + [EQ]
                    qb = [CMP] + digits_of(a) + [SEP] + digits_of(b) + [EQ]
                return qa, qb

        elif bridge == "op_equiv":
            n = rng.randint(1, 99999)
            form = rng.choice(("add1", "sum1"))
            key = f"op:{form}:{n}"
            if split is None or _bridge_split(key) == split:
                qa = [NEXT] + digits_of(n) + [EQ]
                if form == "add1":
                    qb = [ADD_PLACE, ROLE_IDS[0]] + digits_of(n) + [EQ]
                else:
                    qb = [SUM] + digits_of(n) + [SEP, 1, EQ]
                return qa, qb

        elif bridge == "alg_sym":
            if rng.random() < 0.55:
                a = rng.randint(2, 9)
                op = rng.choice(("+", "-"))
                x_v = rng.randint(2, 60)
                b = rng.randint(1, 40)
                c = a * x_v + b if op == "+" else a * x_v - b
                if c <= 0:
                    continue
                key = f"as:eq:{a}:{op}:{b}:{c}"
                if split is None or _bridge_split(key) == split:
                    qa = risolvi_prompt(a, op, b, c, swap=False)
                    qb = risolvi_prompt(a, op, b, c, swap=True)
                    return qa, qb
            else:
                a, c = rng.randint(1, 4), rng.randint(1, 4)
                b, d = rng.randint(1, 12), rng.randint(1, 12)
                op1, op2 = rng.choice(("+", "-")), rng.choice(("+", "-"))
                if (a, op1, b) == (c, op2, d):
                    continue
                key = f"as:bn:{min((a,op1,b),(c,op2,d))}:{max((a,op1,b),(c,op2,d))}"
                if split is None or _bridge_split(key) == split:
                    qa = espandi_binom_prompt(a, op1, b, c, op2, d)
                    qb = espandi_binom_prompt(c, op2, d, a, op1, b)
                    return qa, qb

        elif bridge == "logic_demorgan":
            def _atom() -> list[int]:
                v1, v2 = rng.choice((TRUE, FALSE)), rng.choice((TRUE, FALSE))
                op = rng.choice((AND, OR))
                return [LPAREN, v1, op, v2, RPAREN]

            A = _atom()
            B = _atom()
            kind = rng.choice(("dm_or", "dm_and", "imp"))
            key = f"ld:{kind}:{A}:{B}"
            if split is None or _bridge_split(key) == split:
                if kind == "dm_or":
                    qa = [LOGIC, NOT, LPAREN] + A + [OR] + B + [RPAREN, EQ]
                    qb = [LOGIC, LPAREN, NOT] + A + [RPAREN, AND, LPAREN, NOT] + B + [RPAREN, EQ]
                elif kind == "dm_and":
                    qa = [LOGIC, NOT, LPAREN] + A + [AND] + B + [RPAREN, EQ]
                    qb = [LOGIC, LPAREN, NOT] + A + [RPAREN, OR, LPAREN, NOT] + B + [RPAREN, EQ]
                else:
                    qa = [LOGIC] + A + [IMPLIES] + B + [EQ]
                    qb = [LOGIC, LPAREN, NOT] + A + [RPAREN, OR] + B + [EQ]
                return qa, qb

        elif bridge == "nt_comm":
            if rng.random() < 0.5:
                a, b = rng.randint(2, 40), rng.randint(2, 40)
                if a == b:
                    continue
                key = f"nt:mcm:{min(a,b)}:{max(a,b)}"
                if split is None or _bridge_split(key) == split:
                    return mcm_prompt(a, b), mcm_prompt(b, a)
            else:
                a, b = rng.randint(6, 180), rng.randint(6, 180)
                if a == b:
                    continue
                key = f"nt:mcd:{min(a,b)}:{max(a,b)}"
                if split is None or _bridge_split(key) == split:
                    qa = [GCD_CMD] + digits_of(a) + [SEP] + digits_of(b) + [EQ]
                    qb = [GCD_CMD] + digits_of(b) + [SEP] + digits_of(a) + [EQ]
                    return qa, qb
        else:
            raise ValueError(f"Unknown concept bridge: {bridge}")
    raise RuntimeError(f"Could not sample concept pair for bridge={bridge!r}, split={split!r}")


def sample_concept_batch(rng: random.Random, batch_size: int,
                         bridges: tuple[str, ...] = CONCEPT_BRIDGES,
                         split: str = "train") -> list[tuple[list[int], list[int]]]:
    """Sample a diverse batch of cross-representation concept pairs (unique prompts for clean InfoNCE negatives)."""
    pairs: list[tuple[list[int], list[int]]] = []
    seen_a: set[tuple[int, ...]] = set()
    for _ in range(batch_size * 8):
        if len(pairs) >= batch_size:
            break
        br = rng.choice(bridges)
        qa, qb = sample_concept_pair(br, rng, split=split)
        ta = tuple(qa)
        if ta not in seen_a:
            seen_a.add(ta)
            pairs.append((qa, qb))
    return pairs


def _pack_prompts(qs: list[list[int]], device: str | torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(q) for q in qs)
    x = torch.full((len(qs), max_len), PAD, dtype=torch.long)
    pfx = torch.tensor([len(q) for q in qs], dtype=torch.long)
    for i, q in enumerate(qs):
        x[i, :len(q)] = torch.tensor(q, dtype=torch.long)
    return x.to(device), pfx.to(device)


def jepa_concept_loss(model: MathNet, pairs: list[tuple[list[int], list[int]]],
                      device: str | torch.device, tau: float = 0.12) -> torch.Tensor:
    """Symmetric InfoNCE latent concept alignment loss across matched cross-representation pairs.

    Pulls equivalent concepts `(q_a, q_b)` to the same vector in `concept_proj(h_concept[eq])` while
    pushing distinct concepts in the batch apart -> zero collapse, zero future leakage!
    """
    xa, pa = _pack_prompts([qa for qa, _ in pairs], device)
    xb, pb = _pack_prompts([qb for _, qb in pairs], device)
    use_cuda = str(device).startswith("cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
        za = model.encode_concept(xa, pa)  # (B, W) L2-normalized float32
        zb = model.encode_concept(xb, pb)  # (B, W) L2-normalized float32
    logits = (za @ zb.T) / max(tau, 1e-3)
    labels = torch.arange(len(pairs), device=logits.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


@torch.no_grad()
def evaluate_concept_alignment(model: MathNet, device: str | torch.device,
                               n_per_bridge: int = 24, seed: int = 8008) -> dict[str, Any]:
    """Held-out Concept Space Benchmark across all 6 cross-representation equivalence bridges."""
    was_training = model.training
    model.eval()
    rng = random.Random(seed)
    per_bridge: dict[str, dict[str, float]] = {}
    for br in CONCEPT_BRIDGES:
        pairs = sample_concept_batch(rng, n_per_bridge, bridges=(br,), split="test")
        if len(pairs) < 2:
            continue
        xa, pa = _pack_prompts([qa for qa, _ in pairs], device)
        xb, pb = _pack_prompts([qb for _, qb in pairs], device)
        za = model.encode_concept(xa, pa)
        zb = model.encode_concept(xb, pb)
        sim = za @ zb.T  # (N, N)
        n = sim.size(0)
        diag = sim.diag()
        off_mask = ~torch.eye(n, dtype=torch.bool, device=sim.device)
        pos_cos = float(diag.mean().item())
        neg_cos = float(sim[off_mask].mean().item())
        top1 = float((sim.argmax(dim=-1) == torch.arange(n, device=sim.device)).float().mean().item())
        per_bridge[br] = dict(
            pos_cos=round(pos_cos, 4),
            neg_cos=round(neg_cos, 4),
            cos_margin=round(pos_cos - neg_cos, 4),
            top1_retrieval=round(top1, 4),
        )
    model.train(was_training)
    if per_bridge:
        mean_top1 = sum(v["top1_retrieval"] for v in per_bridge.values()) / len(per_bridge)
        mean_margin = sum(v["cos_margin"] for v in per_bridge.values()) / len(per_bridge)
    else:
        mean_top1, mean_margin = 0.0, 0.0
    return dict(
        mean_top1_retrieval=round(mean_top1, 4),
        mean_cos_margin=round(mean_margin, 4),
        bridges=per_bridge,
    )
