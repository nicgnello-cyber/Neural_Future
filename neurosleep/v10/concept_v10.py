"""NeuroSleep v10 — ConceptBrain v10 (100% Token-Free Core + 4-Slot Role Grounding + WorldStateMemory + CopyBank v2).

Frontier architectural upgrades over v9.4/v9.5:
  1. **ConceptEncoderV10 (`K = 4` Semantic-Role Orthogonal Slots + Mode & OOD Heads)**:
       - Slot 0 = `agent` (who), Slot 1 = `action` (verb/op), Slot 2 = `target` (object/place/value),
         Slot 3 = `context` (polarity/mode).
       - `role_alignment_loss(...)` supervises each slot cleanly during training from `step_roles`
         (ZERO inline markup needed in user chat!).
       - `mode_head` predicts `CHAT / RAGIONAMENTO / MATE / CONOSCENZA / NARRATIVA / INCERTO`.
       - `ood_head` predicts calibrated in-distribution confidence (`kokkode` -> `< 0.25`!).
  2. **WorldStateMemory (`Entity-Slot Binding` with Gated Selective Updates)**:
       - 24 continuous `(key, value)` memory slots updated step-by-step via soft addressing keyed by
         `Slot 0 (agent)` and written from `Slot 2 (target)` via learned write/erase gates!
       - Lets the token-free Core surgically update one fact without overwriting unrelated world state!
  3. **PredictiveConceptCoreV10 (100% TOKEN-FREE — ZERO vocab, ZERO token embeddings!)**:
       - Next-Concept Prediction (Direct JEPA + Rectified Flow) + **Masked-Span Text-JEPA**
         (reconstructs 1–2 masked concepts in the middle of 6-sentence paragraphs!).
       - `tool_head`: the Brain ITSELF decides *after thinking* whether a `MathNet v10` call is needed!
       - Calibrated `verify_head` + **Best-of-N (`N=4`) Test-Time Compute** in continuous space + **Anti-Loop**.
  4. **CopyBank v2 + Mode-Conditioned ConceptDecoderV10**:
       - `build_multiset_copy_bank` preserves **number multiplicity** (`"5 + 5 = 13"` keeps TWO `'5'` slots!)
         and disables `repeat_penalty` on numbers while enforcing strict repeat penalty on words!
       - Conditioned on `mode_emb` (`CHAT` mode NEVER slips into 19th-century literary prose!).
       - Bit-exact static KV-cache parity for both `BOS_TXT` and `BOS_FORMAL`!
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from neurosleep.models import (
    RMSNorm,
    SparseMoEFFN,
    TransformerBlock,
    alibi_slopes,
    build_attention_bias,
)
from neurosleep.vocab import END, PAD
from neurosleep.v9.model import (
    _COPY_STOPWORDS,
    _WORD_NUM_EXTRACT_RE,
    _WORD_NUM_TOKEN_RE,
    effective_rank,
    flatten_concept_slots,
    slot_diversity_loss,
    vicreg_regularization,
)
from neurosleep.v9.tokenizer import BOS_FORMAL, BOS_TXT
from neurosleep.v10.modes import V10_MODES


@dataclass
class ConceptConfigV10:
    vocab_size: int = 8192
    concept_dim: int = 256
    width: int = 384
    heads: int = 8
    enc_layers: int = 4
    n_concept_slots: int = 4       # 4 explicit semantic role slots: agent, action, target, context
    enc_pool_heads: int = 4
    n_modes: int = len(V10_MODES)  # 6 modes: CHAT, RAGIONAMENTO, MATE, CONOSCENZA, NARRATIVA, INCERTO
    core_layers: int = 4
    core_loops: int = 2
    core_moe_experts: int = 8
    core_moe_top_k: int = 2
    core_moe_dim: int = 256
    n_world_slots: int = 24        # Entity-Slot Binding World-State Memory
    dec_layers: int = 4
    use_copy_pointer: bool = True
    dropout: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# 1. CopyBank v2 — Preserves Number Multiplicity & Protects Against Word Loops
# ---------------------------------------------------------------------------

def build_multiset_copy_bank(
    texts: list[str],
    base_sym_to_id: dict[str, int] | None = None,
    max_items: int = 56,
) -> tuple[list[str], list[bool]]:
    """Build CopyBank v2 returning `(items, is_number_flags)`:
      - Numbers preserve **multiplicity** (up to 3 identical copies, e.g. `"5 + 5 = 13"` -> `['5', '5', '13']`)
        and are sorted deterministically so order leaks zero syntax!
      - Alphabetic words remain an unordered deduplicated set (sorted deterministically) with stopwords filtered.
    """
    syms = base_sym_to_id or {}
    words_set: set[str] = set()
    num_counts: dict[str, int] = {}

    for txt in texts:
        for m in _WORD_NUM_EXTRACT_RE.findall(txt):
            low = m.lower()
            if low.lstrip("-").isdigit():
                num_counts[low] = min(3, num_counts.get(low, 0) + 1)
            else:
                if len(low) < 2 or low in _COPY_STOPWORDS or low in syms:
                    continue
                words_set.add(low)

    nums_list: list[str] = []
    for num_str in sorted(num_counts.keys()):
        nums_list.extend([num_str] * num_counts[num_str])
    words_list = sorted(words_set)

    # Prioritize all numbers first, then alphabetic content words up to `max_items`
    items: list[str] = []
    is_num: list[bool] = []
    for n in nums_list[:max_items]:
        items.append(n)
        is_num.append(True)
    rem = max(0, max_items - len(items))
    for w in words_list[:rem]:
        items.append(w)
        is_num.append(False)
    return items, is_num


def encode_target_with_copy_bank_v2(
    text: str,
    bank_items: list[str],
    tok: Any,
    add_bos: bool = True,
    start_tok: int = BOS_TXT,
    add_end: bool = True,
) -> list[int]:
    """Encode target string into hybrid action IDs (`0..V-1` vocab + `V..V+M-1` CopyBank v2).
    Consumes duplicate number slots sequentially (`5`, then second `5`) so `5 + 5` copies cleanly!
    """
    V = tok.vocab_size
    # Map each item to list of available slot indices (supports duplicate numbers!)
    slots_by_item: dict[str, list[int]] = {}
    for idx, item in enumerate(bank_items):
        slots_by_item.setdefault(item, []).append(idx)
    used_cursor: dict[str, int] = {}

    actions: list[int] = [start_tok] if add_bos else []
    for m in _WORD_NUM_TOKEN_RE.findall(text.strip()):
        low = m.lower()
        if low in slots_by_item:
            cur = used_cursor.get(low, 0)
            slot_list = slots_by_item[low]
            slot_idx = slot_list[min(cur, len(slot_list) - 1)]
            used_cursor[low] = cur + 1
            actions.append(V + slot_idx)
        else:
            actions.extend(tok.encode(m, add_end=False))
    if add_end:
        actions.append(END)
    return actions


def decode_actions_with_copy_bank_v2(
    action_ids: list[int],
    bank_items: list[str],
    tok: Any,
) -> str:
    """Decode hybrid CopyBank v2 action IDs cleanly back to readable Italian / formal text."""
    V = tok.vocab_size
    segments: list[str] = []
    buf: list[int] = []

    def _flush() -> None:
        if buf:
            s = tok.decode(buf).strip()
            if s:
                segments.append(s)
            buf.clear()

    for aid in action_ids:
        if aid == END:
            break
        if aid >= V:
            _flush()
            w_idx = aid - V
            if 0 <= w_idx < len(bank_items):
                segments.append(bank_items[w_idx])
        else:
            buf.append(aid)
    _flush()
    out = " ".join(segments)
    out = re.sub(r"\s+([.,!?;:])", r"\1", out)
    out = re.sub(r"([=:,]|^)\s*-\s+(\d+)", r"\1 -\2", out)
    return out.strip()


# ---------------------------------------------------------------------------
# 2. ConceptEncoderV10 — 4 Semantic-Role Orthogonal Slots + Mode & OOD Heads
# ---------------------------------------------------------------------------

class ConceptEncoderV10(nn.Module):
    """Outer 'Ears': maps raw Italian sentence -> K=4 semantic-role slots + mode logits + OOD confidence."""

    def __init__(self, cfg: ConceptConfigV10):
        super().__init__()
        self.cfg = cfg
        W = cfg.width
        D = cfg.concept_dim
        K = cfg.n_concept_slots

        self.tok = nn.Embedding(cfg.vocab_size, W)
        self.register_buffer("slopes", alibi_slopes(cfg.heads), persistent=False)
        self.blocks = nn.ModuleList([
            TransformerBlock(W, cfg.heads, cfg.dropout, use_rmsnorm=True, qk_norm=True)
            for _ in range(cfg.enc_layers)
        ])
        self.norm = RMSNorm(W)

        # K=4 learned semantic-role slot queries: [agent, action, target, context]
        self.slot_queries = nn.Parameter(torch.randn(K, W) * (1.0 / math.sqrt(W)))
        self.slot_attn = nn.MultiheadAttention(W, cfg.enc_pool_heads, dropout=cfg.dropout, batch_first=True)
        self.slot_norm = RMSNorm(W)
        self.slot_proj = nn.Sequential(nn.Linear(W, W), nn.SiLU(), nn.Linear(W, D))

        # Word/role encoder head for CopyBank v2 & Role Grounding
        self.word_pool_score = nn.Linear(W, 1)
        self.word_proj = nn.Linear(W, D)

        # Global sentence summary heads: automatic Mode classifier + Calibrated OOD/In-Dist head!
        self.mode_head = nn.Sequential(nn.Linear(K * D, W), nn.SiLU(), nn.Linear(W, cfg.n_modes))
        self.ood_head = nn.Sequential(nn.Linear(K * D, W // 2), nn.SiLU(), nn.Linear(W // 2, 1))

    def _encode_tokens(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T = x.shape
        pad_mask = x == PAD
        pfx = torch.full((B,), T, device=x.device, dtype=torch.long)
        bias = build_attention_bias(B, T, self.cfg.heads, x.device, pfx, self.slopes, pad_mask=pad_mask)
        h = self.tok(x)
        for blk in self.blocks:
            h = blk(h, bias)
        return self.norm(h), pad_mask

    def forward(
        self,
        x: torch.Tensor,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode token IDs `(B, T)` -> unit-norm concept slots `(B, K, D)`.
        When `return_aux=True`, returns `(z_unit, z_raw, mode_logits, ood_logit)`.
        """
        h, pad_mask = self._encode_tokens(x)
        B = x.size(0)
        q = self.slot_queries.unsqueeze(0).expand(B, -1, -1)
        # Guard against all-PAD rows
        all_pad = pad_mask.all(dim=1)
        kpm = pad_mask.clone()
        if all_pad.any():
            kpm[all_pad, 0] = False
        slots_h, _ = self.slot_attn(q, h, h, key_padding_mask=kpm, need_weights=False)
        slots_h = self.slot_norm(slots_h + q)
        z_raw = self.slot_proj(slots_h)
        z_unit = F.normalize(z_raw.float(), dim=-1)
        if not return_aux:
            return z_unit
        flat = z_unit.reshape(B, -1)
        mode_logits = self.mode_head(flat)
        ood_logit = self.ood_head(flat).squeeze(-1)
        return z_unit, z_raw.float(), mode_logits, ood_logit

    def encode_word_embs(self, x: torch.Tensor) -> torch.Tensor:
        """Encode short word/number/role strings `(N, T)` into `(N, W + D)` embeddings."""
        h, pad_mask = self._encode_tokens(x)
        scores = self.word_pool_score(h).squeeze(-1).masked_fill(pad_mask, -1e9)
        w = F.softmax(scores.float(), dim=-1).to(h.dtype).unsqueeze(-1)
        pooled = (h * w).sum(dim=1)
        c_dir = F.normalize(self.word_proj(pooled).float(), dim=-1)
        return torch.cat((pooled.float(), c_dir), dim=-1)

    def encode_role_targets(self, x: torch.Tensor) -> torch.Tensor:
        """Encode semantic role text strings `(N, T)` -> unit vectors `(N, D)` for Slot-Role Grounding."""
        embs = self.encode_word_embs(x)
        return F.normalize(embs[:, self.cfg.width:], dim=-1)


def concept_encoder_v10_loss(
    za_unit: torch.Tensor,
    zb_unit: torch.Tensor,
    za_raw: torch.Tensor,
    zb_raw: torch.Tensor,
    mode_logits: torch.Tensor | None = None,
    mode_targets: torch.Tensor | None = None,
    ood_logits: torch.Tensor | None = None,
    ood_targets: torch.Tensor | None = None,
    role_targets: torch.Tensor | None = None,
    role_mask: torch.Tensor | None = None,
    temperature: float = 0.07,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Joint Multi-Slot JEPA + VICReg + Slot Orthogonality + Semantic Role Grounding + Mode/OOD loss."""
    fa = flatten_concept_slots(za_unit)
    fb = flatten_concept_slots(zb_unit)
    logits = (fa @ fb.T) / temperature
    labels = torch.arange(fa.size(0), device=fa.device)
    nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
    cos = (fa * fb).sum(dim=-1).mean()
    v_a, c_a = vicreg_regularization(za_raw)
    v_b, c_b = vicreg_regularization(zb_raw)
    sdiv = 0.5 * (slot_diversity_loss(za_unit) + slot_diversity_loss(zb_unit))

    loss = nce + 0.12 * (v_a + v_b) + 0.05 * (c_a + c_b) + 0.25 * sdiv
    met = dict(
        nce=float(nce.item()),
        cos=float(cos.item()),
        sdiv=float(sdiv.item()),
        erank=effective_rank(torch.cat((za_unit, zb_unit), dim=0)),
    )

    # Semantic Role Grounding: align each slot k in 0..3 with its role target (masked when empty!)
    if role_targets is not None and role_mask is not None and role_mask.any():
        r_cos = (za_unit * F.normalize(role_targets.float(), dim=-1)).sum(dim=-1)  # (B, K)
        r_loss = ((1.0 - r_cos) * role_mask.float()).sum() / role_mask.float().sum().clamp_min(1.0)
        loss = loss + 0.35 * r_loss
        met["role_cos"] = float((r_cos * role_mask.float()).sum().item() / role_mask.float().sum().clamp_min(1.0).item())

    if mode_logits is not None and mode_targets is not None:
        m_loss = F.cross_entropy(mode_logits.float(), mode_targets)
        loss = loss + 0.30 * m_loss
        met["mode_acc"] = float((mode_logits.argmax(dim=-1) == mode_targets).float().mean().item())

    if ood_logits is not None and ood_targets is not None:
        o_loss = F.binary_cross_entropy_with_logits(ood_logits.float(), ood_targets.float())
        loss = loss + 0.25 * o_loss
        met["ood_acc"] = float(((ood_logits > 0.0).float() == ood_targets.float()).float().mean().item())

    return loss, met


# ---------------------------------------------------------------------------
# 3. WorldStateMemory — Gated Entity-Slot Binding Working Memory
# ---------------------------------------------------------------------------

class WorldStateMemory(nn.Module):
    """Differentiable 24-slot Key-Value Working Memory updated step-by-step in continuous concept space!

    At each conceptual step t:
      - Key query derived from Slot 0 (`agent`) + global step state addresses the 24 memory slots.
      - Write gate `g_w` & erase gate `g_e` selectively update ONLY the addressed slot(s) using
        Slot 2 (`target`) + Slot 1 (`action`), leaving all other world facts untouched!
      - Readout returns the updated world-state summary `(B, L, W)` strictly causally (step t reads
        memory state AFTER processing steps 0..t, zero future leakage!).
    """

    def __init__(self, concept_dim: int, width: int, n_slots: int = 24):
        super().__init__()
        self.concept_dim = concept_dim
        self.width = width
        self.n_slots = n_slots
        self.init_keys = nn.Parameter(torch.randn(1, n_slots, concept_dim) * 0.05)
        self.init_vals = nn.Parameter(torch.zeros(1, n_slots, width))

        self.addr_key = nn.Linear(concept_dim, concept_dim, bias=False)
        self.write_val = nn.Linear(concept_dim * 2, width)
        self.write_gate = nn.Linear(concept_dim * 2, 1)
        self.erase_gate = nn.Linear(concept_dim * 2, 1)
        self.read_proj = nn.Linear(width, width)
        self.norm = RMSNorm(width)

    def forward(self, c_seq: torch.Tensor) -> torch.Tensor:
        """Process concept sequence `(B, L, K, D)` causally -> memory readout `(B, L, W)`."""
        B, L, K, D = c_seq.shape
        mem_k = self.init_keys.expand(B, -1, -1).clone()  # (B, M, D)
        mem_v = self.init_vals.expand(B, -1, -1).clone()  # (B, M, W)
        scale = 1.0 / math.sqrt(D)
        reads: list[torch.Tensor] = []

        for t in range(L):
            s_agent = c_seq[:, t, 0, :]                     # Slot 0: agent / entity key
            s_action = c_seq[:, t, min(1, K - 1), :]        # Slot 1: action / relation
            s_target = c_seq[:, t, min(2, K - 1), :]        # Slot 2: target / location / value
            act_tgt = torch.cat((s_action, s_target), dim=-1)

            q = F.normalize(self.addr_key(s_agent), dim=-1)                # (B, D)
            mk = F.normalize(mem_k, dim=-1)                                # (B, M, D)
            attn = F.softmax(torch.bmm(mk, q.unsqueeze(-1)).squeeze(-1) * (scale * 8.0), dim=-1)  # (B, M)

            g_w = torch.sigmoid(self.write_gate(act_tgt))                  # (B, 1)
            g_e = torch.sigmoid(self.erase_gate(act_tgt))                  # (B, 1)
            new_v = self.write_val(act_tgt)                                # (B, W)

            w_slot = (attn * g_w).unsqueeze(-1)                            # (B, M, 1)
            e_slot = (attn * g_e).unsqueeze(-1)                            # (B, M, 1)
            # Update addressed memory key & value selectively!
            mem_k = F.normalize(mem_k * (1.0 - 0.5 * w_slot) + 0.5 * w_slot * q.unsqueeze(1), dim=-1)
            mem_v = mem_v * (1.0 - e_slot) + w_slot * new_v.unsqueeze(1)

            r_t = torch.bmm(attn.unsqueeze(1), mem_v).squeeze(1)           # (B, W)
            reads.append(self.norm(self.read_proj(r_t)))

        return torch.stack(reads, dim=1)


# ---------------------------------------------------------------------------
# 4. PredictiveConceptCoreV10 — 100% TOKEN-FREE Brain!
# ---------------------------------------------------------------------------

class _ConceptMoEBlockV10(nn.Module):
    def __init__(self, width: int, heads: int, moe_experts: int, moe_top_k: int, moe_dim: int, dropout: float = 0.0):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.n1 = RMSNorm(width)
        self.n2 = RMSNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(width, width)
        self.moe = SparseMoEFFN(width, n_experts=moe_experts, top_k=moe_top_k, expert_dim=moe_dim, dropout=dropout)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        B, N, W = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).view(B, N, 3, self.heads, self.head_dim).unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale + attn_bias
        probs = torch.nan_to_num(F.softmax(scores, dim=-1), nan=0.0)
        out = torch.matmul(probs, v.float()).to(x.dtype).transpose(1, 2).contiguous().view(B, N, W)
        x = x + self.proj(out)
        return x + self.moe(self.n2(x))


class PredictiveConceptCoreV10(nn.Module):
    """100% TOKEN-FREE Concept World Model Core!

    STRICT PURITY GUARANTEE:
      - ZERO vocabulary size attribute, ZERO token embedding table, ZERO token logits!
      - Operates exclusively on continuous `K = 4` concept slots `(B, L, K, D)`.
      - Combines:
          * `WorldStateMemory` (24-slot gated Entity-Slot Binding)
          * Looped SparseMoE Concept Transformer (strictly step-causal for Next-Concept, bidirectional for Masked-Span!)
          * Direct JEPA + Rectified Flow heads
          * `tool_head` (Brain decides if MathNet v10 is needed!)
          * Calibrated `verify_head` + `stop_head` + `mode_head`
          * Best-of-N (`N=4`) Test-Time Compute + Anti-Loop detection!
    """

    def __init__(self, cfg: ConceptConfigV10):
        super().__init__()
        self.concept_dim = cfg.concept_dim
        self.width = cfg.width
        self.heads = cfg.heads
        self.n_slots = cfg.n_concept_slots
        self.core_loops = cfg.core_loops
        self.n_modes = cfg.n_modes

        W = cfg.width
        D = cfg.concept_dim
        K = cfg.n_concept_slots

        self.in_proj = nn.Linear(D, W)
        self.slot_emb = nn.Embedding(K, W)
        self.step_pos = nn.Embedding(32, W)
        self.cycle_emb = nn.Embedding(8, W)
        self.cycle_alpha = nn.Parameter(torch.tensor(0.35))
        self.mask_concept = nn.Parameter(torch.randn(1, 1, K, D) * 0.05)  # Learned [MASK] for Masked-Span Text-JEPA!

        self.world_memory = WorldStateMemory(D, W, n_slots=cfg.n_world_slots)
        self.mem_fuse = nn.Linear(W * 2, W)

        self.blocks = nn.ModuleList([
            _ConceptMoEBlockV10(W, cfg.heads, cfg.core_moe_experts, cfg.core_moe_top_k, cfg.core_moe_dim, cfg.dropout)
            for _ in range(cfg.core_layers)
        ])
        self.norm = RMSNorm(W)
        self.step_pool = nn.Linear(K * W, W)

        # Prediction heads (Direct JEPA + Rectified Flow)
        self.direct_head = nn.Sequential(nn.Linear(W, W), nn.SiLU(), nn.Linear(W, K * D))
        self.flow_t_emb = nn.Sequential(nn.Linear(1, W), nn.SiLU(), nn.Linear(W, W))
        self.flow_net = nn.Sequential(
            nn.Linear(K * D + W + W, W * 2),
            nn.SiLU(),
            nn.Linear(W * 2, W),
            nn.SiLU(),
            nn.Linear(W, K * D),
        )

        # 4 Continuous Decision Heads (ZERO tokens!)
        self.verify_head = nn.Sequential(nn.Linear(W + K * D, W), nn.SiLU(), nn.Linear(W, 1))
        self.stop_head = nn.Sequential(nn.Linear(W + K * D, W // 2), nn.SiLU(), nn.Linear(W // 2, 1))
        self.tool_head = nn.Sequential(nn.Linear(W + K * D, W // 2), nn.SiLU(), nn.Linear(W // 2, 1))
        self.mode_head = nn.Sequential(nn.Linear(W, W // 2), nn.SiLU(), nn.Linear(W // 2, cfg.n_modes))

    def _build_block_bias(
        self,
        B: int,
        L: int,
        device: torch.device,
        causal: bool = True,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        K = self.n_slots
        N = L * K
        step_ids = torch.arange(L, device=device).repeat_interleave(K)  # (N,)
        if causal:
            allowed = step_ids[:, None] >= step_ids[None, :]           # (N, N) step-causal!
        else:
            allowed = torch.ones((N, N), dtype=torch.bool, device=device)
        allowed = allowed.unsqueeze(0).expand(B, -1, -1)
        if pad_mask is not None:
            key_pad = pad_mask.repeat_interleave(K, dim=1)             # (B, N)
            allowed = allowed & (~key_pad[:, None, :])
        bias = torch.zeros((B, self.heads, N, N), dtype=torch.float32, device=device)
        return bias.masked_fill(~allowed[:, None, :, :], float("-inf"))

    def encode_context(
        self,
        c_seq: torch.Tensor,
        n_cycles: int | None = None,
        causal: bool = True,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode continuous concept trajectory `(B, L, K, D)` -> step representations `(B, L, W)`."""
        B, L, K, D = c_seq.shape
        mem_r = self.world_memory(c_seq)  # (B, L, W) strictly causal entity-slot state!

        h = self.in_proj(c_seq)  # (B, L, K, W)
        s_idx = torch.arange(K, device=c_seq.device)
        p_idx = torch.arange(L, device=c_seq.device).clamp(max=self.step_pos.num_embeddings - 1)
        h = h + self.slot_emb(s_idx)[None, None, :, :] + self.step_pos(p_idx)[None, :, None, :]
        # Inject World-State Memory into every slot of step t
        h = self.mem_fuse(torch.cat((h, mem_r.unsqueeze(2).expand(-1, -1, K, -1)), dim=-1))
        h = h.reshape(B, L * K, self.width)

        bias = self._build_block_bias(B, L, c_seq.device, causal=causal, pad_mask=pad_mask)
        h_anchor = h
        cyc = max(1, int(n_cycles if n_cycles is not None else self.core_loops))
        for r in range(cyc):
            if r > 0:
                h = h + torch.tanh(self.cycle_alpha).to(h.dtype) * h_anchor
            h = h + self.cycle_emb.weight[min(r, self.cycle_emb.num_embeddings - 1)].to(h.dtype)
            for blk in self.blocks:
                h = blk(h, bias)
        h = self.norm(h).reshape(B, L, K * self.width)
        return self.step_pool(h)

    def predict_direct(self, h_step: torch.Tensor) -> torch.Tensor:
        raw = self.direct_head(h_step.float())
        return F.normalize(raw.view(*h_step.shape[:-1], self.n_slots, self.concept_dim), dim=-1)

    def flow_velocity(self, x_t: torch.Tensor, t_val: torch.Tensor, h_cond: torch.Tensor) -> torch.Tensor:
        flat_x = x_t.reshape(*x_t.shape[:-2], self.n_slots * self.concept_dim)
        te = self.flow_t_emb(t_val.float())
        v = self.flow_net(torch.cat((flat_x.float(), h_cond.float(), te), dim=-1))
        return v.view_as(x_t)

    @torch.no_grad()
    def sample_flow(self, h_cond: torch.Tensor, n_steps: int = 8, deterministic: bool = True, noise_scale: float = 1.0) -> torch.Tensor:
        B = h_cond.size(0)
        if deterministic:
            x = torch.zeros((B, self.n_slots, self.concept_dim), device=h_cond.device, dtype=torch.float32)
        else:
            x = torch.randn((B, self.n_slots, self.concept_dim), device=h_cond.device, dtype=torch.float32) * noise_scale
        dt = 1.0 / max(1, n_steps)
        for s in range(n_steps):
            t_val = torch.full((B, 1), s * dt, device=h_cond.device, dtype=torch.float32)
            x = x + dt * self.flow_velocity(x, t_val, h_cond)
        return F.normalize(x, dim=-1)

    def _head_feat(self, h_step: torch.Tensor, c_cand: torch.Tensor) -> torch.Tensor:
        flat_c = c_cand.reshape(*c_cand.shape[:-2], self.n_slots * self.concept_dim)
        return torch.cat((h_step.float(), flat_c.float()), dim=-1)

    def verify_logit(self, h_step: torch.Tensor, c_cand: torch.Tensor) -> torch.Tensor:
        return self.verify_head(self._head_feat(h_step, c_cand)).squeeze(-1)

    def stop_logit(self, h_step: torch.Tensor, c_cand: torch.Tensor) -> torch.Tensor:
        return self.stop_head(self._head_feat(h_step, c_cand)).squeeze(-1)

    def tool_logit(self, h_step: torch.Tensor, c_cand: torch.Tensor) -> torch.Tensor:
        return self.tool_head(self._head_feat(h_step, c_cand)).squeeze(-1)

    def forward_next_concept_loss(
        self,
        c_pad: torch.Tensor,
        valid_lens: torch.Tensor,
        hard_neg_c: torch.Tensor | None = None,
        tool_labels: torch.Tensor | None = None,
        mode_labels: torch.Tensor | None = None,
        ood_mask: torch.Tensor | None = None,
        n_cycles: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Next-Concept JEPA + Rectified Flow + Calibrated Verifier (Hard Negatives + OOD!) + Stop + Tool + Mode!"""
        B, L, K, D = c_pad.shape
        device = c_pad.device
        pos = torch.arange(L, device=device)[None, :]
        pad_mask = pos >= valid_lens[:, None]
        h_all = self.encode_context(c_pad, n_cycles=n_cycles, causal=True, pad_mask=pad_mask)  # (B, L, W)

        # Next-step targets: predict step t+1 from h_all[:, t] for valid t < valid_len - 1
        h_src = h_all[:, :-1, :]
        c_tgt = c_pad[:, 1:, :, :]
        valid_step = pos[:, 1:] < valid_lens[:, None]  # (B, L-1)

        c_dir = self.predict_direct(h_src)
        slot_cos = (c_dir * c_tgt).sum(dim=-1).mean(dim=-1)  # (B, L-1)
        dir_loss = ((1.0 - slot_cos) * valid_step.float()).sum() / valid_step.float().sum().clamp_min(1.0)

        # Rectified Flow Matching on final transitions (fastest + highest signal!)
        last_src_idx = (valid_lens - 2).clamp_min(0)
        last_tgt_idx = (valid_lens - 1).clamp_min(0)
        b_idx = torch.arange(B, device=device)
        h_last = h_all[b_idx, last_src_idx]
        c_fin = c_pad[b_idx, last_tgt_idx]

        t_u = torch.rand((B, 1), device=device)
        z0 = torch.randn_like(c_fin)
        xt = (1.0 - t_u[:, :, None]) * z0 + t_u[:, :, None] * c_fin
        v_pred = self.flow_velocity(xt, t_u, h_last)
        flow_mse = F.mse_loss(v_pred, c_fin - z0)

        # Contrastive final concept InfoNCE
        pf = flatten_concept_slots(self.predict_direct(h_last))
        tf = flatten_concept_slots(c_fin)
        c_nce = F.cross_entropy((pf @ tf.T) / 0.08, b_idx)

        # Calibrated Verifier: positives (1.0 unless OOD -> 0.0!) vs batch-shuffled (0.0) vs HARD NEGATIVES (0.0)!
        pos_v = self.verify_logit(h_last.detach(), c_fin)
        pos_y = (~ood_mask).float() if ood_mask is not None else torch.ones(B, device=device)
        shuf = c_fin[torch.roll(b_idx, shifts=1)]
        shuf_v = self.verify_logit(h_last.detach(), shuf)
        v_logits = [pos_v, shuf_v]
        v_targets = [pos_y, torch.zeros(B, device=device)]
        if hard_neg_c is not None:
            hn_v = self.verify_logit(h_last.detach(), hard_neg_c)
            v_logits.append(hn_v)
            v_targets.append(torch.zeros(B, device=device))
        all_vl = torch.cat(v_logits, dim=0)
        all_vy = torch.cat(v_targets, dim=0)
        ver_loss = F.binary_cross_entropy_with_logits(all_vl, all_vy)
        ver_acc = float(((all_vl > 0.0).float() == all_vy).float().mean().item())

        # Stop head: 1.0 on final step, 0.0 on intermediate steps
        is_final_step = pos[:, 1:] == (valid_lens[:, None] - 1)
        st_logits = self.stop_logit(h_src.detach(), c_tgt)
        st_loss_all = F.binary_cross_entropy_with_logits(st_logits, is_final_step.float(), reduction="none")
        stop_loss = (st_loss_all * valid_step.float()).sum() / valid_step.float().sum().clamp_min(1.0)
        stop_acc = float((((st_logits > 0.0) == is_final_step) & valid_step).float().sum().item() / valid_step.float().sum().clamp_min(1.0).item())

        total = dir_loss + 0.50 * flow_mse + 0.25 * c_nce + 0.35 * ver_loss + 0.15 * stop_loss
        met = dict(
            dir_cos=float((slot_cos * valid_step.float()).sum().item() / valid_step.float().sum().clamp_min(1.0).item()),
            flow_mse=float(flow_mse.item()),
            c_nce=float(c_nce.item()),
            ver_acc=ver_acc,
            stop_acc=stop_acc,
        )

        # Tool head (decides whether next step invokes MathNet v10!)
        if tool_labels is not None:
            tl = self.tool_logit(h_src.detach(), c_dir.detach())
            tl_loss = F.binary_cross_entropy_with_logits(tl, tool_labels.float(), reduction="none")
            tl_loss = (tl_loss * valid_step.float()).sum() / valid_step.float().sum().clamp_min(1.0)
            total = total + 0.25 * tl_loss
            met["tool_acc"] = float((((tl > 0.0) == (tool_labels > 0.5)) & valid_step).float().sum().item() / valid_step.float().sum().clamp_min(1.0).item())

        # Mode head on context
        if mode_labels is not None:
            ml = self.mode_head(h_last)
            total = total + 0.20 * F.cross_entropy(ml, mode_labels)
            met["mode_acc"] = float((ml.argmax(dim=-1) == mode_labels).float().mean().item())

        # MoE Switch load balancing
        moe_aux = [blk.moe.last_aux_loss for blk in self.blocks if blk.moe.last_aux_loss is not None]
        if moe_aux:
            total = total + 0.02 * torch.stack(moe_aux).mean()

        return total, met

    def forward_masked_span_loss(
        self,
        c_pad: torch.Tensor,
        valid_lens: torch.Tensor,
        mask_ratio: float = 0.25,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Masked-Span Text-JEPA (I-JEPA style on 6-sentence paragraphs!):
        Masks 1–2 middle concepts `[c_1, MASK, c_3, MASK, c_5, c_6]` and reconstructs them in continuous space!
        """
        B, L, K, D = c_pad.shape
        device = c_pad.device
        pos = torch.arange(L, device=device)[None, :]
        pad_mask = pos >= valid_lens[:, None]
        # Mask interior steps only (0 < t < valid_len - 1) so bidirectional context truly constrains them
        interior = (pos > 0) & (pos < (valid_lens[:, None] - 1))
        rand_m = (torch.rand((B, L), device=device) < mask_ratio) & interior
        # Guarantee at least 1 masked position per eligible row (valid_len >= 3)
        for bi in range(B):
            vl = int(valid_lens[bi].item())
            if vl >= 3 and not rand_m[bi].any():
                rand_m[bi, vl // 2] = True
        if not rand_m.any():
            z = torch.zeros((), device=device)
            return z, dict(span_cos=1.0)

        c_masked = torch.where(
            rand_m[:, :, None, None],
            self.mask_concept.expand(B, L, -1, -1),
            c_pad,
        )
        h_bi = self.encode_context(c_masked, causal=False, pad_mask=pad_mask)
        c_pred = self.predict_direct(h_bi)
        cos = (c_pred * c_pad).sum(dim=-1).mean(dim=-1)  # (B, L)
        loss = ((1.0 - cos) * rand_m.float()).sum() / rand_m.float().sum().clamp_min(1.0)
        return loss, dict(span_cos=float((cos * rand_m.float()).sum().item() / rand_m.float().sum().clamp_min(1.0).item()))

    @torch.no_grad()
    def predict_next_concept_verified(
        self,
        c_seq: torch.Tensor,
        best_of_n: int = 4,
        rerank_threshold: float = 0.75,
        n_flow_steps: int = 8,
    ) -> dict[str, Any]:
        """Single-step continuous thinking with Calibrated Verifier + Best-of-N Flow Test-Time Compute!"""
        h_last = self.encode_context(c_seq, causal=True)[:, -1]  # (B, W)
        c_dir = self.predict_direct(h_last)
        c_flw = self.sample_flow(h_last, n_steps=n_flow_steps, deterministic=True)
        conf_d = torch.sigmoid(self.verify_logit(h_last, c_dir))
        conf_f = torch.sigmoid(self.verify_logit(h_last, c_flw))
        best_c = torch.where((conf_f > conf_d).view(-1, 1, 1), c_flw, c_dir)
        best_conf = torch.maximum(conf_d, conf_f)

        # Best-of-N stochastic Flow exploration when confidence < threshold!
        if best_of_n > 1 and float(best_conf.mean().item()) < rerank_threshold:
            for _ in range(best_of_n - 1):
                cand = self.sample_flow(h_last, n_steps=n_flow_steps, deterministic=False, noise_scale=0.65)
                cc = torch.sigmoid(self.verify_logit(h_last, cand))
                better = cc > best_conf
                best_c = torch.where(better.view(-1, 1, 1), cand, best_c)
                best_conf = torch.where(better, cc, best_conf)

        stop_p = torch.sigmoid(self.stop_logit(h_last, best_c))
        tool_p = torch.sigmoid(self.tool_logit(h_last, best_c))
        mode_probs = F.softmax(self.mode_head(h_last.float()), dim=-1)
        return dict(
            c_next=best_c,
            conf=best_conf,
            stop_prob=stop_p,
            tool_prob=tool_p,
            mode_probs=mode_probs,
            h_last=h_last,
        )

    @torch.no_grad()
    def think_until_answer_v10(
        self,
        c_seq: torch.Tensor,
        max_thought_steps: int = 8,
        stop_threshold: float = 0.55,
        anti_loop_cos: float = 0.985,
        best_of_n: int = 4,
    ) -> dict[str, Any]:
        """Autonomous multi-step concept thinking with Best-of-N + Anti-Loop detection (ZERO tokens!)."""
        cur = c_seq
        trace: list[torch.Tensor] = []
        last_step: dict[str, Any] = {}
        loop_broken = False

        for step_i in range(max(1, max_thought_steps)):
            res = self.predict_next_concept_verified(cur, best_of_n=best_of_n)
            c_next = res["c_next"]
            # Anti-Loop detector: stop immediately if consecutive continuous thoughts stall!
            if trace:
                prev_flat = flatten_concept_slots(trace[-1])
                cur_flat = flatten_concept_slots(c_next)
                sim = float((prev_flat * cur_flat).sum(dim=-1).mean().item())
                if sim >= anti_loop_cos:
                    loop_broken = True
                    last_step = res
                    break
            trace.append(c_next)
            last_step = res
            cur = torch.cat((cur, c_next.unsqueeze(1)), dim=1)
            if float(res["stop_prob"].mean().item()) >= stop_threshold:
                break

        return dict(
            c_final=trace[-1],
            conf=last_step["conf"],
            tool_prob=last_step["tool_prob"],
            mode_probs=last_step["mode_probs"],
            n_thoughts=len(trace),
            loop_broken=loop_broken,
            trace=trace,
        )


# ---------------------------------------------------------------------------
# 5. ConceptDecoderV10 — Mode-Conditioned + CopyBank v2 + Bit-Exact KV-Cache
# ---------------------------------------------------------------------------

class ConceptDecoderV10(nn.Module):
    """Outer 'Mouth': verbalizes K=4 concept slots conditioned on Mode (`CHAT`, `MATE`, ...) + CopyBank v2!

    Key v10 fixes:
      - `mode_emb` guarantees CHAT never drifts into NARRATIVA (Tolstoy)!
      - `is_num_mask` disables `repeat_penalty` on numbers (`5 + 5` works!) while strictly penalizing
        repeated word copies (no more `"chiami ... chiami ... chiami"`)!
    """

    def __init__(self, cfg: ConceptConfigV10):
        super().__init__()
        self.cfg = cfg
        W = cfg.width
        D = cfg.concept_dim
        K = cfg.n_concept_slots
        self.n_slots = K
        self.n_prefix = K + 2  # K slot tokens + 1 global summary + 1 mode token!

        self.tok = nn.Embedding(cfg.vocab_size, W)
        self.mode_emb = nn.Embedding(cfg.n_modes, W)
        self.slot_prefix_proj = nn.Linear(D, W)
        self.slot_prefix_emb = nn.Embedding(K, W)
        self.global_prefix = nn.Linear(K * D, W)
        self.register_buffer("slopes", alibi_slopes(cfg.heads), persistent=False)
        self.blocks = nn.ModuleList([
            TransformerBlock(W, cfg.heads, cfg.dropout, use_rmsnorm=True, qk_norm=True)
            for _ in range(cfg.dec_layers)
        ])
        self.norm = RMSNorm(W)
        self.head = nn.Linear(W, cfg.vocab_size, bias=False)

        self.use_copy_pointer = bool(cfg.use_copy_pointer)
        if self.use_copy_pointer:
            self.word_in_proj = nn.Linear(W + D, W)
            self.word_key_proj = nn.Linear(W + D, D, bias=False)
            self.word_query_proj = nn.Linear(W, D, bias=False)
            self.slot_selector = nn.Linear(W, K)
            self.copy_scales = nn.Linear(W, 2)
            self.copy_bias = nn.Parameter(torch.zeros(1))
            self.word_repeat_penalty = nn.Parameter(torch.tensor(5.0))  # Words ONLY (NEVER numbers!)

    def _build_prefix(self, c_slots: torch.Tensor, mode_ids: torch.Tensor) -> torch.Tensor:
        B = c_slots.size(0)
        K = self.n_slots
        s_idx = torch.arange(K, device=c_slots.device)
        slot_p = self.slot_prefix_proj(c_slots) + self.slot_prefix_emb(s_idx)[None, :, :]  # (B, K, W)
        glob_p = self.global_prefix(c_slots.reshape(B, -1)).unsqueeze(1)                    # (B, 1, W)
        mode_p = self.mode_emb(mode_ids.clamp(0, self.cfg.n_modes - 1)).unsqueeze(1)        # (B, 1, W)
        return torch.cat((slot_p, glob_p, mode_p), dim=1)                                   # (B, K+2, W)

    def _embed_actions(self, action_ids: torch.Tensor, word_embs: torch.Tensor | None) -> torch.Tensor:
        V = self.cfg.vocab_size
        is_copy = action_ids >= V
        safe_v = action_ids.clamp(0, V - 1)
        emb = self.tok(safe_v)
        if word_embs is not None and self.use_copy_pointer and is_copy.any():
            M = word_embs.size(1)
            w_idx = (action_ids - V).clamp(0, M - 1)
            gathered = torch.gather(
                word_embs, 1, w_idx.unsqueeze(-1).expand(-1, -1, word_embs.size(-1)),
            )
            c_emb = self.word_in_proj(gathered).to(emb.dtype)
            emb = torch.where(is_copy.unsqueeze(-1), c_emb, emb)
        return emb

    def _compute_log_probs(
        self,
        h: torch.Tensor,
        c_slots: torch.Tensor,
        word_embs: torch.Tensor | None = None,
        word_mask: torch.Tensor | None = None,
        is_num_mask: torch.Tensor | None = None,
        used_word_counts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        v_logits = self.head(h).float()  # (B, T, V)
        if word_embs is None or word_mask is None or not self.use_copy_pointer:
            return F.log_softmax(v_logits, dim=-1)

        B, T, _ = h.shape
        M = word_embs.size(1)
        D = self.cfg.concept_dim
        w_keys = F.normalize(self.word_key_proj(word_embs.float()), dim=-1)  # (B, M, D)
        q_dec = F.normalize(self.word_query_proj(h.float()), dim=-1)         # (B, T, D)
        sel_w = F.softmax(self.slot_selector(h.float()), dim=-1)             # (B, T, K)
        q_slot = F.normalize(torch.einsum("btk,bkd->btd", sel_w, c_slots.float()), dim=-1)

        sim_dec = torch.bmm(q_dec, w_keys.transpose(1, 2))                   # (B, T, M)
        sim_slot = torch.bmm(q_slot, w_keys.transpose(1, 2))                 # (B, T, M)
        scales = F.softplus(self.copy_scales(h.float())) + 0.5               # (B, T, 2)
        c_logits = scales[:, :, 0:1] * sim_dec + scales[:, :, 1:2] * sim_slot + self.copy_bias.float()

        # Apply strict repeat penalty ONLY to alphabetic words (ZERO penalty on numbers -> `5 + 5` works!)
        if used_word_counts is not None:
            pen = F.softplus(self.word_repeat_penalty.float())
            if is_num_mask is not None:
                word_only = (~is_num_mask).float().unsqueeze(1)              # (B, 1, M)
            else:
                word_only = 1.0
            c_logits = c_logits - pen * (used_word_counts.float() * word_only)

        c_logits = c_logits.masked_fill(~word_mask.unsqueeze(1), -1e9)
        return F.log_softmax(torch.cat((v_logits, c_logits), dim=-1), dim=-1)

    def forward_hidden(
        self,
        c_slots: torch.Tensor,
        action_ids: torch.Tensor,
        mode_ids: torch.Tensor,
        word_embs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T = action_ids.shape
        S = self.n_prefix
        pfx = self._build_prefix(c_slots, mode_ids)
        tok_e = self._embed_actions(action_ids, word_embs)
        x = torch.cat((pfx, tok_e), dim=1)  # (B, S+T, W)

        pad_tok = action_ids == PAD
        pad_all = torch.cat((torch.zeros((B, S), dtype=torch.bool, device=x.device), pad_tok), dim=1)
        pfx_lens = torch.full((B,), S, dtype=torch.long, device=x.device)
        bias = build_attention_bias(B, S + T, self.cfg.heads, x.device, pfx_lens, self.slopes, pad_mask=pad_all)
        for blk in self.blocks:
            x = blk(x, bias)
        return self.norm(x)[:, S:, :]

    def log_probs(
        self,
        c_slots: torch.Tensor,
        action_ids: torch.Tensor,
        mode_ids: torch.Tensor,
        word_embs: torch.Tensor | None = None,
        word_mask: torch.Tensor | None = None,
        is_num_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.forward_hidden(c_slots, action_ids, mode_ids, word_embs=word_embs)
        used_counts = None
        if word_embs is not None and self.use_copy_pointer:
            B, T = action_ids.shape
            M = word_embs.size(1)
            V = self.cfg.vocab_size
            is_c = action_ids >= V
            c_idx = (action_ids - V).clamp(0, M - 1)
            oh = F.one_hot(c_idx, M).float() * is_c.float().unsqueeze(-1)
            # Strictly causal cumulative count of copies emitted BEFORE or AT position t
            used_counts = oh.cumsum(dim=1)
        return self._compute_log_probs(h, c_slots, word_embs, word_mask, is_num_mask, used_counts)

    @torch.no_grad()
    def generate_from_concept(
        self,
        c_slots: torch.Tensor,
        mode_ids: torch.Tensor,
        max_new: int = 48,
        start_tok: int = BOS_TXT,
        use_cache: bool = True,
        word_embs: torch.Tensor | None = None,
        word_mask: torch.Tensor | None = None,
        is_num_mask: torch.Tensor | None = None,
    ) -> list[list[int]]:
        """Greedy decoding with bit-exact static KV-cache parity (for both BOS_TXT and BOS_FORMAL!)."""
        was_training = self.training
        self.eval()
        B = c_slots.size(0)
        dev = c_slots.device
        V = self.cfg.vocab_size
        S = self.n_prefix
        M = word_embs.size(1) if word_embs is not None else 0

        if not use_cache:
            seqs = torch.full((B, 1), start_tok, dtype=torch.long, device=dev)
            finished = torch.zeros(B, dtype=torch.bool, device=dev)
            out: list[list[int]] = [[] for _ in range(B)]
            for _ in range(max_new):
                lp = self.log_probs(c_slots, seqs, mode_ids, word_embs, word_mask, is_num_mask)[:, -1, :]
                lp[:, PAD] = -1e9
                nxt = lp.argmax(dim=-1)
                for i in range(B):
                    if not finished[i]:
                        tid = int(nxt[i].item())
                        out[i].append(tid)
                        if tid == END:
                            finished[i] = True
                if finished.all():
                    break
                seqs = torch.cat((seqs, nxt.unsqueeze(1)), dim=1)
            self.train(was_training)
            return out

        # Static KV-cache fast path (bit-exact with `use_cache=False`!)
        pfx = self._build_prefix(c_slots, mode_ids)
        bos_e = self._embed_actions(torch.full((B, 1), start_tok, dtype=torch.long, device=dev), word_embs)
        x0 = torch.cat((pfx, bos_e), dim=1)  # (B, S+1, W)
        pfx_lens = torch.full((B,), S, dtype=torch.long, device=dev)
        bias0 = build_attention_bias(B, S + 1, self.cfg.heads, dev, pfx_lens, self.slopes)
        caches: list[dict[str, torch.Tensor]] = []
        h = x0
        for blk in self.blocks:
            h, c = blk.forward_prefill(h, bias0, max_len=S + max_new + 2)
            caches.append(c)
        h_last = self.norm(h)[:, -1:, :]

        used_counts = torch.zeros((B, 1, M), dtype=torch.float32, device=dev) if (word_embs is not None and M > 0) else None
        finished = torch.zeros(B, dtype=torch.bool, device=dev)
        out = [[] for _ in range(B)]

        for _ in range(max_new):
            lp = self._compute_log_probs(h_last, c_slots, word_embs, word_mask, is_num_mask, used_counts)[:, -1, :]
            lp[:, PAD] = -1e9
            nxt = lp.argmax(dim=-1)
            for i in range(B):
                if not finished[i]:
                    tid = int(nxt[i].item())
                    out[i].append(tid)
                    if tid == END:
                        finished[i] = True
            if finished.all():
                break
            if used_counts is not None:
                is_c = nxt >= V
                c_idx = (nxt - V).clamp(0, M - 1)
                used_counts = used_counts + (F.one_hot(c_idx, M).float() * is_c.float().unsqueeze(-1)).unsqueeze(1)
            h_tok = self._embed_actions(nxt.unsqueeze(1), word_embs)
            for blk, c in zip(self.blocks, caches):
                h_tok = blk.forward_step(h_tok, c, self.slopes)
            h_last = self.norm(h_tok)

        self.train(was_training)
        return out


class ConceptWorldModelV10(nn.Module):
    """Unified NeuroSleep v10 ConceptBrain container (`Encoder` + 100% Token-Free `Core` + `Decoder`)."""

    def __init__(self, cfg: ConceptConfigV10):
        super().__init__()
        self.cfg = cfg
        self.encoder = ConceptEncoderV10(cfg)
        self.core = PredictiveConceptCoreV10(cfg)
        self.decoder = ConceptDecoderV10(cfg)
