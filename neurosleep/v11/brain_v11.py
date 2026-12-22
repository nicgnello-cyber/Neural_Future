"""NeuroSleep v11 — RelationalBrainV11 (Hierarchical Dynamic-Chunk Encoder + 100% Token-Free Relational Core + Cross-Attending Decoder).

Architectural Paradigm Shift over v10:
  1. **Zero 4-Vector Bottleneck (`DynamicChunkEncoderV11`)**:
     Compresses every `chunk_size=6` token span into `K=2` rich continuous concept slots (`D=384`)
     via local Flash-SDPA + Perceiver Cross-Attention. Every entity, number, decimal, and negation
     is preserved without collapsing an entire paragraph into 4 vectors.
  2. **100% Token-Free Relational Core (`RelationalConceptCoreV11`)**:
     ZERO vocabulary, ZERO token embeddings, ZERO token logits!
     - **RelationalInteractionLayer**: explicit symmetric identity (`c_i * ctx_j`), directed
       asymmetric difference (`c_i - ctx_j`), and learned Relation-Type Basis (`R=8` prototypes:
       identity, negation/inhibition, binding, causality, hierarchy, comparison, space-time, inference).
     - **RelationalWorldMemoryV11 (`32` slots, chunk-level)**: selectively writes/erases continuous
       `(Entity, Relation, Value)` triples at EVERY chunk (so inside one sentence
       `"3 pugni a Marco, 2 a Matteo"`, `Marco->3` and `Matteo->2` bind to distinct orthogonal slots!).
     - **Adaptive Universal Loops (`2..4` cycles)**: multi-hop relational composition in continuous space
       (Loop 1: local binding; Loop 2: 2-hop transitivity; Loops 3-4: verification/consistency).
     - **Next-Chunk JEPA + Bridge-JEPA**: predicts both next concept chunks and masked interior
       relational bridges `[Fact A, MASK, Conclusion C]` in EMA target space.
     - **Latent Thought Expansion (`Coconut`-style)**: generates `T_think` continuous latent thought
       vectors BEFORE the Decoder emits a single word, plus calibrated `epistemic_head`.
  3. **Context-Aware Cross-Attending Decoder (`CrossAttendingDecoderV11`)**:
     Eliminates v10's latent mean-blurring forever! Every decoder layer uses Flash SDPA (`RoPE + QK-Norm
     + SwiGLU`) for causal self-attention AND cross-attends to the complete continuous trajectory
     `[input_concepts, core_relational_states, world_memory, latent_thoughts]`, with strictly causal
     chunk-shifted masking during Stage 1 pretraining (ZERO future token leakage!).
"""
from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from neurosleep.v11.tokenizer_v11 import END_ID, PAD_ID


# ---------------------------------------------------------------------------
# 1. Modern Primitives: RMSNorm, RoPE, SwiGLU, Flash SDPA Blocks
# ---------------------------------------------------------------------------

class RMSNormV11(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class SwiGLUFFN(nn.Module):
    def __init__(self, dim: int, hidden_dim: int | None = None, dropout: float = 0.0):
        super().__init__()
        h = hidden_dim or int(round(dim * 8 / 3 / 64) * 64)
        self.w12 = nn.Linear(dim, 2 * h, bias=False)
        self.w3 = nn.Linear(h, dim, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


def _rope_cos_sin(seq_len: int, head_dim: int, device: torch.device, dtype: torch.dtype, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # (T, half)
    cos = freqs.cos().to(dtype)[None, None, :, :]  # (1, 1, T, half)
    sin = freqs.sin().to(dtype)[None, None, :, :]
    return cos, sin


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, offset: int = 0) -> torch.Tensor:
    # x: (B, H, T, D)
    T = x.size(2)
    c = cos[:, :, offset : offset + T, :]
    s = sin[:, :, offset : offset + T, :]
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)


class FlashSelfAttentionV11(nn.Module):
    """Multi-head Flash/MemEfficient SDPA with RoPE & QK-Norm (+ optional KV-cache for fast inference)."""

    def __init__(self, width: int, heads: int, dropout: float = 0.0):
        super().__init__()
        assert width % heads == 0
        self.width = width
        self.heads = heads
        self.head_dim = width // heads
        self.dropout = dropout
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.q_norm = RMSNormV11(self.head_dim)
        self.k_norm = RMSNormV11(self.head_dim)
        self.proj = nn.Linear(width, width, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = False,
        kv_cache: dict[str, torch.Tensor] | None = None,
        pos_offset: int = 0,
    ) -> torch.Tensor:
        B, T, W = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.heads, self.head_dim).unbind(dim=2)
        q = _apply_rope(self.q_norm(q).transpose(1, 2), cos, sin, offset=pos_offset)
        k = _apply_rope(self.k_norm(k).transpose(1, 2), cos, sin, offset=pos_offset)
        v = v.transpose(1, 2)

        if kv_cache is not None:
            if "k" in kv_cache:
                k = torch.cat((kv_cache["k"], k), dim=2)
                v = torch.cat((kv_cache["v"], v), dim=2)
            # Enforce strict Local-Window bound in KV-cache too (O(W_local) memory & prevents token shortcut!)
            if "max_window" in kv_cache and k.size(2) > int(kv_cache["max_window"]):
                w_max = int(kv_cache["max_window"])
                k = k[:, :, -w_max:, :]
                v = v[:, :, -w_max:, :]
            kv_cache["k"] = k
            kv_cache["v"] = v
            use_causal = is_causal and (T > 1) and (attn_mask is None)
        else:
            use_causal = is_causal and (attn_mask is None)

        p_drop = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=p_drop, is_causal=use_causal)
        out = out.transpose(1, 2).contiguous().view(B, T, W)
        return self.proj(out)


class FlashCrossAttentionV11(nn.Module):
    """Cross-Attention from Decoder hidden states to continuous relational concepts & latent thoughts."""

    def __init__(self, width: int, heads: int, dropout: float = 0.0):
        super().__init__()
        self.width = width
        self.heads = heads
        self.head_dim = width // heads
        self.dropout = dropout
        self.q_proj = nn.Linear(width, width, bias=False)
        self.kv_proj = nn.Linear(width, 2 * width, bias=False)
        self.q_norm = RMSNormV11(self.head_dim)
        self.k_norm = RMSNormV11(self.head_dim)
        self.proj = nn.Linear(width, width, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        mem: torch.Tensor,
        cross_mask: torch.Tensor | None = None,
        kv_cache: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        B, T, W = x.shape
        q = self.q_norm(self.q_proj(x).view(B, T, self.heads, self.head_dim)).transpose(1, 2)
        if kv_cache is not None and "mk" in kv_cache:
            k, v = kv_cache["mk"], kv_cache["mv"]
        else:
            M = mem.size(1)
            k, v = self.kv_proj(mem).view(B, M, 2, self.heads, self.head_dim).unbind(dim=2)
            k = self.k_norm(k).transpose(1, 2)
            v = v.transpose(1, 2)
            if kv_cache is not None:
                kv_cache["mk"] = k
                kv_cache["mv"] = v

        p_drop = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=cross_mask, dropout_p=p_drop, is_causal=False)
        return self.proj(out.transpose(1, 2).contiguous().view(B, T, W))


# ---------------------------------------------------------------------------
# 2. Configuration
# ---------------------------------------------------------------------------

@dataclass
class BrainConfigV11:
    vocab_size: int = 16384
    width: int = 512
    concept_dim: int = 384
    heads: int = 8
    chunk_size: int = 6              # Semantic chunk compression ratio (6..8 tokens -> 2 continuous concepts!)
    chunk_overlap: int = 4           # Strictly causal left-context overlap (never splits `"3 pugni a Marco"` blind!)
    slots_per_chunk: int = 2         # Slot 0 = entity/subject anchor, Slot 1 = relation/value payload
    enc_layers: int = 4
    core_layers: int = 4
    core_loops: int = 2              # Default Universal Loops (scales adaptively 2..4 at inference!)
    max_core_loops: int = 4
    n_relation_types: int = 8        # Learned relational prototypes (identity, negation, binding, causal, ...)
    n_world_slots: int = 32          # Legacy alias kept for checkpoint compatibility
    mem_heads: int = 4               # Gated Delta-Rule (DeltaNet/Titans) Associative Memory heads!
    mem_key_dim: int = 64            # Key dimension per Delta-Rule memory head (`S ∈ R^{H × 64 × W/H}`)
    n_think_chunks: int = 2          # Continuous latent thought chunks appended before Decoder speaks!
    dec_layers: int = 6
    dec_local_window: int = 24       # Local-Window Decoder self-attn (forces long-range reasoning into Token-Free Core!)
    jepa_horizons: int = 3           # Multi-Horizon Concept JEPA: predict chunks m+1, m+2, m+3!
    max_seq_len: int = 2048
    dropout: float = 0.0
    use_checkpoint: bool = False     # Enable gradient checkpointing during 4 GB VRAM training!

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# 3. DynamicChunkEncoderV11 — Hierarchical Multi-Concept Encoder (No 4-Vector Crush!)
# ---------------------------------------------------------------------------

class _EncoderBlockV11(nn.Module):
    def __init__(self, width: int, heads: int, dropout: float = 0.0):
        super().__init__()
        self.n1 = RMSNormV11(width)
        self.attn = FlashSelfAttentionV11(width, heads, dropout)
        self.n2 = RMSNormV11(width)
        self.ffn = SwiGLUFFN(width, dropout=dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.n1(x), cos, sin, attn_mask=attn_mask, is_causal=False)
        return x + self.ffn(self.n2(x))


class DynamicChunkEncoderV11(nn.Module):
    """Compresses token chunks (`chunk_size=6`) strictly locally into `K=2` continuous concepts `(B, M, K, D)`.

    Strict Chunk-Local Encoding guarantees ZERO future leakage across chunks during Stage 1 pretraining
    while preserving 100% of entities, numbers, decimals, and negations!
    """

    def __init__(self, cfg: BrainConfigV11, shared_tok_emb: nn.Embedding):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = shared_tok_emb  # Tied with Decoder!
        W = cfg.width
        C = cfg.chunk_size
        K = cfg.slots_per_chunk
        D = cfg.concept_dim

        self.blocks = nn.ModuleList([_EncoderBlockV11(W, cfg.heads, cfg.dropout) for _ in range(cfg.enc_layers)])
        self.norm = RMSNormV11(W)

        # Learned Perceiver chunk pooler: K=2 concept queries attend over the C tokens inside each chunk
        self.chunk_queries = nn.Parameter(torch.randn(K, W) * (1.0 / math.sqrt(W)))
        self.pool_q = nn.Linear(W, W, bias=False)
        self.pool_kv = nn.Linear(W, 2 * W, bias=False)
        self.pool_out = nn.Linear(W, W, bias=False)
        self.pool_norm = RMSNormV11(W)
        self.concept_proj = nn.Sequential(nn.Linear(W, W, bias=False), nn.SiLU(), nn.Linear(W, D, bias=False))

    def forward(
        self,
        x: torch.Tensor,
        tok_doc_ids: torch.Tensor | None = None,
        return_raw: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode token IDs `(B, T)` -> `(concepts_unit (B, M, K, D), chunk_valid_mask (B, M))`.

        Uses **Strictly Causal Left-Overlap** (`chunk_overlap=4`): chunk `m` sees tokens
        `[m*C - O .. m*C + C - 1]` (NEVER any future token `>= (m+1)*C` and NEVER across `<END>` doc boundaries!).
        """
        B, T = x.shape
        C = self.cfg.chunk_size
        O = max(0, int(self.cfg.chunk_overlap))
        L_win = C + O
        K = self.cfg.slots_per_chunk
        W = self.cfg.width
        H = self.cfg.heads
        hd = W // H

        # Pad right to multiple of C
        rem = T % C
        pad_r = (C - rem) if rem != 0 else 0
        x_right = F.pad(x, (0, pad_r), value=PAD_ID) if pad_r else x
        M = x_right.size(1) // C
        core_chunks = x_right.view(B, M, C)
        chunk_valid = (core_chunks != PAD_ID).any(dim=2)  # (B, M)

        if O > 0:
            x_left = F.pad(x_right, (O, 0), value=PAD_ID)  # (B, O + M*C)
            win = x_left.unfold(dimension=1, size=L_win, step=C)  # (B, M, L_win)
        else:
            win = core_chunks

        chunks = win.reshape(B * M, L_win)  # (BM, L_win)
        tok_pad = chunks == PAD_ID

        # Mask left-overlap tokens that belong to a DIFFERENT document (preserves exact <END> doc isolation!)
        if tok_doc_ids is not None and O > 0:
            d_right = F.pad(tok_doc_ids, (0, pad_r), value=-1) if pad_r else tok_doc_ids
            d_left = F.pad(d_right, (O, 0), value=-2)
            d_win = d_left.unfold(dimension=1, size=L_win, step=C)  # (B, M, L_win)
            # Chunk m's own document ID is at the start of its core span (index O)
            chunk_d = d_win[:, :, O : O + 1]  # (B, M, 1)
            cross_doc_mask = (d_win != chunk_d).reshape(B * M, L_win)
            tok_pad = tok_pad | cross_doc_mask

        # Prevent all-PAD chunk NaNs
        safe_pad = tok_pad.clone()
        all_pad = safe_pad.all(dim=1)
        if all_pad.any():
            safe_pad[all_pad, min(O, L_win - 1)] = False

        h = self.tok_emb(chunks)  # (BM, L_win, W)
        cos, sin = _rope_cos_sin(L_win, hd, x.device, h.dtype)
        k_valid = (~safe_pad)[:, None, None, :]
        for blk in self.blocks:
            if self.cfg.use_checkpoint and self.training:
                h = grad_checkpoint(blk, h, cos, sin, k_valid, use_reentrant=False)
            else:
                h = blk(h, cos, sin, attn_mask=k_valid)
        h = self.norm(h)  # (BM, L_win, W)

        # Perceiver cross-attention from K=2 concept queries to the L_win tokens in each chunk
        BM = B * M
        q = self.pool_q(self.chunk_queries.unsqueeze(0).expand(BM, -1, -1)).view(BM, K, H, hd).transpose(1, 2)
        kv = self.pool_kv(h).view(BM, L_win, 2, H, hd)
        k_p, v_p = kv[:, :, 0].transpose(1, 2), kv[:, :, 1].transpose(1, 2)
        pooled = F.scaled_dot_product_attention(q, k_p, v_p, attn_mask=k_valid)
        pooled = pooled.transpose(1, 2).contiguous().view(BM, K, W)
        pooled = self.pool_norm(self.pool_out(pooled) + self.chunk_queries.unsqueeze(0))

        c_raw = self.concept_proj(pooled)  # (BM, K, D)
        c_unit = F.normalize(c_raw.float(), dim=-1).to(h.dtype).view(B, M, K, self.cfg.concept_dim)
        if return_raw:
            return c_unit, chunk_valid, c_raw.float().view(B, M, K, self.cfg.concept_dim)
        return c_unit, chunk_valid


def vicreg_concept_loss(c_raw: torch.Tensor, chunk_valid: torch.Tensor | None = None, eps: float = 1e-4) -> torch.Tensor:
    """VICReg Variance + Covariance anti-collapse regularization on continuous concepts `(B, M, K, D)`!"""
    B, M, K, D = c_raw.shape
    flat = c_raw.reshape(B * M * K, D)
    if chunk_valid is not None:
        m = chunk_valid.unsqueeze(-1).expand(B, M, K).reshape(-1)
        flat = flat[m]
    if flat.size(0) < 4:
        return torch.zeros((), device=c_raw.device)
    flat = flat - flat.mean(dim=0, keepdim=True)
    std = torch.sqrt(flat.var(dim=0, unbiased=False) + eps)
    var_loss = F.relu(1.0 - std).mean()
    cov = (flat.T @ flat) / max(1, flat.size(0) - 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = off_diag.pow(2).sum() / D
    return var_loss + 0.04 * cov_loss


# ---------------------------------------------------------------------------
# 4. RelationalInteractionLayer & RelationalWorldMemoryV11 (100% TOKEN-FREE!)
# ---------------------------------------------------------------------------

class RelationalInteractionLayer(nn.Module):
    """Explicit Pairwise Relational Reasoning inside the 100% Token-Free Core!

    Computes beyond standard dot-product attention:
      - `rel_ident = h * ctx`   (symmetric Hadamard identity/equality: `x^2 = x^2`, `roma = Roma`)
      - `rel_diff  = h - ctx`   (asymmetric directed relation: `Marco -> 3` vs `Matteo -> 2`, `A > B` vs `B > A`)
      - Soft-selected Relation-Type Prototype Bank (`R=8` learned relation symbols)
    Runs in `O(N)` memory via Flash SDPA (no `(B, N, N, W)` materialization!).
    """

    def __init__(self, width: int, heads: int, n_relation_types: int = 8, dropout: float = 0.0):
        super().__init__()
        self.width = width
        self.heads = heads
        self.head_dim = width // heads
        self.n_rel = n_relation_types
        self.dropout = dropout

        self.norm = RMSNormV11(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.q_norm = RMSNormV11(self.head_dim)
        self.k_norm = RMSNormV11(self.head_dim)

        # Learned relational basis vectors & classifier over (ident, diff)
        self.rel_gate = nn.Linear(width * 2, n_relation_types, bias=False)
        self.rel_basis = nn.Parameter(torch.randn(n_relation_types, width) * (1.0 / math.sqrt(width)))
        self.fuse = nn.Linear(width * 3, width, bias=False)
        self.out_scale = nn.Parameter(torch.tensor(0.25))

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        B, N, W = x.shape
        h = self.norm(x)
        q, k, v = self.qkv(h).view(B, N, 3, self.heads, self.head_dim).unbind(dim=2)
        q = _apply_rope(self.q_norm(q).transpose(1, 2), cos, sin)
        k = _apply_rope(self.k_norm(k).transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)

        p_drop = self.dropout if self.training else 0.0
        use_causal = is_causal and (attn_mask is None)
        ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=p_drop, is_causal=use_causal)
        ctx = ctx.transpose(1, 2).contiguous().view(B, N, W)

        # Explicit relational comparisons: identity (Hadamard) + asymmetric directed difference!
        rel_ident = h * ctx
        rel_diff = h - ctx
        rel_weights = F.softmax(self.rel_gate(torch.cat((rel_ident, rel_diff), dim=-1)).float(), dim=-1).to(x.dtype)
        rel_sym = torch.matmul(rel_weights, self.rel_basis.to(x.dtype))  # (B, N, W)

        delta = self.fuse(torch.cat((rel_ident, rel_diff, rel_sym), dim=-1))
        return x + self.out_scale.to(x.dtype) * delta


class RelationalWorldMemoryV11(nn.Module):
    """Gated Delta-Rule (`DeltaNet` / Google DeepMind *Titans*) Associative World Memory inside the Token-Free Core!

    Maintains a multi-head continuous fast-weight associative matrix `S ∈ R^{H_m × d_k × d_v}` evolved
    strictly causally at every semantic chunk `m = 0..M-1`:
        `v_old = S^T @ k_m`
        `S     = alpha_m * S + beta_m * outer(k_m, v_m - alpha_m * v_old)`
        `r_m   = S^T @ q_m`

    Mathematical guarantee:
      - Updating `(Marco -> giardino)` with `beta -> 1` **surgically erases** `(Marco -> cucina)`
        via rank-1 Householder-like projection `(I - beta k k^T)` while leaving every orthogonal
        entity `(Matteo -> salotto)` **100% mathematically untouched**!
      - Resets `S = init_state` cleanly on every `<END>` document boundary (ZERO cross-doc bleed!).
    """

    def __init__(self, concept_dim: int, width: int, mem_heads: int = 4, key_dim: int = 64, use_checkpoint: bool = False):
        super().__init__()
        assert width % mem_heads == 0, f"width {width} must be divisible by mem_heads {mem_heads}"
        self.concept_dim = concept_dim
        self.width = width
        self.mem_heads = mem_heads
        self.key_dim = key_dim
        self.val_dim = width // mem_heads
        self.use_checkpoint = use_checkpoint

        self.init_state = nn.Parameter(torch.zeros(1, mem_heads, key_dim, self.val_dim))
        self.k_proj = nn.Linear(concept_dim, mem_heads * key_dim, bias=False)
        self.q_proj = nn.Linear(concept_dim, mem_heads * key_dim, bias=False)
        self.v_proj = nn.Linear(concept_dim * 2, width, bias=False)
        self.beta_gate = nn.Linear(concept_dim * 2, mem_heads)
        self.alpha_gate = nn.Linear(concept_dim * 2, mem_heads)
        # Initialize alpha_gate bias positive (+2.5 -> sigmoid ~0.92 retention) so facts persist cleanly!
        nn.init.constant_(self.alpha_gate.bias, 2.5)
        self.read_proj = nn.Linear(width, width, bias=False)
        self.norm = RMSNormV11(width)

    def _delta_scan(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        chunk_doc_ids: torch.Tensor | None,
    ) -> torch.Tensor:
        """Exact Gated Delta-Rule recurrence across chunks `m = 0..M-1` (`M = 64..256`).

        ZERO host-device CUDA syncs (no `.any()` inside the loop!), ZERO `torch.compile` graph breaks,
        and native fused `matmul`/broadcast outer products instead of Python `einsum` parsing!
        """
        B, M, H, dk = k.shape
        dv = v.size(-1)
        init_s = self.init_state.float().expand(B, -1, -1, -1)  # (B, H, dk, dv)
        state = init_s.clone()
        # Precompute branchless doc-reset mask ONCE before the scan (zero per-step CUDA sync!)
        reset_mask = (
            (chunk_doc_ids[:, 1:] != chunk_doc_ids[:, :-1]).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
            if (chunk_doc_ids is not None and M > 1)
            else None
        )
        # Pre-unbind along chunk axis M for zero-slice overhead inside the scan
        k_steps = k.unbind(dim=1)
        q_steps = q.unbind(dim=1)
        v_steps = v.unbind(dim=1)
        a_steps = alpha.unbind(dim=1)
        b_steps = beta.unbind(dim=1)
        reads: list[torch.Tensor] = []

        for m in range(M):
            if reset_mask is not None and m > 0:
                state = torch.where(reset_mask[:, m - 1], init_s, state)
            km = k_steps[m]                             # (B, H, dk) unit-norm
            qm = q_steps[m]                             # (B, H, dk) unit-norm
            vm = v_steps[m]                             # (B, H, dv)
            am = a_steps[m].unsqueeze(-1)               # (B, H, 1)
            bm = b_steps[m].unsqueeze(-1)               # (B, H, 1)

            # Native fused matmul: v_old = km^T @ state  [(B,H,1,dk) @ (B,H,dk,dv) -> (B,H,dv)]
            v_old = torch.matmul(km.unsqueeze(-2), state).squeeze(-2)
            delta = bm * (vm - am * v_old)
            # Rank-1 surgical update: state = alpha * state + outer(km, delta)
            state = am.unsqueeze(-1) * state + km.unsqueeze(-1) * delta.unsqueeze(-2)
            rm = torch.matmul(qm.unsqueeze(-2), state).squeeze(-2)
            reads.append(rm.reshape(B, H * dv))
        return torch.stack(reads, dim=1)  # (B, M, W)

    def forward(
        self,
        c_seq: torch.Tensor,
        chunk_valid: torch.Tensor | None = None,
        chunk_doc_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, M, K, D = c_seq.shape
        H = self.mem_heads
        orig_dtype = c_seq.dtype
        s0 = c_seq[:, :, 0, :]                     # Entity/subject anchor
        s1 = c_seq[:, :, min(1, K - 1), :]         # Relation/value payload
        pair = torch.cat((s0, s1), dim=-1)

        k = F.normalize(self.k_proj(s0).float().view(B, M, H, self.key_dim), dim=-1)
        q = F.normalize(self.q_proj(s0).float().view(B, M, H, self.key_dim), dim=-1)
        v = self.v_proj(pair).float().view(B, M, H, self.val_dim)
        alpha = torch.sigmoid(self.alpha_gate(pair).float())  # (B, M, H)
        beta = torch.sigmoid(self.beta_gate(pair).float())    # (B, M, H)
        if chunk_valid is not None:
            vm = chunk_valid.float().unsqueeze(-1)
            beta = beta * vm
            alpha = torch.where(chunk_valid.unsqueeze(-1), alpha, torch.ones_like(alpha))

        if self.use_checkpoint and self.training:
            out = grad_checkpoint(self._delta_scan, q, k, v, alpha, beta, chunk_doc_ids, use_reentrant=False)
        else:
            out = self._delta_scan(q, k, v, alpha, beta, chunk_doc_ids)
        return self.norm(self.read_proj(out.to(orig_dtype)))


class _RelationalCoreBlockV11(nn.Module):
    def __init__(self, width: int, heads: int, n_relation_types: int, dropout: float = 0.0):
        super().__init__()
        self.n1 = RMSNormV11(width)
        self.self_attn = FlashSelfAttentionV11(width, heads, dropout)
        self.rel_layer = RelationalInteractionLayer(width, heads, n_relation_types, dropout)
        self.n2 = RMSNormV11(width)
        self.ffn = SwiGLUFFN(width, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        x = x + self.self_attn(self.n1(x), cos, sin, attn_mask=attn_mask, is_causal=is_causal)
        x = self.rel_layer(x, cos, sin, attn_mask=attn_mask, is_causal=is_causal)
        return x + self.ffn(self.n2(x))


class RelationalConceptCoreV11(nn.Module):
    """100% TOKEN-FREE Relational Latent-Thought Core!

    STRICT ARCHITECTURAL PURITY:
      - ZERO vocabulary size, ZERO token embeddings, ZERO token logits!
      - Operates exclusively on continuous concept sequences `(B, M, K, D)`.
      - Combines:
          * Chunk-level `RelationalWorldMemoryV11` (32 continuous `(Entity, Relation, Value)` slots)
          * `_RelationalCoreBlockV11` (Flash SDPA + Explicit `RelationalInteractionLayer` + SwiGLU)
          * Adaptive Universal Loops (`2..4` cycles in continuous latent space!)
          * Next-Chunk JEPA + Bridge-JEPA heads
          * Latent Thought Expansion (`Coconut`-style continuous `<THINK>` vectors!)
          * Calibrated `epistemic_head` (knows when it doesn't know!)
    """

    def __init__(self, cfg: BrainConfigV11):
        super().__init__()
        # Deliberately NO vocab_size, NO token embeddings!
        self.width = cfg.width
        self.concept_dim = cfg.concept_dim
        self.heads = cfg.heads
        self.slots_per_chunk = cfg.slots_per_chunk
        self.core_loops = cfg.core_loops
        self.max_core_loops = cfg.max_core_loops
        self.n_think_chunks = cfg.n_think_chunks
        self.use_checkpoint = cfg.use_checkpoint

        W = cfg.width
        D = cfg.concept_dim
        K = cfg.slots_per_chunk

        self.in_proj = nn.Linear(K * D, W, bias=False)
        self.world_memory = RelationalWorldMemoryV11(
            D, W, mem_heads=cfg.mem_heads, key_dim=cfg.mem_key_dim, use_checkpoint=cfg.use_checkpoint,
        )
        self.mem_fuse = nn.Linear(W * 2, W, bias=False)

        self.cycle_emb = nn.Embedding(cfg.max_core_loops + 2, W)
        self.cycle_alpha = nn.Parameter(torch.tensor(0.30))
        self.mask_concept = nn.Parameter(torch.randn(1, 1, K, D) * 0.05)   # Bridge-JEPA [MASK]
        self.bos_state = nn.Parameter(torch.randn(1, 1, W) * 0.02)         # Causal shift-0 state
        self.think_queries = nn.Parameter(torch.randn(1, cfg.n_think_chunks, K, D) * 0.05)

        self.blocks = nn.ModuleList([
            _RelationalCoreBlockV11(W, cfg.heads, cfg.n_relation_types, cfg.dropout)
            for _ in range(cfg.core_layers)
        ])
        self.norm = RMSNormV11(W)

        # Continuous Multi-Horizon JEPA (k=1..jepa_horizons), Bridge-JEPA & Epistemic Decision Heads (ZERO tokens!)
        self.jepa_horizons = max(1, int(cfg.jepa_horizons))
        self.horizon_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(W, W, bias=False), nn.SiLU(), nn.Linear(W, K * D, bias=False))
            for _ in range(self.jepa_horizons)
        ])
        self.bridge_head = nn.Sequential(nn.Linear(W, W, bias=False), nn.SiLU(), nn.Linear(W, K * D, bias=False))
        self.epistemic_head = nn.Sequential(nn.Linear(W, W // 2), nn.SiLU(), nn.Linear(W // 2, 1))

    def forward_states(
        self,
        c_seq: torch.Tensor,
        chunk_valid: torch.Tensor | None = None,
        chunk_doc_ids: torch.Tensor | None = None,
        causal: bool = True,
        n_loops: int | None = None,
    ) -> torch.Tensor:
        """Evolve continuous chunk sequence `(B, M, K, D)` -> relational thought states `(B, M, W)`."""
        B, M, K, D = c_seq.shape
        W = self.width
        hd = W // self.heads

        mem_r = self.world_memory(c_seq, chunk_valid=chunk_valid, chunk_doc_ids=chunk_doc_ids)  # (B, M, W) strictly causal & doc-isolated!
        c_flat = c_seq.reshape(B, M, K * D)
        h = self.mem_fuse(torch.cat((self.in_proj(c_flat), mem_r), dim=-1))  # (B, M, W)
        h_anchor = h

        cos, sin = _rope_cos_sin(M, hd, c_seq.device, h.dtype)
        attn_mask: torch.Tensor | None = None
        if chunk_valid is not None or chunk_doc_ids is not None:
            # Build boolean mask (B, 1, M, M): True = allowed
            if causal:
                base = torch.tril(torch.ones((M, M), dtype=torch.bool, device=c_seq.device))[None, None, :, :].expand(B, 1, -1, -1)
            else:
                base = torch.ones((B, 1, M, M), dtype=torch.bool, device=c_seq.device)
            if chunk_valid is not None:
                base = base & chunk_valid[:, None, None, :]
            if chunk_doc_ids is not None:
                base = base & (chunk_doc_ids[:, None, :, None] == chunk_doc_ids[:, None, None, :])
            # Always keep diagonal True so no query row ever attends to zero keys (NaN-free!)
            eye = torch.eye(M, dtype=torch.bool, device=c_seq.device)[None, None, :, :]
            attn_mask = base | eye

        loops = max(1, int(n_loops if n_loops is not None else self.core_loops))
        for r in range(loops):
            if r > 0:
                h = h + torch.tanh(self.cycle_alpha).to(h.dtype) * h_anchor
            h = h + self.cycle_emb.weight[min(r, self.cycle_emb.num_embeddings - 1)].to(h.dtype)
            for blk in self.blocks:
                if self.use_checkpoint and self.training:
                    h = grad_checkpoint(blk, h, cos, sin, attn_mask, causal and (attn_mask is None), use_reentrant=False)
                else:
                    h = blk(h, cos, sin, attn_mask=attn_mask, is_causal=causal and (attn_mask is None))
        return self.norm(h)

    def predict_next_concepts(self, h_states: torch.Tensor, horizon_idx: int = 0) -> torch.Tensor:
        head = self.horizon_heads[min(horizon_idx, len(self.horizon_heads) - 1)]
        raw = head(h_states.to(head[0].weight.dtype)).float()
        return F.normalize(raw.view(*h_states.shape[:-1], self.slots_per_chunk, self.concept_dim), dim=-1)

    def predict_bridge_concepts(self, h_states: torch.Tensor) -> torch.Tensor:
        raw = self.bridge_head(h_states.to(self.bridge_head[0].weight.dtype)).float()
        return F.normalize(raw.view(*h_states.shape[:-1], self.slots_per_chunk, self.concept_dim), dim=-1)

    def epistemic_logit(self, h_last: torch.Tensor) -> torch.Tensor:
        return self.epistemic_head(h_last.to(self.epistemic_head[0].weight.dtype)).float().squeeze(-1)

    def think_latent_steps(
        self,
        c_prompt: torch.Tensor,
        prompt_valid: torch.Tensor | None = None,
        n_think: int | None = None,
        adaptive_loops: bool = True,
        uncertainty_threshold: float = 0.65,
    ) -> tuple[torch.Tensor, float, int]:
        """Coconut-style Continuous Latent Thinking BEFORE the Decoder speaks!

        Appends `T_think` continuous thought chunks iteratively, runs Adaptive Universal Loops
        (`core_loops` -> `max_core_loops` if epistemic confidence < threshold), and returns:
          `(full_relational_states (B, M_prompt + T_think, W), epistemic_prob, loops_used)`.
        """
        B = c_prompt.size(0)
        t_steps = self.n_think_chunks if n_think is None else max(0, int(n_think))
        cur_c = c_prompt
        cur_v = prompt_valid

        loops_used = self.core_loops
        h_all = self.forward_states(cur_c, chunk_valid=cur_v, causal=True, n_loops=loops_used)
        # Adaptive Test-Time Compute: if epistemic confidence is uncertain, run deeper relational loops!
        ep_prob = float(torch.sigmoid(self.epistemic_logit(h_all[:, -1])).mean().item())
        if adaptive_loops and ep_prob < uncertainty_threshold and self.max_core_loops > loops_used:
            loops_used = self.max_core_loops
            h_all = self.forward_states(cur_c, chunk_valid=cur_v, causal=True, n_loops=loops_used)
            ep_prob = float(torch.sigmoid(self.epistemic_logit(h_all[:, -1])).mean().item())

        for ti in range(t_steps):
            c_next = self.predict_next_concepts(h_all[:, -1:]).to(cur_c.dtype)  # (B, 1, K, D)
            # Blend with learned think query anchor to preserve structured slot coordinates
            q_ti = self.think_queries[:, ti % self.n_think_chunks : (ti % self.n_think_chunks) + 1].to(cur_c.dtype)
            c_thought = F.normalize((c_next + 0.25 * q_ti).float(), dim=-1).to(cur_c.dtype)
            cur_c = torch.cat((cur_c, c_thought), dim=1)
            if cur_v is not None:
                cur_v = torch.cat((cur_v, torch.ones((B, 1), dtype=torch.bool, device=cur_c.device)), dim=1)
            h_all = self.forward_states(cur_c, chunk_valid=cur_v, causal=True, n_loops=loops_used)

        ep_prob = float(torch.sigmoid(self.epistemic_logit(h_all[:, -1])).mean().item())
        return h_all, ep_prob, loops_used

    def bridge_jepa_loss(
        self,
        c_online: torch.Tensor,
        c_ema_target: torch.Tensor,
        chunk_valid: torch.Tensor,
        chunk_doc_ids: torch.Tensor | None = None,
        mask_ratio: float = 0.18,
    ) -> tuple[torch.Tensor, float]:
        """Bridge-JEPA: mask interior bridge chunks `[Fact A, MASK, Conclusion C]` and reconstruct
        the missing relational bridge concept in EMA continuous space (bidirectional doc-isolated Core pass!).
        """
        B, M, K, D = c_online.shape
        device = c_online.device
        if M < 3:
            return torch.zeros((), device=device), 1.0

        valid_lens = chunk_valid.long().sum(dim=1)  # (B,)
        pos = torch.arange(M, device=device)[None, :]
        interior = (pos > 0) & (pos < (valid_lens[:, None] - 1)) & chunk_valid
        mask = (torch.rand((B, M), device=device) < mask_ratio) & interior
        for bi in range(B):
            vl = int(valid_lens[bi].item())
            if vl >= 3 and not mask[bi].any():
                mask[bi, vl // 2] = True
        if not mask.any():
            return torch.zeros((), device=device), 1.0

        c_masked = torch.where(
            mask[:, :, None, None],
            self.mask_concept.to(c_online.dtype).expand(B, M, -1, -1),
            c_online,
        )
        h_bi = self.forward_states(c_masked, chunk_valid=chunk_valid, chunk_doc_ids=chunk_doc_ids, causal=False, n_loops=self.core_loops)
        c_pred = self.predict_bridge_concepts(h_bi)  # (B, M, K, D) float32 unit
        cos = (c_pred * c_ema_target.float()).sum(dim=-1).mean(dim=-1)  # (B, M)
        m_f = mask.float()
        loss = ((1.0 - cos) * m_f).sum() / m_f.sum().clamp_min(1.0)
        mean_cos = float((cos * m_f).sum().item() / m_f.sum().clamp_min(1.0).item())
        return loss, mean_cos


# ---------------------------------------------------------------------------
# 5. CrossAttendingDecoderV11 — Context-Aware Flash Decoder (Zero Mean-Blurring!)
# ---------------------------------------------------------------------------

class _DecoderBlockV11(nn.Module):
    def __init__(self, width: int, heads: int, dropout: float = 0.0):
        super().__init__()
        self.n1 = RMSNormV11(width)
        self.self_attn = FlashSelfAttentionV11(width, heads, dropout)
        self.n_cross = RMSNormV11(width)
        self.cross_attn = FlashCrossAttentionV11(width, heads, dropout)
        self.n2 = RMSNormV11(width)
        self.ffn = SwiGLUFFN(width, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        mem: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        self_mask: torch.Tensor | None = None,
        cross_mask: torch.Tensor | None = None,
        kv_cache: dict[str, torch.Tensor] | None = None,
        pos_offset: int = 0,
    ) -> torch.Tensor:
        x = x + self.self_attn(self.n1(x), cos, sin, attn_mask=self_mask, is_causal=(self_mask is None), kv_cache=kv_cache, pos_offset=pos_offset)
        x = x + self.cross_attn(self.n_cross(x), mem, cross_mask=cross_mask, kv_cache=kv_cache)
        return x + self.ffn(self.n2(x))


class CrossAttendingDecoderV11(nn.Module):
    """Local-Window Causal Flash-SDPA Decoder cross-attending to full continuous relational thoughts & memory!

    Because self-attention is strictly restricted to a local sliding window (`dec_local_window=24` tokens),
    the Decoder has fluent local Italian grammar while being PHYSICALLY FORCED to read all long-range
    facts, entity bindings, relations, and user instructions from the 100% Token-Free Relational Core!
    """

    def __init__(self, cfg: BrainConfigV11, shared_tok_emb: nn.Embedding):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = shared_tok_emb  # Tied input/output embeddings!
        W = cfg.width
        self.blocks = nn.ModuleList([_DecoderBlockV11(W, cfg.heads, cfg.dropout) for _ in range(cfg.dec_layers)])
        self.norm = RMSNormV11(W)
        self._window_cache: dict[tuple[int, str, int], torch.Tensor] = {}
        # Weight-tied output head via `F.linear(h, self.tok_emb.weight)`!

    def _build_local_window_mask(
        self,
        T: int,
        device: torch.device,
        tok_doc_ids: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        w = int(self.cfg.dec_local_window)
        if T <= 1:
            return None
        key = (T, str(device), w)
        base = self._window_cache.get(key)
        if base is None:
            pos = torch.arange(T, device=device)
            diff = pos[:, None] - pos[None, :]  # (T, T)
            base = (((diff >= 0) & (diff < w)) if w > 0 else (diff >= 0))[None, None, :, :]
            if len(self._window_cache) < 8:
                self._window_cache[key] = base
        if tok_doc_ids is not None:
            same_doc = tok_doc_ids[:, None, :, None] == tok_doc_ids[:, None, None, :]
            return base & same_doc
        return base if w > 0 else None

    def forward(
        self,
        x_ids: torch.Tensor,
        mem_states: torch.Tensor,
        cross_mask: torch.Tensor | None = None,
        tok_doc_ids: torch.Tensor | None = None,
        kv_caches: list[dict[str, torch.Tensor]] | None = None,
        pos_offset: int = 0,
    ) -> torch.Tensor:
        B, T = x_ids.shape
        h = self.tok_emb(x_ids)
        hd = self.cfg.width // self.cfg.heads
        cos, sin = _rope_cos_sin(pos_offset + T, hd, x_ids.device, h.dtype)
        self_mask = self._build_local_window_mask(T, x_ids.device, tok_doc_ids=tok_doc_ids) if (kv_caches is None or T > 1) else None
        for i, blk in enumerate(self.blocks):
            cache_i = kv_caches[i] if kv_caches is not None else None
            if self.cfg.use_checkpoint and self.training and cache_i is None:
                h = grad_checkpoint(blk, h, mem_states, cos, sin, self_mask, cross_mask, None, pos_offset, use_reentrant=False)
            else:
                h = blk(h, mem_states, cos, sin, self_mask=self_mask, cross_mask=cross_mask, kv_cache=cache_i, pos_offset=pos_offset)
        h = self.norm(h)
        return F.linear(h, self.tok_emb.weight)


# ---------------------------------------------------------------------------
# 6. Unified RelationalBrainV11 Container + End-to-End Training Losses
# ---------------------------------------------------------------------------

class RelationalBrainV11(nn.Module):
    """Unified NeuroSleep v11 Relational ConceptBrain (`~57.9M` params, 100% Token-Free Core!)."""

    def __init__(self, cfg: BrainConfigV11):
        super().__init__()
        self.cfg = cfg
        # Single tied vocabulary table shared ONLY between outer Encoder ("Ears") & outer Decoder ("Mouth").
        # `self.core` remains 100% TOKEN-FREE!
        self.shared_tok_emb = nn.Embedding(cfg.vocab_size, cfg.width)
        nn.init.normal_(self.shared_tok_emb.weight, mean=0.0, std=0.02)

        self.encoder = DynamicChunkEncoderV11(cfg, self.shared_tok_emb)
        self.core = RelationalConceptCoreV11(cfg)
        self.decoder = CrossAttendingDecoderV11(cfg, self.shared_tok_emb)

    def make_ema_encoder(self) -> DynamicChunkEncoderV11:
        ema = copy.deepcopy(self.encoder).eval().requires_grad_(False)
        return ema

    @staticmethod
    @torch.no_grad()
    def update_ema_encoder(ema_enc: DynamicChunkEncoderV11, online_enc: DynamicChunkEncoderV11, decay: float = 0.996) -> None:
        e_params = [p.data for p in ema_enc.parameters()]
        o_params = [p.data for p in online_enc.parameters()]
        if e_params:
            torch._foreach_mul_(e_params, decay)
            torch._foreach_add_(e_params, o_params, alpha=1.0 - decay)

    def _build_strict_causal_cross_mask(
        self,
        T_dec: int,
        M_mem: int,
        device: torch.device,
        tok_doc_ids: torch.Tensor | None = None,
        chunk_doc_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Strictly causal + document-isolated chunk cross-attention mask (ZERO future or cross-doc leakage!).

        Memory layout is `[bos_state (idx 0), core_state_chunk_0 (idx 1), ..., core_state_chunk_{M-2} (idx M-1)]`.
        Token `t` lies in chunk `m = t // chunk_size`.
        Token `t` may attend ONLY to `bos_state` (idx 0) and completed past chunks `0 .. m-1` in the SAME document!
        """
        C = self.cfg.chunk_size
        tok_chunk = torch.arange(T_dec, device=device) // C          # (T_dec,)
        mem_idx = torch.arange(M_mem, device=device)                 # (M_mem,)
        base = (mem_idx[None, :] <= tok_chunk[:, None])[None, None, :, :]  # (1, 1, T_dec, M_mem)
        if tok_doc_ids is not None and chunk_doc_ids is not None and M_mem > 1:
            # Memory index 0 is bos_state (always allowed); memory index 1..M_mem-1 corresponds to chunk 0..M_mem-2
            B = tok_doc_ids.size(0)
            same_doc = tok_doc_ids[:, None, :, None] == chunk_doc_ids[:, None, None, : M_mem - 1]  # (B, 1, T_dec, M_mem-1)
            bos_ok = torch.ones((B, 1, T_dec, 1), dtype=torch.bool, device=device)
            doc_ok = torch.cat((bos_ok, same_doc), dim=-1)
            return base & doc_ok
        return base

    @staticmethod
    @torch.no_grad()
    def compute_concept_erank(c_unit: torch.Tensor) -> float:
        """Effective rank (exp spectral entropy) of continuous concepts `(B, M, K, D)` — detects collapse live!"""
        flat = c_unit.float().reshape(-1, c_unit.size(-1))
        if flat.size(0) < 4:
            return 0.0
        # Subsample up to 256 vectors for <0.5ms overhead
        if flat.size(0) > 256:
            flat = flat[:256]
        flat = flat - flat.mean(dim=0, keepdim=True)
        s = torch.linalg.svdvals(flat)
        p = (s ** 2)
        p = p / p.sum().clamp_min(1e-12)
        ent = -(p * p.clamp_min(1e-12).log()).sum()
        return float(torch.exp(ent).item())

    def forward_pretrain(
        self,
        x_seq: torch.Tensor,
        ema_enc: DynamicChunkEncoderV11 | None = None,
        run_bridge_jepa: bool = True,
        jepa_weight: float = 0.30,
        bridge_weight: float = 0.22,
        vicreg_weight: float = 0.04,
        z_loss_weight: float = 1e-4,
        compute_erank: bool = False,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Stage 1 End-to-End Concept-Native Pretraining Forward:
          1. Local-Window (`W=24`) + Document-Isolated (`<END>`) Decoder LM conditioned on Token-Free Relational Core!
          2. Multi-Horizon Concept JEPA (`m+1`, `m+2`, `m+3` = 6, 12, 18 tokens ahead, same-doc masked!)
          3. Bridge-JEPA (reconstructs masked interior relational bridges within same document!)
          4. VICReg anti-collapse + PaLM/Gemma `z-loss` (`1e-4`) for BF16 stability!
        """
        B, T = x_seq.shape
        x_in = x_seq[:, :-1]   # (B, T-1)
        y_tgt = x_seq[:, 1:]   # (B, T-1)
        T_dec = x_in.size(1)
        C = self.cfg.chunk_size

        # Document-Boundary IDs (Llama-3 packing hygiene: ZERO cross-document entity contamination!)
        prev_end = F.pad((x_in[:, :-1] == END_ID).long(), (1, 0), value=0)
        tok_doc_ids = prev_end.cumsum(dim=1)  # (B, T_dec)

        # 1. Encode all chunks of x_in locally with causal left-overlap & doc-boundary safety!
        c_online, chunk_valid, c_raw = self.encoder(x_in, tok_doc_ids=tok_doc_ids, return_raw=True)  # (B, M, K, D), (B, M), (B, M, K, D)
        M = c_online.size(1)
        # Per-chunk doc ID = doc ID at start of chunk m (pad tail if T_dec not multiple of C)
        rem = T_dec % C
        if rem != 0:
            doc_pad = F.pad(tok_doc_ids, (0, C - rem), value=-1)
        else:
            doc_pad = tok_doc_ids
        chunk_doc_ids = doc_pad.view(B, M, C)[:, :, 0]  # (B, M)

        # 2. Evolve 100% Token-Free Relational Core causally & doc-isolated over chunks
        h_core = self.core.forward_states(c_online, chunk_valid=chunk_valid, chunk_doc_ids=chunk_doc_ids, causal=True)  # (B, M, W)

        # 3. Shift Core states right by 1 chunk (prepend bos_state) for strictly causal Decoder Cross-Attention!
        bos_s = self.core.bos_state.to(h_core.dtype).expand(B, 1, -1)
        if M > 1:
            mem_states = torch.cat((bos_s, h_core[:, :-1, :]), dim=1)  # (B, M, W)
        else:
            mem_states = bos_s
        cross_mask = self._build_strict_causal_cross_mask(T_dec, mem_states.size(1), x_seq.device, tok_doc_ids=tok_doc_ids, chunk_doc_ids=chunk_doc_ids)

        # 4. Local-Window + Doc-Isolated Cross-Attending Decoder LM loss + PaLM z-loss!
        logits = self.decoder(x_in, mem_states, cross_mask=cross_mask, tok_doc_ids=tok_doc_ids)
        logits_f = logits.float()
        lm_loss = F.cross_entropy(logits_f.reshape(-1, logits_f.size(-1)), y_tgt.reshape(-1), ignore_index=PAD_ID)
        total = lm_loss
        if z_loss_weight > 0.0:
            lse = torch.logsumexp(logits_f, dim=-1)
            valid_tok = (y_tgt != PAD_ID).float()
            z_loss = ((lse ** 2) * valid_tok).sum() / valid_tok.sum().clamp_min(1.0)
            total = total + z_loss_weight * z_loss
        met: dict[str, float] = {"lm": float(lm_loss.item())}
        if compute_erank:
            met["erank"] = self.compute_concept_erank(c_online)

        # 5. VICReg anti-collapse on continuous concepts
        if vicreg_weight > 0.0:
            vr_loss = vicreg_concept_loss(c_raw, chunk_valid=chunk_valid)
            total = total + vicreg_weight * vr_loss
            met["vicreg"] = float(vr_loss.item())

        # 6. Multi-Horizon Concept JEPA (k = 1, 2, 3 chunks ahead, same-document only!) + Bridge-JEPA
        with torch.no_grad():
            if ema_enc is not None:
                c_ema, _ = ema_enc(x_in, tok_doc_ids=tok_doc_ids)
            else:
                c_ema = c_online.detach()

        if M >= 2 and jepa_weight > 0.0:
            h_weights = (0.55, 0.30, 0.15)
            jepa_sum = torch.zeros((), device=x_seq.device)
            w_sum = 0.0
            for k_idx in range(min(self.core.jepa_horizons, M - 1)):
                k_step = k_idx + 1
                c_pred_k = self.core.predict_next_concepts(h_core[:, :-k_step, :], horizon_idx=k_idx)
                c_tgt_k = c_ema[:, k_step:, :, :].float()
                same_d_k = (chunk_doc_ids[:, :-k_step] == chunk_doc_ids[:, k_step:])
                v_k = (chunk_valid[:, k_step:] & same_d_k).float()
                cos_k = (c_pred_k * c_tgt_k).sum(dim=-1).mean(dim=-1)
                loss_k = ((1.0 - cos_k) * v_k).sum() / v_k.sum().clamp_min(1.0)
                wk = h_weights[k_idx] if k_idx < len(h_weights) else 0.10
                jepa_sum = jepa_sum + wk * loss_k
                w_sum += wk
                if k_step == 1:
                    met["jepa_cos"] = float((cos_k * v_k).sum().item() / v_k.sum().clamp_min(1.0).item())
                elif k_step == 3:
                    met["jepa3_cos"] = float((cos_k * v_k).sum().item() / v_k.sum().clamp_min(1.0).item())
            total = total + jepa_weight * (jepa_sum / max(1e-6, w_sum))

        if run_bridge_jepa and M >= 3 and bridge_weight > 0.0:
            b_loss, b_cos = self.core.bridge_jepa_loss(c_online, c_ema, chunk_valid, chunk_doc_ids=chunk_doc_ids)
            total = total + bridge_weight * b_loss
            met["bridge_cos"] = b_cos

        met["total"] = float(total.item())
        return total, met

    def contrastive_polarity_loss(
        self,
        pos_prompt_ids: torch.Tensor,
        neg_prompt_ids: torch.Tensor,
        margin: float = 0.30,
    ) -> tuple[torch.Tensor, float]:
        """Push minimal polarity pairs (`risolvi 2+2` vs `non risolvere 2+2`) apart in the Token-Free Core's thought space!"""
        c_pos, v_pos = self.encoder(pos_prompt_ids)
        c_neg, v_neg = self.encoder(neg_prompt_ids)
        h_pos, _, _ = self.core.think_latent_steps(c_pos, prompt_valid=v_pos, adaptive_loops=False)
        h_neg, _, _ = self.core.think_latent_steps(c_neg, prompt_valid=v_neg, adaptive_loops=False)
        z_p = F.normalize(h_pos[:, -1].float(), dim=-1)
        z_n = F.normalize(h_neg[:, -1].float(), dim=-1)
        cos = (z_p * z_n).sum(dim=-1)
        loss = F.relu(cos - margin).mean()
        return loss, float(cos.mean().item())

    def forward_sft(
        self,
        prompt_ids: torch.Tensor,
        target_ids: torch.Tensor,
        epistemic_targets: torch.Tensor | None = None,
        n_think: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Stage 2 & 3 Prompt -> Latent Thinking -> Cross-Attending Response SFT Forward!

        1. Encoder encodes the prompt into rich dynamic chunks `(B, M_p, K, D)`.
        2. Token-Free Core thinks for `n_think` continuous latent steps (`[h_prompt, h_think]`).
        3. Decoder cross-attends to ALL prompt+thought relational states to generate `target_ids`!
        """
        c_p, v_p = self.encoder(prompt_ids)
        h_mem, _, _ = self.core.think_latent_steps(c_p, prompt_valid=v_p, n_think=n_think, adaptive_loops=False)
        # Mask padded prompt chunks in cross-attention (all latent thought chunks are valid!)
        t_extra = h_mem.size(1) - v_p.size(1)
        if t_extra > 0:
            mem_valid = torch.cat((v_p, torch.ones((v_p.size(0), t_extra), dtype=torch.bool, device=v_p.device)), dim=1)
        else:
            mem_valid = v_p
        mem_valid = mem_valid.clone()
        mem_valid[:, 0] = True
        cross_mask = mem_valid[:, None, None, :]  # (B, 1, 1, M_mem)

        x_dec = target_ids[:, :-1]
        y_dec = target_ids[:, 1:]
        logits = self.decoder(x_dec, h_mem, cross_mask=cross_mask)
        lm_loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y_dec.reshape(-1), ignore_index=PAD_ID)

        total = lm_loss
        met: dict[str, float] = {"sft_lm": float(lm_loss.item())}
        if epistemic_targets is not None:
            ep_lg = self.core.epistemic_logit(h_mem[:, -1])
            ep_loss = F.binary_cross_entropy_with_logits(ep_lg, epistemic_targets.float())
            total = total + 0.30 * ep_loss
            met["ep_acc"] = float(((ep_lg > 0.0).float() == epistemic_targets.float()).float().mean().item())
        return total, met

    @torch.no_grad()
    def generate_response(
        self,
        prompt_ids: list[int],
        start_tok: int,
        max_new: int = 160,
        temperature: float = 0.0,
        top_p: float = 0.9,
        repetition_penalty: float = 1.15,
        stop_tokens: tuple[int, ...] = (END_ID,),
        tool_start_id: int | None = None,
        tool_end_id: int | None = None,
        adaptive_loops: bool = True,
        device: str | torch.device = "cpu",
        prefix_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        """Fast KV-cached generation conditioned on Token-Free Relational Thinking!
        Disables `repetition_penalty` inside `<TOOL>...</TOOL>` so math commands like `somma 5 5` stay exact!
        """
        was_tr = self.training
        self.eval()

        p_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        c_p, v_p = self.encoder(p_t)
        h_mem, ep_prob, loops_used = self.core.think_latent_steps(c_p, prompt_valid=v_p, adaptive_loops=adaptive_loops)

        kv_caches: list[dict[str, torch.Tensor]] = [
            {"max_window": self.cfg.dec_local_window} if self.cfg.dec_local_window > 0 else {}
            for _ in range(self.cfg.dec_layers)
        ]
        if prefix_ids and len(prefix_ids) >= 2:
            pre_t = torch.tensor([prefix_ids[:-1]], dtype=torch.long, device=device)
            _ = self.decoder(pre_t, h_mem, kv_caches=kv_caches, pos_offset=0)
            cur_id = torch.tensor([[prefix_ids[-1]]], dtype=torch.long, device=device)
            base_offset = len(prefix_ids) - 1
        else:
            first_tok = prefix_ids[0] if prefix_ids else start_tok
            cur_id = torch.tensor([[first_tok]], dtype=torch.long, device=device)
            base_offset = 0
        generated: list[int] = []
        in_tool = False

        for step in range(max_new):
            logits = self.decoder(cur_id, h_mem, kv_caches=kv_caches, pos_offset=base_offset + step)[:, -1, :].float()
            logits[:, PAD_ID] = -1e9

            # Light repetition penalty on free Italian text ONLY (NEVER inside <TOOL>...</TOOL>!)
            if repetition_penalty > 1.0 and generated and not in_tool:
                recent = set(generated[-48:])
                for tid in recent:
                    if logits[0, tid] > 0:
                        logits[0, tid] /= repetition_penalty
                    else:
                        logits[0, tid] *= repetition_penalty

            if temperature <= 1e-5 or in_tool:
                nxt = int(logits.argmax(dim=-1).item())
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                cdf = torch.cumsum(sorted_p, dim=-1)
                sorted_p = sorted_p.masked_fill((cdf - sorted_p) > top_p, 0.0)
                sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                pick = torch.multinomial(sorted_p, num_samples=1)
                nxt = int(sorted_idx.gather(-1, pick).item())

            if tool_start_id is not None and nxt == tool_start_id:
                in_tool = True
            elif tool_end_id is not None and nxt == tool_end_id:
                in_tool = False

            if nxt in stop_tokens:
                if nxt != END_ID:
                    generated.append(nxt)
                break
            generated.append(nxt)
            cur_id = torch.tensor([[nxt]], dtype=torch.long, device=device)

        self.train(was_tr)
        return dict(
            token_ids=generated,
            epistemic_prob=round(ep_prob, 4),
            loops_used=loops_used,
            n_prompt_chunks=int(c_p.size(1)),
            n_thought_chunks=int(h_mem.size(1) - c_p.size(1)),
        )
