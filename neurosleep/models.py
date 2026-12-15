"""Generic neural architectures for NeuroSleep (~0.5M - 1.5M parameters, RTX 3050 friendly).

All architectures are 100% task-agnostic sequence models operating on raw token streams:
  <question tokens ... => <answer tokens ... <END>>

No column indices, no digit-specific masks, no Python guidance at inference time.

Supported variants (via ModelConfig):
  - arch="causal":        Standard causal Transformer + optional bottom LSTM (previous baseline)
  - arch="prefix_hybrid": Prefix-LM (bidirectional on prompt up to '=', causal on answer)
                          + Prefix BiGRU (strictly on prompt, zero answer leakage)
                          + Causal GRU across the full sequence
                          + ALiBi / NoPE attention + optional weight-shared looping (loops > 1)
  - arch="prefix_alibi":  Pure Prefix-LM Transformer with ALiBi (no recurrence, clean ablation)
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from neurosleep.cuda_shift import shift_bookmark_cuda
from neurosleep.vocab import END, EQ, PAD, VOCAB_SIZE


@dataclass(frozen=True)
class ModelConfig:
    arch: str = "prefix_hybrid"  # "causal" | "prefix_hybrid" | ... | "prefix_pointer_v7" | "recurrent_concept_v8"
    vocab_size: int = VOCAB_SIZE
    width: int = 128
    depth: int = 4
    heads: int = 4
    loops: int = 1
    pos: str = "alibi"           # "none" | "alibi"
    recurrent: bool = True
    dropout: float = 0.0
    # v8 Recurrent-Concept Pointer extensions (backward-compatible defaults for v1..v7!)
    core_loops: int = 2
    moe_experts: int = 0
    moe_top_k: int = 2
    moe_expert_dim: int = 320

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def alibi_slopes(heads: int) -> torch.Tensor:
    """Half local/medium ALiBi slopes + half unconstrained global (slope 0.0) heads."""
    if heads == 1:
        return torch.tensor([0.0])
    n_local = max(1, heads // 2)
    n_global = heads - n_local
    ratio = 2.0 ** (-4.0 / max(n_local, 1))
    slopes = [ratio ** (i + 1) for i in range(n_local)] + [0.0] * n_global
    return torch.tensor(slopes, dtype=torch.float32)


def prefix_lengths_from_tokens(x: torch.Tensor) -> torch.Tensor:
    """Find prefix length (index of first EQ + 1) per batch row; falls back to full length if no EQ."""
    B, T = x.shape
    is_eq = x == EQ
    has_eq = is_eq.any(dim=1)
    first_eq = is_eq.float().argmax(dim=1)
    return torch.where(has_eq, first_eq + 1, torch.full((B,), T, device=x.device, dtype=torch.long))


def build_attention_bias(B: int, T: int, heads: int, device: torch.device,
                         prefix_lens: torch.Tensor | None,
                         slopes: torch.Tensor | None,
                         pad_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Return float additive attention bias of shape (B, heads, T, T).

    If prefix_lens is None: purely causal mask.
    If prefix_lens is provided: Prefix-LM mask (bidirectional on [0, p), causal on [p, T)).
    """
    idx = torch.arange(T, device=device)
    # Causal allowed: j <= i
    allowed = idx[None, :] <= idx[:, None]  # (T, T)
    if prefix_lens is not None:
        # Allowed if j <= i OR (i < p AND j < p)
        q_in_pfx = idx[None, :] < prefix_lens[:, None]          # (B, T)
        k_in_pfx = idx[None, :] < prefix_lens[:, None]          # (B, T)
        pfx_bi = q_in_pfx[:, :, None] & k_in_pfx[:, None, :]    # (B, T, T)
        allowed = allowed[None, :, :] | pfx_bi                  # (B, T, T)
    else:
        allowed = allowed[None, :, :].expand(B, T, T)

    if pad_mask is not None:
        # Never attend to PAD keys (except self-fallback if row is all PAD)
        not_pad = ~pad_mask[:, None, :]                         # (B, 1, T)
        allowed = allowed & not_pad

    bias = torch.zeros((B, heads, T, T), device=device, dtype=torch.float32)
    if slopes is not None:
        dist = (idx[:, None] - idx[None, :]).abs().float()      # (T, T)
        bias = -slopes.to(device)[None, :, None, None] * dist[None, None, :, :]
        bias = bias.expand(B, heads, T, T).clone()

    bias = bias.masked_fill(~allowed[:, None, :, :], float("-inf"))
    return bias


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Zhang & Sennrich 2019): faster and OOD-length-stable."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * rms).to(x.dtype) * self.weight


class SparseMoEFFN(nn.Module):
    """Concept-Expert Sparse Top-K SwiGLU FFN (strictly token-wise, zero future leakage, Switch load-balancing).

    With n_experts=8, top_k=2, expert_dim=320: active FLOPs per token match a 640-dim dense SwiGLU
    (faster than v7's 704-dim FFN!) while providing ~2.8x modular parameter capacity to prevent
    cross-domain interference between 20-digit pointers, algebra, logic, and number theory.
    """

    def __init__(self, width: int, n_experts: int = 8, top_k: int = 2,
                 expert_dim: int = 320, dropout: float = 0.0):
        super().__init__()
        self.width = width
        self.n_experts = n_experts
        self.top_k = min(top_k, n_experts)
        self.expert_dim = expert_dim
        self.router = nn.Linear(width, n_experts, bias=False)
        scale_in = 1.0 / math.sqrt(width)
        scale_out = 1.0 / math.sqrt(expert_dim)
        self.w_gate = nn.Parameter(torch.empty(n_experts, width, expert_dim).uniform_(-scale_in, scale_in))
        self.w_up = nn.Parameter(torch.empty(n_experts, width, expert_dim).uniform_(-scale_in, scale_in))
        self.w_down = nn.Parameter(torch.empty(n_experts, expert_dim, width).uniform_(-scale_out, scale_out))
        self.drop = nn.Dropout(dropout)
        self.last_aux_loss: torch.Tensor | None = None
        self.last_expert_usage: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, W = x.shape
        router_logits = self.router(x.float())
        probs = F.softmax(router_logits, dim=-1)  # (B, T, E)
        top_vals, top_idx = torch.topk(probs, self.top_k, dim=-1)  # (B, T, K)
        top_gates = (top_vals / top_vals.sum(dim=-1, keepdim=True).clamp_min(1e-7)).to(x.dtype)

        # Switch-Transformer load-balancing auxiliary loss (only kept when grad is enabled -> zero eval leak)
        one_hot = F.one_hot(top_idx, self.n_experts).float().sum(dim=-2) / float(self.top_k)  # (B, T, E)
        f_e = one_hot.mean(dim=(0, 1))
        p_e = probs.mean(dim=(0, 1))
        self.last_aux_loss = (self.n_experts * (f_e * p_e).sum()) if torch.is_grad_enabled() else None
        self.last_expert_usage = f_e.detach()

        # Exact-Sparse Single-Sort Top-K dispatch:
        # Computes ONLY the K selected experts per token (4x less FLOPs & 4x less activation VRAM than dense-E!),
        # with a single contiguous token permutation and 1 tiny bincount read per block (zero per-expert nonzero syncs).
        N = B * T
        K = self.top_k
        x_flat = x.reshape(N, W)
        if N <= 192:
            # Zero-sync fused Tensor-Core fast-path for decode_step & small batches (~5x faster inference, <1 MB VRAM!)
            E, D = self.n_experts, self.expert_dim
            gates_sparse = torch.zeros((N, E), dtype=x_flat.dtype, device=x.device)
            gates_sparse.scatter_(1, top_idx.reshape(N, K), top_gates.reshape(N, K))
            wg = self.w_gate.transpose(0, 1).reshape(W, E * D).to(x_flat.dtype)
            wu = self.w_up.transpose(0, 1).reshape(W, E * D).to(x_flat.dtype)
            wd = self.w_down.reshape(E * D, W).to(x_flat.dtype)
            gate = (x_flat @ wg).view(N, E, D)
            up = (x_flat @ wu).view(N, E, D)
            hidden = (F.silu(gate) * up) * gates_sparse.unsqueeze(-1)
            out = hidden.reshape(N, E * D) @ wd
            return self.drop(out.view(B, T, W))

        flat_e = top_idx.reshape(-1)                           # (N*K,)
        flat_g = top_gates.reshape(-1, 1)                      # (N*K, 1)
        order = torch.argsort(flat_e, stable=False)            # (N*K,)
        tok_ord = torch.div(order, K, rounding_mode="floor")   # (N*K,)
        x_sorted = x_flat.index_select(0, tok_ord)             # (N*K, W) contiguous!
        g_sorted = flat_g.index_select(0, order)               # (N*K, 1)
        counts = torch.bincount(flat_e, minlength=self.n_experts).tolist()

        y_sorted = torch.empty_like(x_sorted)
        off = 0
        for e, c in enumerate(counts):
            if c == 0:
                continue
            xe = x_sorted[off:off + c]
            wg = self.w_gate[e].to(xe.dtype)
            wu = self.w_up[e].to(xe.dtype)
            wd = self.w_down[e].to(xe.dtype)
            he = F.silu(xe @ wg) * (xe @ wu)
            y_sorted[off:off + c] = (he @ wd) * g_sorted[off:off + c]
            off += c
        out = torch.zeros_like(x_flat)
        out.index_add_(0, tok_ord, y_sorted.to(out.dtype))
        return self.drop(out.view(B, T, W))


class TransformerBlock(nn.Module):
    """Pre-norm Transformer block with SwiGLU (or SparseMoEFFN), optional RMSNorm + QK-Norm, and custom additive attention bias."""

    def __init__(self, width: int, heads: int, dropout: float = 0.0,
                 use_rmsnorm: bool = False, qk_norm: bool = False,
                 moe_experts: int = 0, moe_top_k: int = 2, moe_expert_dim: int = 320):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        norm_cls = RMSNorm if use_rmsnorm else nn.LayerNorm
        self.n1 = norm_cls(width)
        self.n2 = norm_cls(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.q_norm = RMSNorm(self.head_dim) if qk_norm else None
        self.k_norm = RMSNorm(self.head_dim) if qk_norm else None
        self.proj = nn.Linear(width, width)
        if moe_experts > 0:
            self.moe: SparseMoEFFN | None = SparseMoEFFN(width, moe_experts, moe_top_k, moe_expert_dim, dropout)
            self.w_gate = None
            self.w_up = None
            self.w_down = None
        else:
            self.moe = None
            hidden = int(width * 8 / 3)
            hidden = ((hidden + 31) // 32) * 32
            self.w_gate = nn.Linear(width, hidden)
            self.w_up = nn.Linear(width, hidden)
            self.w_down = nn.Linear(hidden, width)
        self.drop = nn.Dropout(dropout)

    def _ffn(self, h2: torch.Tensor) -> torch.Tensor:
        if self.moe is not None:
            return self.moe(h2)
        return self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))

    def _apply_qk_norm(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)
        return q, k

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        B, T, W = x.shape
        h = self.n1(x)
        qkv = self.qkv(h).view(B, T, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k = self._apply_qk_norm(q, k)
        q = q.transpose(1, 2)  # (B, H, T, D)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if q.is_cuda:
            drop_p = self.drop.p if self.training else 0.0
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_bias.to(q.dtype), dropout_p=drop_p,
            )
            out = torch.nan_to_num(out, nan=0.0)
        else:
            # Explicit matmul in float32 on CPU for deterministic parity
            scale = 1.0 / math.sqrt(self.head_dim)
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale + attn_bias
            probs = F.softmax(scores, dim=-1)
            probs = torch.nan_to_num(probs, nan=0.0)
            if self.drop.p > 0 and self.training:
                probs = self.drop(probs)
            out = torch.matmul(probs, v.float()).to(x.dtype)
        out = out.transpose(1, 2).contiguous().view(B, T, W)
        x = x + self.drop(self.proj(out))
        h2 = self.n2(x)
        ff = self._ffn(h2)
        return x + self.drop(ff)

    def forward_prefill(self, x: torch.Tensor, attn_bias: torch.Tensor,
                        max_len: int | None = None
                        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        B, T, W = x.shape
        h = self.n1(x)
        qkv = self.qkv(h).view(B, T, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k = self._apply_qk_norm(q, k)
        q = q.transpose(1, 2)
        k_f = k.transpose(1, 2).float()
        v_f = v.transpose(1, 2).float()
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q.float(), k_f.transpose(-2, -1)) * scale + attn_bias
        probs = torch.nan_to_num(F.softmax(scores, dim=-1), nan=0.0)
        out = torch.matmul(probs, v_f).to(x.dtype)
        out = out.transpose(1, 2).contiguous().view(B, T, W)
        x = x + self.proj(out)
        h2 = self.n2(x)
        ff = self._ffn(h2)
        cap = max(T, max_len) if max_len is not None else T
        if cap > T:
            k_buf = torch.empty((B, self.heads, cap, self.head_dim), dtype=torch.float32, device=x.device)
            v_buf = torch.empty((B, self.heads, cap, self.head_dim), dtype=torch.float32, device=x.device)
            k_buf[:, :, :T, :] = k_f
            v_buf[:, :, :T, :] = v_f
            cache = {"k": k_buf[:, :, :T, :], "v": v_buf[:, :, :T, :], "k_buf": k_buf, "v_buf": v_buf, "pos": T}
        else:
            cache = {"k": k_f, "v": v_f}
        return x + ff, cache

    def forward_step(self, x_tok: torch.Tensor, cache: dict[str, torch.Tensor],
                     slopes: torch.Tensor | None) -> torch.Tensor:
        """Exact single-token causal decode step using pre-allocated static KV cache."""
        B, _, W = x_tok.shape
        h = self.n1(x_tok)
        qkv = self.qkv(h).view(B, 1, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k = self._apply_qk_norm(q, k)
        q_f = q.transpose(1, 2).float()  # (B, H, 1, D)
        k_new = k.transpose(1, 2).float()
        v_new = v.transpose(1, 2).float()
        if "k_buf" in cache and cache["pos"] < cache["k_buf"].size(2):
            pos = cache["pos"]
            cache["k_buf"][:, :, pos:pos + 1, :] = k_new
            cache["v_buf"][:, :, pos:pos + 1, :] = v_new
            T_cur = pos + 1
            cache["pos"] = T_cur
            k_f = cache["k_buf"][:, :, :T_cur, :]
            v_f = cache["v_buf"][:, :, :T_cur, :]
        else:
            k_f = torch.cat((cache["k"], k_new), dim=2)
            v_f = torch.cat((cache["v"], v_new), dim=2)
            T_cur = k_f.size(2)
        cache["k"] = k_f
        cache["v"] = v_f
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q_f, k_f.transpose(-2, -1)) * scale  # (B, H, 1, T_cur)
        if slopes is not None:
            dist = torch.arange(T_cur - 1, -1, -1, device=x_tok.device, dtype=torch.float32)
            scores = scores - slopes[None, :, None, None] * dist[None, None, None, :]
        probs = torch.nan_to_num(F.softmax(scores, dim=-1), nan=0.0)
        out = torch.matmul(probs, v_f).to(x_tok.dtype)
        out = out.transpose(1, 2).contiguous().view(B, 1, W)
        x_tok = x_tok + self.proj(out)
        h2 = self.n2(x_tok)
        ff = self._ffn(h2)
        return x_tok + ff


@torch.jit.script
def _shift_attention_recurrence(
    beta: torch.Tensor,
    gates: torch.Tensor,
    sharp: torch.Tensor,
    allowed: torch.Tensor,
    prefix_lens: torch.Tensor,
) -> torch.Tensor:
    """Compiled TorchScript kernel for Location-Aware Shift Attention with NTM sharpening (Graves 2014)."""
    B, H, T, _ = beta.shape
    min_pfx = int(prefix_lens.min().item())
    if min_pfx >= T:
        return beta
    alphas: list[torch.Tensor] = []
    for t in range(min_pfx):
        alphas.append(beta[:, :, t, :])
    alpha_prev = beta[:, :, min_pfx - 1, :] if min_pfx > 0 else beta[:, :, 0, :]
    zeros = torch.zeros((B, H, 1), dtype=beta.dtype, device=beta.device)
    for t in range(min_pfx, T):
        is_ans = (t >= prefix_lens).view(B, 1, 1)
        g_t = gates[:, t, :, :]
        gamma_t = sharp[:, t, :, :]  # (B, H, 1) in [1.0, 8.0]
        a_left = torch.cat((alpha_prev[:, :, 1:], zeros), dim=-1)
        a_right = torch.cat((zeros, alpha_prev[:, :, :-1]), dim=-1)
        blended = (
            g_t[:, :, 0:1] * beta[:, :, t, :]
            + g_t[:, :, 1:2] * a_left
            + g_t[:, :, 2:3] * alpha_prev
            + g_t[:, :, 3:4] * a_right
        )
        blended = blended * allowed[:, :, t, :]
        # Graves (2014) NTM sharpening: prevents attention blur over 20-100+ consecutive shifts!
        blended = blended.clamp_min(1e-7).pow(gamma_t) * allowed[:, :, t, :]
        blended = blended / blended.sum(dim=-1, keepdim=True).clamp_min(1e-7)
        alpha_t = torch.where(is_ans, blended, beta[:, :, t, :])
        alphas.append(alpha_t)
        alpha_prev = alpha_t
    return torch.stack(alphas, dim=2)


@torch.jit.script
def _shift_attention_recurrence_closed(
    beta: torch.Tensor,
    ctrl_h: torch.Tensor,
    v_f: torch.Tensor,
    read_gate_w: torch.Tensor,
    allowed: torch.Tensor,
    prefix_lens: torch.Tensor,
) -> torch.Tensor:
    """Closed-loop NTM Shift Attention with 5 generic Turing-head ops (hoisted kernel)."""
    B, H, T, _ = beta.shape
    min_pfx = int(prefix_lens.min().item())
    if min_pfx >= T:
        return beta
    beta_t = beta.permute(2, 0, 1, 3).contiguous()         # (T, B, H, T)
    allowed_t = allowed.permute(2, 0, 1, 3).contiguous()   # (T, B, H, T)
    ctrl_all = ctrl_h.transpose(0, 1).contiguous()         # (T, B, H, 6)
    is_ans_all = (torch.arange(T, device=beta.device)[:, None] >= prefix_lens[None, :]).view(T, B, 1, 1)
    v_ctrl = torch.matmul(v_f, read_gate_w)                # (B, H, T, 6)

    alphas: list[torch.Tensor] = []
    for t in range(min_pfx):
        alphas.append(beta_t[t])
    alpha_prev = beta_t[min_pfx - 1] if min_pfx > 0 else beta_t[0]
    zeros = torch.zeros((B, H, 1), dtype=beta.dtype, device=beta.device)
    eye_t = torch.eye(T, dtype=beta.dtype, device=beta.device)
    for t in range(min_pfx, T):
        ctrl_read = torch.matmul(alpha_prev.unsqueeze(2), v_ctrl).squeeze(2)
        ctrl_t = ctrl_all[t] + ctrl_read
        g_t = F.softmax(ctrl_t[:, :, :5] * 2.0, dim=-1)
        gamma_t = (2.0 + F.softplus(ctrl_t[:, :, 5:6])).clamp(max=10.0)
        if T > 1:
            a_left = torch.cat((alpha_prev[:, :, 0:1] + alpha_prev[:, :, 1:2], alpha_prev[:, :, 2:], zeros), dim=-1)
            a_right = torch.cat((zeros, alpha_prev[:, :, :-1]), dim=-1)
        else:
            a_left = alpha_prev
            a_right = alpha_prev
        prev_idx = t - 1 if t > 0 else 0
        blended = (
            g_t[:, :, 0:1] * beta_t[t]
            + g_t[:, :, 1:2] * a_left
            + g_t[:, :, 2:3] * alpha_prev
            + g_t[:, :, 3:4] * a_right
            + g_t[:, :, 4:5] * eye_t[prev_idx].view(1, 1, T)
        )
        blended = blended.clamp_min(1e-7).pow(gamma_t) * allowed_t[t]
        blended = blended / blended.sum(dim=-1, keepdim=True).clamp_min(1e-7)
        alpha_t = torch.where(is_ans_all[t], blended, beta_t[t])
        alphas.append(alpha_t)
        alpha_prev = alpha_t
    return torch.stack(alphas, dim=2)


@torch.jit.script
def _shift_attention_recurrence_gated(
    beta: torch.Tensor,
    ctrl_h: torch.Tensor,
    v_f: torch.Tensor,
    read_gate_w: torch.Tensor,
    allowed: torch.Tensor,
    prefix_lens: torch.Tensor,
) -> torch.Tensor:
    """Closed-loop 5-op NTM Shift Attention with learned scalar reset_gate (hoisted kernel)."""
    B, H, T, _ = beta.shape
    min_pfx = int(prefix_lens.min().item())
    if min_pfx >= T:
        return beta
    beta_t = beta.permute(2, 0, 1, 3).contiguous()         # (T, B, H, T)
    allowed_t = allowed.permute(2, 0, 1, 3).contiguous()   # (T, B, H, T)
    ctrl_all = ctrl_h.transpose(0, 1).contiguous()         # (T, B, H, 7)
    ctrl_base = ctrl_all[:, :, :, :6]
    r_gate_all = torch.sigmoid(ctrl_all[:, :, :, 6:7])     # (T, B, H, 1)
    is_ans_all = (torch.arange(T, device=beta.device)[:, None] >= prefix_lens[None, :]).view(T, B, 1, 1)
    v_ctrl = torch.matmul(v_f, read_gate_w)                # (B, H, T, 6)

    alphas: list[torch.Tensor] = []
    for t in range(min_pfx):
        alphas.append(beta_t[t])
    alpha_prev = beta_t[min_pfx - 1] if min_pfx > 0 else beta_t[0]
    zeros = torch.zeros((B, H, 1), dtype=beta.dtype, device=beta.device)
    eye_t = torch.eye(T, dtype=beta.dtype, device=beta.device)
    for t in range(min_pfx, T):
        ctrl_read = torch.matmul(alpha_prev.unsqueeze(2), v_ctrl).squeeze(2)
        ctrl_t = ctrl_base[t] + r_gate_all[t] * ctrl_read
        g_t = F.softmax(ctrl_t[:, :, :5] * 2.0, dim=-1)
        gamma_t = (2.0 + F.softplus(ctrl_t[:, :, 5:6])).clamp(max=10.0)
        if T > 1:
            a_left = torch.cat((alpha_prev[:, :, 0:1] + alpha_prev[:, :, 1:2], alpha_prev[:, :, 2:], zeros), dim=-1)
            a_right = torch.cat((zeros, alpha_prev[:, :, :-1]), dim=-1)
        else:
            a_left = alpha_prev
            a_right = alpha_prev
        prev_idx = t - 1 if t > 0 else 0
        blended = (
            g_t[:, :, 0:1] * beta_t[t]
            + g_t[:, :, 1:2] * a_left
            + g_t[:, :, 2:3] * alpha_prev
            + g_t[:, :, 3:4] * a_right
            + g_t[:, :, 4:5] * eye_t[prev_idx].view(1, 1, T)
        )
        blended = blended.clamp_min(1e-7).pow(gamma_t) * allowed_t[t]
        blended = blended / blended.sum(dim=-1, keepdim=True).clamp_min(1e-7)
        alpha_t = torch.where(is_ans_all[t], blended, beta_t[t])
        alphas.append(alpha_t)
        alpha_prev = alpha_t
    return torch.stack(alphas, dim=2)


@torch.jit.script
def _shift_attention_recurrence_bookmark(
    beta: torch.Tensor,
    ctrl_h: torch.Tensor,
    v_f: torch.Tensor,
    read_gate_w: torch.Tensor,
    allowed: torch.Tensor,
    prefix_lens: torch.Tensor,
) -> torch.Tensor:
    """Closed-loop 6-op NTM Shift Attention with learned reset_gate + generic Bookmark register m_t.

    100% task-agnostic, strictly causal (zero future leakage):
      ctrl_h[..., :6]: [content, left(-1), stay(0), right(+1), anchor(t-1), jump_bookmark(m_{t-1})]
      ctrl_h[..., 6:7]: sharpening logit (gamma >= 2)
      ctrl_h[..., 7:8]: r_gate logit -> sigmoid modulates r_{t-1} closed-loop tape read feedback
      ctrl_h[..., 8:9]: save_gate logit -> w_save = sigmoid updates m_t = w_save*alpha_t + (1-w_save)*m_{t-1}
    """
    B, H, T, _ = beta.shape
    min_pfx = int(prefix_lens.min().item())
    if min_pfx >= T:
        return beta
    beta_t = beta.permute(2, 0, 1, 3).contiguous()         # (T, B, H, T)
    allowed_t = allowed.permute(2, 0, 1, 3).contiguous()   # (T, B, H, T)
    ctrl_all = ctrl_h.transpose(0, 1).contiguous()         # (T, B, H, 9)
    ctrl_base = ctrl_all[:, :, :, :7]
    r_gate_all = torch.sigmoid(ctrl_all[:, :, :, 7:8])     # (T, B, H, 1)
    save_gate_all = torch.sigmoid(ctrl_all[:, :, :, 8:9])  # (T, B, H, 1)
    is_ans_all = (torch.arange(T, device=beta.device)[:, None] >= prefix_lens[None, :]).view(T, B, 1, 1)
    v_ctrl = torch.matmul(v_f, read_gate_w)                # (B, H, T, 7)

    alphas: list[torch.Tensor] = []
    for t in range(min_pfx):
        alphas.append(beta_t[t])
    alpha_prev = beta_t[min_pfx - 1] if min_pfx > 0 else beta_t[0]
    m_prev = alpha_prev
    zeros = torch.zeros((B, H, 1), dtype=beta.dtype, device=beta.device)
    eye_t = torch.eye(T, dtype=beta.dtype, device=beta.device)
    for t in range(min_pfx, T):
        ctrl_read = torch.matmul(alpha_prev.unsqueeze(2), v_ctrl).squeeze(2)
        ctrl_t = ctrl_base[t] + r_gate_all[t] * ctrl_read
        g_t = F.softmax(ctrl_t[:, :, :6] * 2.0, dim=-1)
        gamma_t = (2.0 + F.softplus(ctrl_t[:, :, 6:7])).clamp(max=10.0)
        if T > 1:
            a_left = torch.cat((alpha_prev[:, :, 0:1] + alpha_prev[:, :, 1:2], alpha_prev[:, :, 2:], zeros), dim=-1)
            a_right = torch.cat((zeros, alpha_prev[:, :, :-1]), dim=-1)
        else:
            a_left = alpha_prev
            a_right = alpha_prev
        prev_idx = t - 1 if t > 0 else 0
        blended = (
            g_t[:, :, 0:1] * beta_t[t]
            + g_t[:, :, 1:2] * a_left
            + g_t[:, :, 2:3] * alpha_prev
            + g_t[:, :, 3:4] * a_right
            + g_t[:, :, 4:5] * eye_t[prev_idx].view(1, 1, T)
            + g_t[:, :, 5:6] * m_prev
        )
        blended = blended.clamp_min(1e-7).pow(gamma_t) * allowed_t[t]
        blended = blended / blended.sum(dim=-1, keepdim=True).clamp_min(1e-7)
        is_a = is_ans_all[t]
        alpha_t = torch.where(is_a, blended, beta_t[t])
        w_s = save_gate_all[t]
        m_upd = w_s * alpha_t + (1.0 - w_s) * m_prev
        m_prev = torch.where(is_a, m_upd, alpha_t)
        alphas.append(alpha_t)
        alpha_prev = alpha_t
    return torch.stack(alphas, dim=2)


@torch.jit.script
def _shift_attention_recurrence_dual_bookmark(
    beta: torch.Tensor,
    ctrl_h: torch.Tensor,
    v_f: torch.Tensor,
    read_gate_w: torch.Tensor,
    allowed: torch.Tensor,
    prefix_lens: torch.Tensor,
) -> torch.Tensor:
    """Closed-loop 7-op NTM Shift Attention with learned reset_gate + Dual Bookmark stack (m1_t, m2_t).

    100% task-agnostic, strictly causal (zero future leakage):
      ctrl_h[..., :7]:  [content, left(-1), stay(0), right(+1), anchor(t-1), jump_m1, jump_m2]
      ctrl_h[..., 7:8]: sharpening logit (gamma >= 2)
      ctrl_h[..., 8:9]: r_gate logit -> sigmoid modulates r_{t-1} closed-loop tape read feedback
      ctrl_h[..., 9:10]: save_gate_1 -> m1_t = w1*alpha_t + (1-w1)*m1_{t-1}
      ctrl_h[..., 10:11]: save_gate_2 -> m2_t = w2*alpha_t + (1-w2)*m2_{t-1}
    """
    B, H, T, _ = beta.shape
    min_pfx = int(prefix_lens.min().item())
    if min_pfx >= T:
        return beta
    beta_t = beta.permute(2, 0, 1, 3).contiguous()          # (T, B, H, T)
    allowed_t = allowed.permute(2, 0, 1, 3).contiguous()    # (T, B, H, T)
    ctrl_all = ctrl_h.transpose(0, 1).contiguous()          # (T, B, H, 11)
    ctrl_base = ctrl_all[:, :, :, :8]
    r_gate_all = torch.sigmoid(ctrl_all[:, :, :, 8:9])      # (T, B, H, 1)
    save1_all = torch.sigmoid(ctrl_all[:, :, :, 9:10])      # (T, B, H, 1)
    save2_all = torch.sigmoid(ctrl_all[:, :, :, 10:11])     # (T, B, H, 1)
    is_ans_all = (torch.arange(T, device=beta.device)[:, None] >= prefix_lens[None, :]).view(T, B, 1, 1)
    v_ctrl = torch.matmul(v_f, read_gate_w)                 # (B, H, T, 8)

    alphas: list[torch.Tensor] = []
    for t in range(min_pfx):
        alphas.append(beta_t[t])
    alpha_prev = beta_t[min_pfx - 1] if min_pfx > 0 else beta_t[0]
    m1_prev = alpha_prev
    m2_prev = alpha_prev
    zeros = torch.zeros((B, H, 1), dtype=beta.dtype, device=beta.device)
    eye_t = torch.eye(T, dtype=beta.dtype, device=beta.device)
    for t in range(min_pfx, T):
        ctrl_read = torch.matmul(alpha_prev.unsqueeze(2), v_ctrl).squeeze(2)
        ctrl_t = ctrl_base[t] + r_gate_all[t] * ctrl_read
        g_t = F.softmax(ctrl_t[:, :, :7] * 2.0, dim=-1)
        gamma_t = (2.0 + F.softplus(ctrl_t[:, :, 7:8])).clamp(max=10.0)
        if T > 1:
            a_left = torch.cat((alpha_prev[:, :, 0:1] + alpha_prev[:, :, 1:2], alpha_prev[:, :, 2:], zeros), dim=-1)
            a_right = torch.cat((zeros, alpha_prev[:, :, :-1]), dim=-1)
        else:
            a_left = alpha_prev
            a_right = alpha_prev
        prev_idx = t - 1 if t > 0 else 0
        blended = (
            g_t[:, :, 0:1] * beta_t[t]
            + g_t[:, :, 1:2] * a_left
            + g_t[:, :, 2:3] * alpha_prev
            + g_t[:, :, 3:4] * a_right
            + g_t[:, :, 4:5] * eye_t[prev_idx].view(1, 1, T)
            + g_t[:, :, 5:6] * m1_prev
            + g_t[:, :, 6:7] * m2_prev
        )
        blended = blended.clamp_min(1e-7).pow(gamma_t) * allowed_t[t]
        blended = blended / blended.sum(dim=-1, keepdim=True).clamp_min(1e-7)
        is_a = is_ans_all[t]
        alpha_t = torch.where(is_a, blended, beta_t[t])
        w1 = save1_all[t]
        w2 = save2_all[t]
        m1_prev = torch.where(is_a, w1 * alpha_t + (1.0 - w1) * m1_prev, alpha_t)
        m2_prev = torch.where(is_a, w2 * alpha_t + (1.0 - w2) * m2_prev, alpha_t)
        alphas.append(alpha_t)
        alpha_prev = alpha_t
    return torch.stack(alphas, dim=2)


class ShiftTransformerBlock(nn.Module):
    """Generic Transformer block with Location-Aware Shift Attention + NTM Sharpening (Graves 2014).

    100% task-agnostic: during prompt encoding (t < prefix_len), uses standard bidirectional content attention.
    During autoregressive generation (t >= prefix_len), each head learns a convex gate over:
      [jump by content, shift LEFT (-1), STAY (0), shift RIGHT (+1)]
      + [ANCHOR(t-1)] when closed_loop=True
      + [JUMP_BOOKMARK(m_{t-1})] when bookmark=True (generic saved tape-position register per head!)
    Strictly causal on answer positions (zero future leakage).
    """

    def __init__(self, width: int, heads: int, dropout: float = 0.0,
                 closed_loop: bool = False, gated_reset: bool = False,
                 bookmark: bool = False, dual_bookmark: bool = False,
                 use_rmsnorm: bool = False, qk_norm: bool = False,
                 logit_cap: float = 0.0, moe_experts: int = 0,
                 moe_top_k: int = 2, moe_expert_dim: int = 320):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.logit_cap = float(logit_cap)
        self.closed_loop = closed_loop
        self.gated_reset = gated_reset and closed_loop
        self.dual_bookmark = dual_bookmark and self.gated_reset
        self.bookmark = (bookmark or dual_bookmark) and self.gated_reset
        self.n_ctrl = 11 if self.dual_bookmark else (9 if self.bookmark else (7 if self.gated_reset else (6 if closed_loop else 5)))
        norm_cls = RMSNorm if use_rmsnorm else nn.LayerNorm
        self.n1 = norm_cls(width)
        self.n2 = norm_cls(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.q_norm = RMSNorm(self.head_dim) if qk_norm else None
        self.k_norm = RMSNorm(self.head_dim) if qk_norm else None
        self.gate = nn.Linear(width, heads * self.n_ctrl)
        if closed_loop:
            read_dim = 8 if self.dual_bookmark else (7 if self.bookmark else 6)
            self.read_gate_w = nn.Parameter(torch.randn(1, heads, self.head_dim, read_dim) * 0.02)
        else:
            self.read_gate_w = None
        self.proj = nn.Linear(width, width)
        if moe_experts > 0:
            self.moe: SparseMoEFFN | None = SparseMoEFFN(width, moe_experts, moe_top_k, moe_expert_dim, dropout)
            self.w_gate = None
            self.w_up = None
            self.w_down = None
        else:
            self.moe = None
            hidden = int(width * 8 / 3)
            hidden = ((hidden + 31) // 32) * 32
            self.w_gate = nn.Linear(width, hidden)
            self.w_up = nn.Linear(width, hidden)
            self.w_down = nn.Linear(hidden, width)
        self.drop = nn.Dropout(dropout)

    def _ffn(self, h2: torch.Tensor) -> torch.Tensor:
        if self.moe is not None:
            return self.moe(h2)
        return self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))

    def _apply_qk_norm(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)
        return q, k

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor,
                prefix_lens: torch.Tensor | None = None) -> torch.Tensor:
        B, T, W = x.shape
        H, D = self.heads, self.head_dim
        h = self.n1(x)
        qkv = self.qkv(h).view(B, T, 3, H, D)
        q, k, v = qkv.unbind(dim=2)
        q, k = self._apply_qk_norm(q, k)
        q = q.transpose(1, 2)  # (B, H, T, D)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scale = 1.0 / math.sqrt(D)
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
        if self.logit_cap > 0.0:
            scores = self.logit_cap * torch.tanh(scores / self.logit_cap)
        scores = scores + attn_bias
        beta = torch.nan_to_num(F.softmax(scores, dim=-1), nan=0.0)  # (B, H, T, T)

        allowed = torch.isfinite(attn_bias).float()  # (B, H, T, T)
        ctrl = self.gate(h).float().view(B, T, H, self.n_ctrl)

        if prefix_lens is None:
            prefix_lens = torch.ones(B, device=x.device, dtype=torch.long)

        v_f = v.float()
        if self.dual_bookmark and self.read_gate_w is not None:
            rw = self.read_gate_w.float()
            alpha = shift_bookmark_cuda(beta, ctrl, v_f, rw, allowed, prefix_lens, n_bm=2)
            if alpha is None:
                alpha = _shift_attention_recurrence_dual_bookmark(beta, ctrl, v_f, rw, allowed, prefix_lens)
        elif self.bookmark and self.read_gate_w is not None:
            rw = self.read_gate_w.float()
            alpha = shift_bookmark_cuda(beta, ctrl, v_f, rw, allowed, prefix_lens, n_bm=1)
            if alpha is None:
                alpha = _shift_attention_recurrence_bookmark(beta, ctrl, v_f, rw, allowed, prefix_lens)
        elif self.gated_reset and self.read_gate_w is not None:
            alpha = _shift_attention_recurrence_gated(beta, ctrl, v_f, self.read_gate_w.float(), allowed, prefix_lens)
        elif self.closed_loop and self.read_gate_w is not None:
            alpha = _shift_attention_recurrence_closed(beta, ctrl, v_f, self.read_gate_w.float(), allowed, prefix_lens)
        else:
            gates = F.softmax(ctrl[..., :4] * 2.0, dim=-1)
            sharp = (2.0 + F.softplus(ctrl[..., 4:5])).clamp(max=10.0)
            alpha = _shift_attention_recurrence(beta, gates, sharp, allowed, prefix_lens)

        if self.drop.p > 0 and self.training:
            alpha = self.drop(alpha)
        out = torch.matmul(alpha, v_f).to(x.dtype)
        out = out.transpose(1, 2).contiguous().view(B, T, W)
        x = x + self.drop(self.proj(out))
        h2 = self.n2(x)
        ff = self._ffn(h2)
        return x + self.drop(ff)

    def forward_prefill(self, x: torch.Tensor, shift_bias: torch.Tensor,
                        max_len: int | None = None
                        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Prefill on full prompt [0, q_len) (all tokens in prefix -> standard bidirectional beta)."""
        B, T, W = x.shape
        H, D = self.heads, self.head_dim
        h = self.n1(x)
        qkv = self.qkv(h).view(B, T, 3, H, D)
        q, k, v = qkv.unbind(dim=2)
        q, k = self._apply_qk_norm(q, k)
        q_f = q.transpose(1, 2).float()
        k_f = k.transpose(1, 2).float()
        v_f = v.transpose(1, 2).float()
        scale = 1.0 / math.sqrt(D)
        scores = torch.matmul(q_f, k_f.transpose(-2, -1)) * scale
        if self.logit_cap > 0.0:
            scores = self.logit_cap * torch.tanh(scores / self.logit_cap)
        scores = scores + shift_bias
        beta = torch.nan_to_num(F.softmax(scores, dim=-1), nan=0.0)
        out = torch.matmul(beta, v_f).to(x.dtype)
        out = out.transpose(1, 2).contiguous().view(B, T, W)
        x = x + self.proj(out)
        h2 = self.n2(x)
        ff = self._ffn(h2)
        alpha_last = beta[:, :, -1, :]  # (B, H, T)
        cap = max(T, max_len) if max_len is not None else T
        if cap > T:
            k_buf = torch.empty((B, H, cap, D), dtype=torch.float32, device=x.device)
            v_buf = torch.empty((B, H, cap, D), dtype=torch.float32, device=x.device)
            k_buf[:, :, :T, :] = k_f
            v_buf[:, :, :T, :] = v_f
            cache: dict[str, torch.Tensor] = {
                "k": k_buf[:, :, :T, :], "v": v_buf[:, :, :T, :],
                "k_buf": k_buf, "v_buf": v_buf, "pos": T,
                "alpha_prev": alpha_last, "m_prev": alpha_last, "m2_prev": alpha_last,
                "zeros": torch.zeros((B, H, 1), dtype=torch.float32, device=x.device),
            }
            if self.closed_loop and self.read_gate_w is not None:
                vc_init = torch.matmul(v_f, self.read_gate_w.float())
                vc_buf = torch.empty((B, H, cap, vc_init.size(-1)), dtype=torch.float32, device=x.device)
                vc_buf[:, :, :T, :] = vc_init
                cache["v_ctrl"] = vc_buf[:, :, :T, :]
                cache["vc_buf"] = vc_buf
        else:
            cache = {
                "k": k_f, "v": v_f, "alpha_prev": alpha_last, "m_prev": alpha_last, "m2_prev": alpha_last,
            }
            if self.closed_loop and self.read_gate_w is not None:
                cache["v_ctrl"] = torch.matmul(v_f, self.read_gate_w.float())
        return x + ff, cache

    def forward_step(self, x_tok: torch.Tensor, cache: dict[str, torch.Tensor]) -> torch.Tensor:
        """Exact single-token causal Shift decode step using pre-allocated static KV/v_ctrl buffers."""
        B, _, W = x_tok.shape
        H, D = self.heads, self.head_dim
        h = self.n1(x_tok)
        qkv = self.qkv(h).view(B, 1, 3, H, D)
        q, k, v = qkv.unbind(dim=2)
        q, k = self._apply_qk_norm(q, k)
        q_f = q.transpose(1, 2).float()   # (B, H, 1, D)
        k_new = k.transpose(1, 2).float()
        v_new = v.transpose(1, 2).float()
        use_static = ("k_buf" in cache and cache["pos"] < cache["k_buf"].size(2))
        if use_static:
            pos = cache["pos"]
            cache["k_buf"][:, :, pos:pos + 1, :] = k_new
            cache["v_buf"][:, :, pos:pos + 1, :] = v_new
            T_cur = pos + 1
            cache["pos"] = T_cur
            k_f = cache["k_buf"][:, :, :T_cur, :]
            v_f = cache["v_buf"][:, :, :T_cur, :]
        else:
            k_f = torch.cat((cache["k"], k_new), dim=2)
            v_f = torch.cat((cache["v"], v_new), dim=2)
            T_cur = k_f.size(2)
        cache["k"] = k_f
        cache["v"] = v_f

        scale = 1.0 / math.sqrt(D)
        scores = torch.matmul(q_f, k_f.transpose(-2, -1)) * scale  # (B, H, 1, T_cur)
        if self.logit_cap > 0.0:
            scores = self.logit_cap * torch.tanh(scores / self.logit_cap)
        beta_t = torch.nan_to_num(F.softmax(scores, dim=-1), nan=0.0).squeeze(2)  # (B, H, T_cur)
        ctrl_t = self.gate(h).float().view(B, H, self.n_ctrl)

        zeros = cache["zeros"] if "zeros" in cache else torch.zeros((B, H, 1), dtype=torch.float32, device=x_tok.device)
        alpha_prev_short = cache["alpha_prev"]  # (B, H, T_cur - 1)
        alpha_prev = torch.cat((alpha_prev_short, zeros), dim=-1)  # (B, H, T_cur)

        if self.closed_loop and self.read_gate_w is not None:
            v_ctrl_new = torch.matmul(v_new, self.read_gate_w.float())
            if use_static and "vc_buf" in cache:
                cache["vc_buf"][:, :, T_cur - 1:T_cur, :] = v_ctrl_new
                v_ctrl = cache["vc_buf"][:, :, :T_cur, :]
            else:
                v_ctrl = torch.cat((cache["v_ctrl"], v_ctrl_new), dim=2)
            cache["v_ctrl"] = v_ctrl
            ctrl_read = torch.matmul(alpha_prev.unsqueeze(2), v_ctrl).squeeze(2)
            if self.dual_bookmark:
                r_gate = torch.sigmoid(ctrl_t[:, :, 8:9])
                c = ctrl_t[:, :, :8] + r_gate * ctrl_read
                g_t = F.softmax(c[:, :, :7] * 2.0, dim=-1)
                gamma_t = (2.0 + F.softplus(c[:, :, 7:8])).clamp(max=10.0)
            elif self.bookmark:
                r_gate = torch.sigmoid(ctrl_t[:, :, 7:8])
                c = ctrl_t[:, :, :7] + r_gate * ctrl_read
                g_t = F.softmax(c[:, :, :6] * 2.0, dim=-1)
                gamma_t = (2.0 + F.softplus(c[:, :, 6:7])).clamp(max=10.0)
            elif self.gated_reset:
                r_gate = torch.sigmoid(ctrl_t[:, :, 6:7])
                c = ctrl_t[:, :, :6] + r_gate * ctrl_read
                g_t = F.softmax(c[:, :, :5] * 2.0, dim=-1)
                gamma_t = (2.0 + F.softplus(c[:, :, 5:6])).clamp(max=10.0)
            else:
                c = ctrl_t + ctrl_read
                g_t = F.softmax(c[:, :, :5] * 2.0, dim=-1)
                gamma_t = (2.0 + F.softplus(c[:, :, 5:6])).clamp(max=10.0)
        else:
            g_t = F.softmax(ctrl_t[:, :, :4] * 2.0, dim=-1)
            gamma_t = (2.0 + F.softplus(ctrl_t[:, :, 4:5])).clamp(max=10.0)

        if T_cur > 1:
            if self.closed_loop:
                a_left = torch.cat((alpha_prev[:, :, 0:1] + alpha_prev[:, :, 1:2], alpha_prev[:, :, 2:], zeros), dim=-1)
            else:
                a_left = torch.cat((alpha_prev[:, :, 1:], zeros), dim=-1)
            a_right = torch.cat((zeros, alpha_prev[:, :, :-1]), dim=-1)
        else:
            a_left = alpha_prev
            a_right = alpha_prev

        blended = (
            g_t[:, :, 0:1] * beta_t
            + g_t[:, :, 1:2] * a_left
            + g_t[:, :, 2:3] * alpha_prev
            + g_t[:, :, 3:4] * a_right
        )
        if self.closed_loop:
            prev_idx = T_cur - 2 if T_cur >= 2 else 0
            blended = blended.clone()
            blended[:, :, prev_idx:prev_idx + 1] = blended[:, :, prev_idx:prev_idx + 1] + g_t[:, :, 4:5]
        if self.dual_bookmark:
            m1_prev = torch.cat((cache["m_prev"], zeros), dim=-1)
            m2_prev = torch.cat((cache["m2_prev"], zeros), dim=-1)
            blended = blended + g_t[:, :, 5:6] * m1_prev + g_t[:, :, 6:7] * m2_prev
        elif self.bookmark:
            m_prev = torch.cat((cache["m_prev"], zeros), dim=-1)
            blended = blended + g_t[:, :, 5:6] * m_prev

        blended = blended.clamp_min(1e-7).pow(gamma_t)
        alpha_t = blended / blended.sum(dim=-1, keepdim=True).clamp_min(1e-7)
        cache["alpha_prev"] = alpha_t
        if self.dual_bookmark:
            w1 = torch.sigmoid(ctrl_t[:, :, 9:10])
            w2 = torch.sigmoid(ctrl_t[:, :, 10:11])
            cache["m_prev"] = w1 * alpha_t + (1.0 - w1) * m1_prev
            cache["m2_prev"] = w2 * alpha_t + (1.0 - w2) * m2_prev
        elif self.bookmark:
            w_s = torch.sigmoid(ctrl_t[:, :, 8:9])
            cache["m_prev"] = w_s * alpha_t + (1.0 - w_s) * m_prev

        out = torch.matmul(alpha_t.unsqueeze(2), v_f).squeeze(2).to(x_tok.dtype)
        out = out.contiguous().view(B, 1, W)
        x_tok = x_tok + self.proj(out)
        h2 = self.n2(x_tok)
        ff = self._ffn(h2)
        return x_tok + ff


class MathNet(nn.Module):
    """Generic sequence model supporting Causal, Prefix-ALiBi, Prefix-Hybrid, Prefix-Pointer (v1/v2/v3/v4), and Looped variants."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        W = cfg.width
        self.tok = nn.Embedding(cfg.vocab_size, W)
        self.is_v8 = cfg.arch == "recurrent_concept_v8"
        self.is_prefix = cfg.arch in (
            "prefix_hybrid", "prefix_alibi", "prefix_pointer", "prefix_pointer_v2",
            "prefix_pointer_v3", "prefix_pointer_v4", "prefix_pointer_v5",
            "prefix_pointer_v6", "prefix_pointer_v7", "recurrent_concept_v8",
        )
        use_v6_norm = cfg.arch in ("prefix_pointer_v6", "prefix_pointer_v7", "recurrent_concept_v8")
        norm_cls = RMSNorm if use_v6_norm else nn.LayerNorm

        if cfg.pos == "alibi":
            self.register_buffer("slopes", alibi_slopes(cfg.heads), persistent=False)
        else:
            self.slopes = None

        # Recurrence modules (all strictly leakage-free!)
        self.causal_rnn: nn.Module | None = None
        self.prefix_bigru: nn.Module | None = None
        self.prefix_proj: nn.Module | None = None
        self.mid_gru: nn.Module | None = None

        if cfg.arch == "causal" and cfg.recurrent:
            self.causal_rnn = nn.LSTM(W, W, batch_first=True)
        elif cfg.arch in (
            "prefix_hybrid", "prefix_pointer", "prefix_pointer_v2", "prefix_pointer_v3",
            "prefix_pointer_v4", "prefix_pointer_v5", "prefix_pointer_v6",
            "prefix_pointer_v7", "recurrent_concept_v8",
        ) and cfg.recurrent:
            # Bidirectional LSTM runs STRICTLY on [0, prefix_len) -> zero answer leakage, zero decay across 20-50d prompts
            self.prefix_bigru = nn.LSTM(W, W // 2, batch_first=True, bidirectional=True)
            self.prefix_norm = norm_cls(W)
            # Causal LSTM across full sequence (forget gate holds binary phase/carry states with zero exponential decay)
            self.causal_rnn = nn.LSTM(W, W, batch_first=True)
            self.causal_norm = norm_cls(W)
            # Second interleaved causal LSTM after the middle block for multi-step state tracking
            self.mid_gru = nn.LSTM(W, W, batch_first=True)
            self.mid_norm = norm_cls(W)

        if cfg.arch == "prefix_pointer":
            # Block 0 provides 8 independent NTM-sharpened Location-Aware Shift-Attention pointers!
            self.blocks = nn.ModuleList([
                ShiftTransformerBlock(W, cfg.heads, cfg.dropout, closed_loop=False) if i == 0
                else TransformerBlock(W, cfg.heads, cfg.dropout)
                for i in range(cfg.depth)
            ])
        elif cfg.arch == "prefix_pointer_v2":
            # Block 0: Closed-loop 5-op NTM ShiftTransformerBlock ([content, left, stay, right, anchor(t-1)] + r_{t-1} feedback!)
            # Block 1..depth-1: ALiBi TransformerBlocks (half local, half global)
            self.blocks = nn.ModuleList([
                ShiftTransformerBlock(W, cfg.heads, cfg.dropout, closed_loop=True) if i == 0
                else TransformerBlock(W, cfg.heads, cfg.dropout)
                for i in range(cfg.depth)
            ])
        elif cfg.arch == "prefix_pointer_v3":
            # Hierarchical Dual Closed-Loop Gated-Reset NTM Shift-Attention (Block 0 + Block 2)
            shift_layers = {0, 2} if cfg.depth >= 3 else {0}
            self.blocks = nn.ModuleList([
                ShiftTransformerBlock(W, cfg.heads, cfg.dropout, closed_loop=True, gated_reset=True) if i in shift_layers
                else TransformerBlock(W, cfg.heads, cfg.dropout)
                for i in range(cfg.depth)
            ])
        elif cfg.arch == "prefix_pointer_v4":
            # Hierarchical Dual Closed-Loop Gated-Reset + NTM Bookmark Shift-Attention (Block 0 + Block 2):
            # Each pointer head also maintains a generic causal saved-position register m_t for long-range jumps!
            shift_layers = {0, 2} if cfg.depth >= 3 else {0}
            self.blocks = nn.ModuleList([
                ShiftTransformerBlock(W, cfg.heads, cfg.dropout, closed_loop=True, gated_reset=True, bookmark=True) if i in shift_layers
                else TransformerBlock(W, cfg.heads, cfg.dropout)
                for i in range(cfg.depth)
            ])
        elif cfg.arch == "prefix_pointer_v5":
            # 3-Level Hierarchical Closed-Loop Gated-Reset + Dual-Bookmark Stack (m1_t, m2_t) Shift-Attention!
            # Interleaves Shift+DualBookmark at even blocks (0, 2, 4 for depth=6) with Global ALiBi blocks (1, 3, 5).
            shift_layers = {i for i in range(cfg.depth) if i % 2 == 0}
            self.blocks = nn.ModuleList([
                ShiftTransformerBlock(W, cfg.heads, cfg.dropout, closed_loop=True, gated_reset=True, dual_bookmark=True) if i in shift_layers
                else TransformerBlock(W, cfg.heads, cfg.dropout)
                for i in range(cfg.depth)
            ])
        elif cfg.arch == "prefix_pointer_v6":
            # Prefix-Pointer v6: 4-Level Dual-Bookmark Shift-Attention + RMSNorm + QK-Norm + SwiGLU FFN!
            # Interleaves Shift+DualBookmark at even blocks (0, 2, 4, 6 for depth=8) with Flash-SDPA ALiBi blocks (1, 3, 5, 7).
            # QK-Norm prevents attention logit blowup across deep stacks and long OOD sequences.
            shift_layers = {i for i in range(cfg.depth) if i % 2 == 0}
            self.blocks = nn.ModuleList([
                ShiftTransformerBlock(
                    W, cfg.heads, cfg.dropout,
                    closed_loop=True, gated_reset=True, dual_bookmark=True,
                    use_rmsnorm=True, qk_norm=True,
                ) if i in shift_layers
                else TransformerBlock(W, cfg.heads, cfg.dropout, use_rmsnorm=True, qk_norm=True)
                for i in range(cfg.depth)
            ])
        elif cfg.arch == "prefix_pointer_v7":
            # Prefix-Pointer v7: Scale-Invariant QK-Norm on ALL 8 blocks + Gemma-2 Logit Soft-Capping (30.0)!
            # Empirically validated by Stage 1 ablation: QK-Norm on Shift-Pointer blocks is ESSENTIAL for
            # length-invariant 12-20d OOD pointer grokking (without it: seen=100% but somma 12+12=0%, next_20d=0%;
            # with it: somma 12+12=84.4%, next_20d=93.8%, pv_20d=100% right out of Stage 1!).
            shift_layers = {i for i in range(cfg.depth) if i % 2 == 0}
            self.blocks = nn.ModuleList([
                ShiftTransformerBlock(
                    W, cfg.heads, cfg.dropout,
                    closed_loop=True, gated_reset=True, dual_bookmark=True,
                    use_rmsnorm=True, qk_norm=True, logit_cap=30.0,
                ) if i in shift_layers
                else TransformerBlock(W, cfg.heads, cfg.dropout, use_rmsnorm=True, qk_norm=True)
                for i in range(cfg.depth)
            ])
        elif cfg.arch == "recurrent_concept_v8":
            # NeuroSleep v8: Recurrent-Concept Pointer!
            # 3-Stage Modular Architecture (works for any even depth >= 4; default depth=8):
            #   - Encoder (blocks[0:enc_end]): dense Shift+DualBookmark + Flash-SDPA ALiBi
            #   - Recurrent Concept Core (blocks[enc_end:dec_start]): looped K=core_loops times with
            #     SparseMoEFFN (8 micro-experts Top-2), anchored residual injection, cycle embeddings,
            #     and strictly causal per-token stick-breaking ACT halting!
            #   - Decoder (blocks[dec_start:depth]): dense Shift+DualBookmark + Flash-SDPA ALiBi
            #   - JEPA Concept Projection Head on h_concept for cross-representation latent alignment!
            enc_end = 2 if cfg.depth >= 6 else 1
            dec_start = cfg.depth - (2 if cfg.depth >= 6 else 1)
            self._v8_enc_end = enc_end
            self._v8_dec_start = dec_start
            n_exp = cfg.moe_experts if cfg.moe_experts > 0 else 8
            blks: list[nn.Module] = []
            for i in range(cfg.depth):
                in_core = enc_end <= i < dec_start
                e_cnt = n_exp if in_core else 0
                if i % 2 == 0:
                    blks.append(ShiftTransformerBlock(
                        W, cfg.heads, cfg.dropout,
                        closed_loop=True, gated_reset=True, dual_bookmark=True,
                        use_rmsnorm=True, qk_norm=True, logit_cap=30.0,
                        moe_experts=e_cnt, moe_top_k=cfg.moe_top_k, moe_expert_dim=cfg.moe_expert_dim,
                    ))
                else:
                    blks.append(TransformerBlock(
                        W, cfg.heads, cfg.dropout,
                        use_rmsnorm=True, qk_norm=True,
                        moe_experts=e_cnt, moe_top_k=cfg.moe_top_k, moe_expert_dim=cfg.moe_expert_dim,
                    ))
            self.blocks = nn.ModuleList(blks)
            self.core_alpha = nn.Parameter(torch.full((W,), 0.5))
            self.cycle_emb = nn.Embedding(8, W)
            nn.init.normal_(self.cycle_emb.weight, mean=0.0, std=0.02)
            self.halt_head = nn.Linear(W, 1)
            nn.init.zeros_(self.halt_head.weight)
            nn.init.constant_(self.halt_head.bias, -1.0)
            self.concept_proj = nn.Sequential(
                RMSNorm(W), nn.Linear(W, W), nn.SiLU(), nn.Linear(W, W),
            )
            self._last_moe_loss: torch.Tensor | None = None
            self._last_ponder_loss: torch.Tensor | None = None
            self._last_mean_cycles: float = float(cfg.core_loops)
        else:
            self.blocks = nn.ModuleList([TransformerBlock(W, cfg.heads, cfg.dropout) for _ in range(cfg.depth)])
        self.norm = norm_cls(W)
        self.head = nn.Linear(W, cfg.vocab_size, bias=False)

    def _run_prefix_conv3(self, h: torch.Tensor, prefix_lens: torch.Tensor) -> torch.Tensor:
        """Apply single k=3 Conv1d strictly inside [0, prefix_len) per sample (zero answer leakage, zero length drift)."""
        B, T, W = h.shape
        p_mask = (torch.arange(T, device=h.device)[None, :] < prefix_lens[:, None]).unsqueeze(-1).to(h.dtype)
        x = (h * p_mask).transpose(1, 2)
        y = F.gelu(self.prefix_conv(x)) * p_mask.transpose(1, 2)
        return self.prefix_norm(y.transpose(1, 2).float()).to(h.dtype) * p_mask

    def _run_answer_gru(self, h: torch.Tensor, prefix_lens: torch.Tensor,
                        gru: nn.Module, norm: nn.Module) -> torch.Tensor:
        """Run bounded causal GRU starting fresh (h0=0) at '=' onward -> zero prompt-length drift."""
        B, T, W = h.shape
        starts = (prefix_lens - 1).clamp(min=0, max=T - 1)
        lengths = (T - starts).clamp(min=1)
        max_len = int(lengths.max().item())
        offsets = torch.arange(max_len, device=h.device)[None, :]
        gather_idx = (starts[:, None] + offsets).clamp(max=T - 1)
        valid = offsets < lengths[:, None]
        gathered = torch.gather(h.float(), 1, gather_idx.unsqueeze(-1).expand(-1, -1, W))
        gathered = gathered * valid.unsqueeze(-1).float()
        y, _ = gru(gathered)
        y = norm(y) * valid.unsqueeze(-1).float()
        out = torch.zeros((B, T, W), dtype=torch.float32, device=h.device)
        out.scatter_add_(1, gather_idx.unsqueeze(-1).expand(-1, -1, W), y)
        return out.to(h.dtype)

    def _run_prefix_bigru(self, h: torch.Tensor, prefix_lens: torch.Tensor) -> torch.Tensor:
        """Apply bidirectional GRU strictly to [0, p) per sample, leaving [p, T) untouched (zeros)."""
        B, T, W = h.shape
        out = torch.zeros_like(h)
        max_p = int(prefix_lens.max().item())
        if max_p <= 0:
            return out
        # Pack strictly by prefix length so answer tokens never enter the backward GRU pass!
        lengths_cpu = prefix_lens.clamp(min=1, max=T).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            h[:, :max_p].float(), lengths_cpu, batch_first=True, enforce_sorted=False
        )
        y_packed, _ = self.prefix_bigru(packed)
        y_padded, _ = nn.utils.rnn.pad_packed_sequence(y_packed, batch_first=True, total_length=max_p)
        # Mask out any padded positions >= prefix_len explicitly
        mask = (torch.arange(max_p, device=h.device)[None, :] < prefix_lens[:, None]).unsqueeze(-1)
        out[:, :max_p] = (y_padded * mask).to(h.dtype)
        return out

    def forward(self, x: torch.Tensor, prefix_lens: torch.Tensor | None = None,
                states: bool = False, stop_after_core: bool = False):
        B, T = x.shape
        if self.is_prefix and prefix_lens is None:
            prefix_lens = prefix_lengths_from_tokens(x)

        pad_mask = x == PAD
        attn_bias = build_attention_bias(
            B, T, self.cfg.heads, x.device,
            prefix_lens if self.is_prefix else None,
            self.slopes,
            pad_mask=pad_mask,
        )
        # ShiftTransformerBlock uses pure NoPE bias (zero distance penalty) so all pointers jump cleanly over 20-50+ tokens!
        shift_bias = (
            build_attention_bias(B, T, self.cfg.heads, x.device, prefix_lens if self.is_prefix else None, None, pad_mask=pad_mask)
            if self.cfg.arch in (
                "prefix_pointer", "prefix_pointer_v2", "prefix_pointer_v3", "prefix_pointer_v4",
                "prefix_pointer_v5", "prefix_pointer_v6", "prefix_pointer_v7", "recurrent_concept_v8",
            )
            else attn_bias
        )

        h = self.tok(x)
        with torch.autocast("cuda", enabled=False):
            if hasattr(self, "prefix_conv") and prefix_lens is not None:
                h = h + self._run_prefix_conv3(h, prefix_lens)
            if self.prefix_bigru is not None and prefix_lens is not None:
                p_out = self.prefix_norm(self._run_prefix_bigru(h, prefix_lens).float())
                p_mask = (torch.arange(T, device=h.device)[None, :] < prefix_lens[:, None]).unsqueeze(-1)
                h = h + (p_out * p_mask).to(h.dtype)
            if hasattr(self, "pre_answer_gru") and prefix_lens is not None:
                h = h + self._run_answer_gru(h, prefix_lens, self.pre_answer_gru, self.pre_answer_norm)
            if self.causal_rnn is not None:
                rnn_out = self.causal_rnn(h.float())[0]
                if hasattr(self, "causal_norm"):
                    rnn_out = self.causal_norm(rnn_out)
                h = h + rnn_out.to(h.dtype)

        inside: list[torch.Tensor] = []
        if self.is_v8:
            enc_end, dec_start = self._v8_enc_end, self._v8_dec_start
            for idx in range(enc_end):
                block = self.blocks[idx]
                h = block(h, shift_bias, prefix_lens=prefix_lens) if isinstance(block, ShiftTransformerBlock) else block(h, attn_bias)
                inside.append(h)
            h_anchor = h
            n_cycles = max(1, min(self.cfg.core_loops, 8))
            core_len = dec_start - enc_end
            core_mid_rel = max(0, core_len // 2 - 1)
            rem = torch.ones((B, T, 1), dtype=torch.float32, device=h.device)
            h_acc = torch.zeros_like(h, dtype=torch.float32)
            exp_cyc = torch.zeros((B, T, 1), dtype=torch.float32, device=h.device)
            moe_losses: list[torch.Tensor] = []
            h_cur = h_anchor
            for r in range(n_cycles):
                if r > 0:
                    h_cur = h_cur + torch.tanh(self.core_alpha).to(h_cur.dtype) * h_anchor
                h_cur = h_cur + self.cycle_emb.weight[r].to(h_cur.dtype)
                for c_rel in range(core_len):
                    block = self.blocks[enc_end + c_rel]
                    h_cur = block(h_cur, shift_bias, prefix_lens=prefix_lens) if isinstance(block, ShiftTransformerBlock) else block(h_cur, attn_bias)
                    if getattr(block, "moe", None) is not None and block.moe.last_aux_loss is not None:
                        moe_losses.append(block.moe.last_aux_loss)
                    if c_rel == core_mid_rel and self.mid_gru is not None:
                        with torch.autocast("cuda", enabled=False):
                            m_out = self.mid_norm(self.mid_gru(h_cur.float())[0])
                        h_cur = h_cur + m_out.to(h_cur.dtype)
                if r < n_cycles - 1:
                    lam = torch.sigmoid(self.halt_head(h_cur.float()))
                    p_r = rem * lam
                    rem = rem * (1.0 - lam)
                else:
                    p_r = rem
                h_acc = h_acc + p_r * h_cur.float()
                exp_cyc = exp_cyc + (r + 1.0) * p_r
                inside.append(h_cur)
            h = h_acc.to(h.dtype)
            valid_tok = (~pad_mask).float().unsqueeze(-1)
            ponder = (exp_cyc * valid_tok).sum() / valid_tok.sum().clamp_min(1.0)
            self._last_mean_cycles = float(ponder.detach().item())
            if torch.is_grad_enabled():
                self._last_moe_loss = torch.stack(moe_losses).mean() if moe_losses else None
                self._last_ponder_loss = ponder
            else:
                self._last_moe_loss = None
                self._last_ponder_loss = None
            if stop_after_core:
                return h
            for idx in range(dec_start, len(self.blocks)):
                block = self.blocks[idx]
                h = block(h, shift_bias, prefix_lens=prefix_lens) if isinstance(block, ShiftTransformerBlock) else block(h, attn_bias)
                inside.append(h)
        else:
            mid_idx = max(0, len(self.blocks) // 2 - 1)
            for _ in range(self.cfg.loops):
                for idx, block in enumerate(self.blocks):
                    if isinstance(block, ShiftTransformerBlock):
                        h = block(h, shift_bias, prefix_lens=prefix_lens)
                    else:
                        h = block(h, attn_bias)
                    if idx == mid_idx and hasattr(self, "mid_answer_gru") and prefix_lens is not None:
                        with torch.autocast("cuda", enabled=False):
                            h = h + self._run_answer_gru(h, prefix_lens, self.mid_answer_gru, self.mid_answer_norm)
                    if idx == mid_idx and self.mid_gru is not None:
                        with torch.autocast("cuda", enabled=False):
                            m_out = self.mid_norm(self.mid_gru(h.float())[0])
                        h = h + m_out.to(h.dtype)
                    inside.append(h)

        logits = self.head(self.norm(h))
        return (logits, inside) if states else logits

    def clear_aux_cache(self) -> None:
        """Clear cached non-leaf autograd tensors (prevents VRAM retention and makes copy.deepcopy always safe)."""
        if self.is_v8:
            self._last_moe_loss = None
            self._last_ponder_loss = None
            for blk in self.blocks:
                if getattr(blk, "moe", None) is not None:
                    blk.moe.last_aux_loss = None

    def get_aux_losses(self, clear: bool = True) -> dict[str, Any]:
        """Return v8 MoE load-balancing loss, ACT ponder cost, mean cycles, and per-layer expert usage."""
        if not self.is_v8:
            return dict(moe_loss=None, ponder_loss=None, mean_cycles=1.0, expert_usage={})
        usage = {}
        for i, blk in enumerate(self.blocks):
            if getattr(blk, "moe", None) is not None and blk.moe.last_expert_usage is not None:
                usage[f"block_{i}"] = [round(float(v), 4) for v in blk.moe.last_expert_usage.cpu().tolist()]
        out = dict(
            moe_loss=self._last_moe_loss,
            ponder_loss=self._last_ponder_loss,
            mean_cycles=self._last_mean_cycles,
            expert_usage=usage,
        )
        if clear:
            self.clear_aux_cache()
        return out

    def encode_concept(self, x: torch.Tensor, prefix_lens: torch.Tensor | None = None) -> torch.Tensor:
        """Return L2-normalized JEPA latent concept vector `(B, W)` at the prompt-end `'='` position (zero future leakage!)."""
        if prefix_lens is None:
            prefix_lens = prefix_lengths_from_tokens(x)
        if self.is_v8:
            h_c = self.forward(x, prefix_lens=prefix_lens, stop_after_core=True)
            self.clear_aux_cache()
        else:
            _, inside = self.forward(x, prefix_lens=prefix_lens, states=True)
            h_c = inside[-1]
        eq_pos = (prefix_lens - 1).clamp(min=0, max=x.size(1) - 1)
        h_eq = h_c[torch.arange(x.size(0), device=x.device), eq_pos]  # (B, W)
        z = self.concept_proj(h_eq.float()) if self.is_v8 else h_eq.float()
        return F.normalize(z, dim=-1)

    def prefill_cache(self, x: torch.Tensor, max_len: int | None = None) -> tuple[torch.Tensor, dict]:
        """Exact prefill over uniform-length prompt x of shape (B, q_len), returning (last_logits, cache)."""
        B, T = x.shape
        prefix_lens = torch.full((B,), T, dtype=torch.long, device=x.device) if self.is_prefix else None
        attn_bias = build_attention_bias(B, T, self.cfg.heads, x.device, prefix_lens, self.slopes)
        shift_bias = (
            build_attention_bias(B, T, self.cfg.heads, x.device, prefix_lens, None)
            if self.cfg.arch in (
                "prefix_pointer", "prefix_pointer_v2", "prefix_pointer_v3", "prefix_pointer_v4",
                "prefix_pointer_v5", "prefix_pointer_v6", "prefix_pointer_v7", "recurrent_concept_v8",
            )
            else attn_bias
        )
        h = self.tok(x)
        cache: dict = {"causal_state": None, "mid_state": None, "blocks": []}
        with torch.autocast("cuda", enabled=False):
            if self.prefix_bigru is not None and prefix_lens is not None:
                p_out = self.prefix_norm(self._run_prefix_bigru(h, prefix_lens).float())
                h = h + p_out.to(h.dtype)
            if self.causal_rnn is not None:
                rnn_out, c_state = self.causal_rnn(h.float())
                cache["causal_state"] = c_state
                if hasattr(self, "causal_norm"):
                    rnn_out = self.causal_norm(rnn_out)
                h = h + rnn_out.to(h.dtype)

        if self.is_v8:
            enc_end, dec_start = self._v8_enc_end, self._v8_dec_start
            enc_caches, dec_caches = [], []
            for idx in range(enc_end):
                block = self.blocks[idx]
                h, bc = block.forward_prefill(h, shift_bias, max_len=max_len) if isinstance(block, ShiftTransformerBlock) else block.forward_prefill(h, attn_bias, max_len=max_len)
                enc_caches.append(bc)
            h_anchor = h
            n_cycles = max(1, min(self.cfg.core_loops, 8))
            core_len = dec_start - enc_end
            core_mid_rel = max(0, core_len // 2 - 1)
            rem = torch.ones((B, T, 1), dtype=torch.float32, device=h.device)
            h_acc = torch.zeros_like(h, dtype=torch.float32)
            core_caches: list[list[dict]] = []
            core_mid_states: list[Any] = []
            h_cur = h_anchor
            for r in range(n_cycles):
                if r > 0:
                    h_cur = h_cur + torch.tanh(self.core_alpha).to(h_cur.dtype) * h_anchor
                h_cur = h_cur + self.cycle_emb.weight[r].to(h_cur.dtype)
                r_caches = []
                r_mid_state = None
                for c_rel in range(core_len):
                    block = self.blocks[enc_end + c_rel]
                    h_cur, bc = block.forward_prefill(h_cur, shift_bias, max_len=max_len) if isinstance(block, ShiftTransformerBlock) else block.forward_prefill(h_cur, attn_bias, max_len=max_len)
                    r_caches.append(bc)
                    if c_rel == core_mid_rel and self.mid_gru is not None:
                        with torch.autocast("cuda", enabled=False):
                            m_out, r_mid_state = self.mid_gru(h_cur.float())
                            m_out = self.mid_norm(m_out)
                        h_cur = h_cur + m_out.to(h_cur.dtype)
                core_caches.append(r_caches)
                core_mid_states.append(r_mid_state)
                if r < n_cycles - 1:
                    lam = torch.sigmoid(self.halt_head(h_cur.float()))
                    p_r = rem * lam
                    rem = rem * (1.0 - lam)
                else:
                    p_r = rem
                h_acc = h_acc + p_r * h_cur.float()
            h = h_acc.to(h.dtype)
            for idx in range(dec_start, len(self.blocks)):
                block = self.blocks[idx]
                h, bc = block.forward_prefill(h, shift_bias, max_len=max_len) if isinstance(block, ShiftTransformerBlock) else block.forward_prefill(h, attn_bias, max_len=max_len)
                dec_caches.append(bc)
            cache["enc"] = enc_caches
            cache["core"] = core_caches
            cache["core_mid"] = core_mid_states
            cache["dec"] = dec_caches
            # Flat alias (enc + final core cycle + dec) so viz_pointers.py works out-of-the-box on v8!
            cache["blocks"] = enc_caches + core_caches[-1] + dec_caches
        else:
            mid_idx = max(0, len(self.blocks) // 2 - 1)
            for idx, block in enumerate(self.blocks):
                if isinstance(block, ShiftTransformerBlock):
                    h, b_cache = block.forward_prefill(h, shift_bias, max_len=max_len)
                else:
                    h, b_cache = block.forward_prefill(h, attn_bias, max_len=max_len)
                cache["blocks"].append(b_cache)
                if idx == mid_idx and self.mid_gru is not None:
                    with torch.autocast("cuda", enabled=False):
                        m_out, m_state = self.mid_gru(h.float())
                        cache["mid_state"] = m_state
                        m_out = self.mid_norm(m_out)
                    h = h + m_out.to(h.dtype)

        last_logits = self.head(self.norm(h[:, -1:]))[:, 0]
        return last_logits, cache

    def decode_step(self, tok: torch.Tensor, cache: dict) -> torch.Tensor:
        """Exact single-token incremental decode step for tok of shape (B,) -> logits (B, V)."""
        h = self.tok(tok[:, None])  # (B, 1, W)
        with torch.autocast("cuda", enabled=False):
            if self.causal_rnn is not None:
                rnn_out, c_state = self.causal_rnn(h.float(), cache["causal_state"])
                cache["causal_state"] = c_state
                if hasattr(self, "causal_norm"):
                    rnn_out = self.causal_norm(rnn_out)
                h = h + rnn_out.to(h.dtype)

        if self.is_v8:
            enc_end, dec_start = self._v8_enc_end, self._v8_dec_start
            for idx in range(enc_end):
                block = self.blocks[idx]
                bc = cache["enc"][idx]
                h = block.forward_step(h, bc) if isinstance(block, ShiftTransformerBlock) else block.forward_step(h, bc, self.slopes)
            h_anchor = h
            n_cycles = max(1, min(self.cfg.core_loops, 8))
            core_len = dec_start - enc_end
            core_mid_rel = max(0, core_len // 2 - 1)
            rem = torch.ones((h.size(0), 1, 1), dtype=torch.float32, device=h.device)
            h_acc = torch.zeros_like(h, dtype=torch.float32)
            h_cur = h_anchor
            for r in range(n_cycles):
                if r > 0:
                    h_cur = h_cur + torch.tanh(self.core_alpha).to(h_cur.dtype) * h_anchor
                h_cur = h_cur + self.cycle_emb.weight[r].to(h_cur.dtype)
                for c_rel in range(core_len):
                    block = self.blocks[enc_end + c_rel]
                    bc = cache["core"][r][c_rel]
                    h_cur = block.forward_step(h_cur, bc) if isinstance(block, ShiftTransformerBlock) else block.forward_step(h_cur, bc, self.slopes)
                    if c_rel == core_mid_rel and self.mid_gru is not None:
                        with torch.autocast("cuda", enabled=False):
                            m_out, m_state = self.mid_gru(h_cur.float(), cache["core_mid"][r])
                            cache["core_mid"][r] = m_state
                            m_out = self.mid_norm(m_out)
                        h_cur = h_cur + m_out.to(h_cur.dtype)
                if r < n_cycles - 1:
                    lam = torch.sigmoid(self.halt_head(h_cur.float()))
                    p_r = rem * lam
                    rem = rem * (1.0 - lam)
                else:
                    p_r = rem
                h_acc = h_acc + p_r * h_cur.float()
            h = h_acc.to(h.dtype)
            for d_rel, idx in enumerate(range(dec_start, len(self.blocks))):
                block = self.blocks[idx]
                bc = cache["dec"][d_rel]
                h = block.forward_step(h, bc) if isinstance(block, ShiftTransformerBlock) else block.forward_step(h, bc, self.slopes)
            cache["blocks"] = cache["enc"] + cache["core"][-1] + cache["dec"]
        else:
            mid_idx = max(0, len(self.blocks) // 2 - 1)
            for idx, block in enumerate(self.blocks):
                b_cache = cache["blocks"][idx]
                if isinstance(block, ShiftTransformerBlock):
                    h = block.forward_step(h, b_cache)
                else:
                    h = block.forward_step(h, b_cache, self.slopes)
                if idx == mid_idx and self.mid_gru is not None:
                    with torch.autocast("cuda", enabled=False):
                        m_out, m_state = self.mid_gru(h.float(), cache["mid_state"])
                        cache["mid_state"] = m_state
                        m_out = self.mid_norm(m_out)
                    h = h + m_out.to(h.dtype)

        return self.head(self.norm(h))[:, 0]

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# Batching and greedy autoregressive generation
# ---------------------------------------------------------------------------

def collate(pairs: list[tuple[list[int], list[int]]], device: str | torch.device
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack (question, answer) pairs into padded (x, y, prefix_lens) tensors.
    Only answer tokens (predicted starting at the '=' position) contribute to the loss.
    """
    max_len = max(len(q) + len(a) for q, a in pairs)
    x = torch.full((len(pairs), max_len), PAD, dtype=torch.long)
    y = torch.full((len(pairs), max_len), -100, dtype=torch.long)
    prefix_lens = torch.tensor([len(q) for q, _ in pairs], dtype=torch.long)
    for i, (q, a) in enumerate(pairs):
        seq = q + a
        x[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        y[i, len(q) - 1:len(q) - 1 + len(a)] = torch.tensor(a, dtype=torch.long)
    return x.to(device), y.to(device), prefix_lens.to(device)


def group_by_length(questions: list[list[int]], chunk: int = 64) -> list[tuple[int, list[int]]]:
    groups: dict[int, list[int]] = {}
    for i, q in enumerate(questions):
        groups.setdefault(len(q), []).append(i)
    return [(length, idxs[k:k + chunk]) for length, idxs in groups.items() for k in range(0, len(idxs), chunk)]


@torch.no_grad()
def generate(model: MathNet, questions: list[list[int]], device: str | torch.device,
             max_new: int = 128, chunk: int = 128, use_cache: bool = True) -> list[list[int]]:
    """Greedy free generation: the network receives ONLY the raw question and writes everything itself.

    Uses pre-allocated static KV/Shift/LSTM buffers + zero per-sample CUDA syncs (bit-exact, 3-6x faster).
    """
    if not questions:
        return []
    was_training = model.training
    model.eval()
    use_cuda = str(device).startswith("cuda")
    can_cache = use_cache and model.cfg.loops == 1 and not hasattr(model, "prefix_conv")
    out: list[list[int]] = [[] for _ in questions]

    for q_len, idxs in group_by_length(questions, chunk=chunk):
        x = torch.tensor([questions[i] for i in idxs], dtype=torch.long, device=device)
        n_b = len(idxs)
        answers: list[list[int]] = [[] for _ in range(n_b)]
        done_py = [False] * n_b
        remaining = n_b
        if can_cache:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                logits, cache = model.prefill_cache(x, max_len=q_len + max_new)
            for _ in range(max_new):
                nxt = logits.argmax(dim=-1)
                for j, tok in enumerate(nxt.tolist()):
                    if not done_py[j]:
                        answers[j].append(tok)
                        if tok == END:
                            done_py[j] = True
                            remaining -= 1
                if remaining == 0:
                    break
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                    logits = model.decode_step(nxt, cache)
        else:
            pfx = torch.full((n_b,), q_len, dtype=torch.long, device=device)
            for _ in range(max_new):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                    logits = model(x, prefix_lens=pfx)
                nxt = logits[:, -1].argmax(dim=-1)
                x = torch.cat([x, nxt[:, None]], dim=1)
                for j, tok in enumerate(nxt.tolist()):
                    if not done_py[j]:
                        answers[j].append(tok)
                        if tok == END:
                            done_py[j] = True
                            remaining -= 1
                if remaining == 0:
                    break
        for j, orig_i in enumerate(idxs):
            out[orig_i] = answers[j]

    model.train(was_training)
    return out


@torch.no_grad()
def sample_generate(model: MathNet, questions: list[list[int]], device: str | torch.device,
                    max_new: int = 160, temperature: float = 0.8, top_p: float = 0.95,
                    chunk: int = 128) -> list[list[int]]:
    """Fast batched stochastic KV-cache sampling for GRPO RL rollouts & Verified Generative Sleep."""
    if not questions:
        return []
    if temperature <= 0.0:
        return generate(model, questions, device, max_new=max_new, chunk=chunk)
    was_training = model.training
    model.eval()
    use_cuda = str(device).startswith("cuda")
    out: list[list[int]] = [[] for _ in questions]

    def _sample_tok(logits_b: torch.Tensor) -> torch.Tensor:
        scaled = logits_b.float() / max(temperature, 1e-4)
        scaled[:, PAD] = float("-inf")
        if 0.0 < top_p < 1.0:
            sorted_l, sorted_i = torch.sort(scaled, descending=True, dim=-1)
            probs_s = F.softmax(sorted_l, dim=-1)
            cum = torch.cumsum(probs_s, dim=-1)
            remove = cum > top_p
            remove[:, 1:] = remove[:, :-1].clone()
            remove[:, 0] = False
            sorted_l = sorted_l.masked_fill(remove, float("-inf"))
            probs_s = F.softmax(sorted_l, dim=-1)
            chosen_s = torch.multinomial(probs_s, num_samples=1).squeeze(-1)
            return sorted_i.gather(-1, chosen_s.unsqueeze(-1)).squeeze(-1)
        probs = F.softmax(scaled, dim=-1)
        return torch.multinomial(probs, num_samples=1).squeeze(-1)

    for q_len, idxs in group_by_length(questions, chunk=chunk):
        x = torch.tensor([questions[i] for i in idxs], dtype=torch.long, device=device)
        n_b = len(idxs)
        answers: list[list[int]] = [[] for _ in range(n_b)]
        done_py = [False] * n_b
        remaining = n_b
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            logits, cache = model.prefill_cache(x, max_len=q_len + max_new)
        for _ in range(max_new):
            nxt = _sample_tok(logits)
            for j, tok in enumerate(nxt.tolist()):
                if not done_py[j]:
                    answers[j].append(tok)
                    if tok == END:
                        done_py[j] = True
                        remaining -= 1
            if remaining == 0:
                break
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                logits = model.decode_step(nxt, cache)
        for j, orig_i in enumerate(idxs):
            out[orig_i] = answers[j]

    model.train(was_training)
    return out
