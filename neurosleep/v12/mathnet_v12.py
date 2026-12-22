"""NeuroSleep v12 — MathNetV12-Pro (~110M 100% DENSE, Callosum-Conditioned Algebraic & Proof Engine).

Zero MoE, zero Python at inference, 100% BF16-safe on 4 GB local RTX 3050!
Upgrades over MathNetV11:
  - Scales cleanly to `~110M` DENSE (`pro110m`: W=896, H=14, 3 enc + 6 core + 4 dec, max_loops=4 -> 0.22 GB BF16!)
  - Native **CorpusCallosumV12** interface:
      * Accepts optional `z_intent` `(B, callosum_dim)` from Brain v12 to condition algebraic/proof strategy!
      * Returns `(z_math_latent, verify_conf)` so Brain v12 directly feels MathNet's reasoning state & confidence!
  - Full BF16 dtype safety across GRU Shift-Pointer, `eq_proj`, `jepa_enc`, `jepa_pred`, and `verifier`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from neurosleep.models import alibi_slopes
from neurosleep.v12.math_vocab_v12 import END, PAD, PIPE, SEMI, VOCAB_SIZE_V12


class SwiGLUFFN(nn.Module):
    def __init__(self, width: int, mult: float = 2.6667, dropout: float = 0.0):
        super().__init__()
        hid = int(((int(width * mult) + 63) // 64) * 64)
        self.w12 = nn.Linear(width, 2 * hid, bias=False)
        self.w3 = nn.Linear(hid, width, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


class RMSNormV12(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.to(x.dtype)
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * w


@dataclass
class MathNetV12Config:
    vocab_size: int = VOCAB_SIZE_V12
    width: int = 896
    heads: int = 14
    enc_layers: int = 3
    core_layers: int = 6
    dec_layers: int = 4
    core_loops: int = 2
    max_core_loops: int = 4
    jepa_dim: int = 256
    callosum_dim: int = 384
    dropout: float = 0.0
    max_seq_len: int = 384

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


MATHNET_PRESETS_V12: dict[str, dict[str, int]] = {
    # ~18M local fast verification preset for RTX 3050 4 GB
    "local20m": dict(width=384, heads=6, enc_layers=2, core_layers=4, dec_layers=2, core_loops=2, max_core_loops=3, jepa_dim=192, callosum_dim=256),
    # ~52M balanced preset
    "mid50m": dict(width=640, heads=10, enc_layers=2, core_layers=5, dec_layers=3, core_loops=2, max_core_loops=4, jepa_dim=256, callosum_dim=320),
    # ~110M Frontier 100% DENSE (`0.22 GB` BF16!)
    "pro110m": dict(width=896, heads=14, enc_layers=3, core_layers=6, dec_layers=4, core_loops=2, max_core_loops=4, jepa_dim=256, callosum_dim=384),
}


def _alibi_prefix_bias_v12(
    B: int, T: int, heads: int, device: torch.device, prefix_lens: torch.Tensor,
    slopes: torch.Tensor, pad_mask: torch.Tensor | None = None, dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    pos = torch.arange(T, device=device)
    dist = pos[None, :] - pos[:, None]
    alibi = -dist.abs().float()[None, :, :] * slopes.float()[:, None, None]
    causal = pos[None, :] <= pos[:, None]
    in_pfx = pos[None, None, :] < prefix_lens[:, None, None]
    allowed = causal[None, :, :] | in_pfx
    if pad_mask is not None:
        allowed = allowed & (~pad_mask[:, None, :])
    bias = alibi.unsqueeze(0).expand(B, -1, -1, -1).clone()
    bias = bias.masked_fill(~allowed[:, None, :, :], float("-inf"))
    return bias.to(dtype)


class _DenseMathBlockV12(nn.Module):
    def __init__(self, width: int, heads: int, dropout: float = 0.0):
        super().__init__()
        self.width = width
        self.heads = heads
        self.head_dim = width // heads
        self.dropout = dropout
        self.n1 = RMSNormV12(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.q_norm = RMSNormV12(self.head_dim)
        self.k_norm = RMSNormV12(self.head_dim)
        self.proj = nn.Linear(width, width, bias=False)
        self.n2 = RMSNormV12(width)
        self.ffn = SwiGLUFFN(width, dropout=dropout)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        B, T, W = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).view(B, T, 3, self.heads, self.head_dim).unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_bias.to(q.dtype), dropout_p=(self.dropout if self.training else 0.0), is_causal=False
        )
        x = x + self.proj(out.transpose(1, 2).contiguous().view(B, T, W))
        return x + self.ffn(self.n2(x))


class _ShiftPointerBookmarkV12(nn.Module):
    """BF16-safe differentiable digit-column Shift-Pointer Bookmark."""

    def __init__(self, width: int):
        super().__init__()
        self.gru = nn.GRU(width, width, batch_first=True)
        self.gate = nn.Linear(width * 2, width)
        self.norm = RMSNormV12(width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        if x.is_cuda and self.gru.weight_ih_l0.dtype == torch.bfloat16:
            self.gru.to(dtype=torch.float16)
        w_dtype = self.gru.weight_ih_l0.dtype
        with torch.autocast(device_type=x.device.type, enabled=False):
            self.gru.flatten_parameters()
            h, _ = self.gru(x.to(w_dtype))
        h = h.to(in_dtype)
        g = torch.sigmoid(self.gate(torch.cat((x, h), dim=-1)))
        return self.norm(x + g * h)


class MathNetV12(nn.Module):
    """NeuroSleep v12 Dense Algebraic, Proof-State, Physics & Chemistry Engine with Neural Callosum Interface."""

    def __init__(self, cfg: MathNetV12Config):
        super().__init__()
        self.cfg = cfg
        W = cfg.width

        self.tok = nn.Embedding(cfg.vocab_size, W)
        self.register_buffer("slopes", alibi_slopes(cfg.heads), persistent=False)

        # Neural Corpus Callosum inbound/outbound projections!
        self.callosum_in = nn.Sequential(nn.Linear(cfg.callosum_dim, W, bias=False), nn.SiLU(), nn.Linear(W, W, bias=False))
        self.callosum_in_gate = nn.Parameter(torch.tensor(0.15))
        self.callosum_out = nn.Sequential(nn.Linear(W * 2, W, bias=False), nn.SiLU(), nn.Linear(W, cfg.callosum_dim, bias=False))

        self.enc_blocks = nn.ModuleList([_DenseMathBlockV12(W, cfg.heads, cfg.dropout) for _ in range(cfg.enc_layers)])
        self.pointer = _ShiftPointerBookmarkV12(W)
        self.core_blocks = nn.ModuleList([_DenseMathBlockV12(W, cfg.heads, cfg.dropout) for _ in range(cfg.core_layers)])
        self.cycle_emb = nn.Embedding(cfg.max_core_loops + 2, W)
        self.cycle_alpha = nn.Parameter(torch.tensor(0.30))
        self.dec_blocks = nn.ModuleList([_DenseMathBlockV12(W, cfg.heads, cfg.dropout) for _ in range(cfg.dec_layers)])
        self.norm = RMSNormV12(W)
        self.lm_head = nn.Linear(W, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok.weight

        # Math-JEPA + Algebraic-Equivalence + Post-'|' Calibrated Verifier
        self.jepa_enc = nn.Sequential(nn.Linear(W, W, bias=False), nn.SiLU(), nn.Linear(W, cfg.jepa_dim, bias=False))
        self.jepa_pred = nn.Sequential(nn.Linear(cfg.jepa_dim, cfg.jepa_dim), nn.SiLU(), nn.Linear(cfg.jepa_dim, cfg.jepa_dim))
        self.eq_proj = nn.Sequential(nn.Linear(W, W, bias=False), nn.SiLU(), nn.Linear(W, cfg.jepa_dim, bias=False))
        self.verifier = nn.Sequential(nn.Linear(W * 2, W), nn.SiLU(), nn.Linear(W, 1))

    def encode_hidden(
        self,
        x: torch.Tensor,
        prefix_lens: torch.Tensor,
        n_loops: int | None = None,
        z_intent: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T = x.shape
        pad_mask = x == PAD
        h = self.tok(x)
        if z_intent is not None:
            zi = self.callosum_in(z_intent.to(self.callosum_in[0].weight.dtype)).to(h.dtype)
            h = h + torch.tanh(self.callosum_in_gate).to(h.dtype) * zi.unsqueeze(1)
        bias = _alibi_prefix_bias_v12(B, T, self.cfg.heads, x.device, prefix_lens, self.slopes, pad_mask=pad_mask, dtype=h.dtype)

        for blk in self.enc_blocks:
            h = blk(h, bias)
        h = self.pointer(h)

        h_anchor = h
        loops = max(1, int(n_loops if n_loops is not None else self.cfg.core_loops))
        for r in range(loops):
            if r > 0:
                h = h + torch.tanh(self.cycle_alpha).to(h.dtype) * h_anchor
            h = h + self.cycle_emb.weight[min(r, self.cycle_emb.num_embeddings - 1)].to(h.dtype)
            for blk in self.core_blocks:
                h = blk(h, bias)

        for blk in self.dec_blocks:
            h = blk(h, bias)
        return self.norm(h)

    def forward(
        self,
        x: torch.Tensor,
        prefix_lens: torch.Tensor,
        n_loops: int | None = None,
        z_intent: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.lm_head(self.encode_hidden(x, prefix_lens, n_loops=n_loops, z_intent=z_intent))

    def encode_problem_concept(self, prompt_ids: torch.Tensor) -> torch.Tensor:
        B, T = prompt_ids.shape
        pfx = torch.full((B,), T, dtype=torch.long, device=prompt_ids.device)
        h = self.encode_hidden(prompt_ids, pfx)
        valid = (prompt_ids != PAD).float().unsqueeze(-1)
        pooled = (h.float() * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        return F.normalize(self.eq_proj(pooled.to(self.eq_proj[0].weight.dtype)).float(), dim=-1)

    def _pool_pfx_ans(self, x: torch.Tensor, prefix_lens: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = h.shape
        pos = torch.arange(T, device=x.device)[None, :]
        valid = x != PAD
        pfx_m = (pos < prefix_lens[:, None]) & valid
        ans_m = (pos >= prefix_lens[:, None]) & valid
        is_pipe = (x == PIPE) & ans_m
        pipe_pos = torch.where(is_pipe, pos, torch.full_like(pos, -1)).max(dim=1).values
        has_pipe = pipe_pos >= 0
        post_pipe_m = (pos > pipe_pos[:, None]) & ans_m
        use_ans_m = torch.where(has_pipe[:, None], post_pipe_m, ans_m)
        h_f = h.float()
        pfx_vec = (h_f * pfx_m.float().unsqueeze(-1)).sum(dim=1) / pfx_m.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        ans_vec = (h_f * use_ans_m.float().unsqueeze(-1)).sum(dim=1) / use_ans_m.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        return pfx_vec, ans_vec

    def verify_logits(self, x: torch.Tensor, prefix_lens: torch.Tensor, h: torch.Tensor | None = None) -> torch.Tensor:
        if h is None:
            h = self.encode_hidden(x, prefix_lens)
        pfx_vec, ans_vec = self._pool_pfx_ans(x, prefix_lens, h)
        v_in = torch.cat((pfx_vec, ans_vec), dim=-1).to(self.verifier[0].weight.dtype)
        return self.verifier(v_in).float().squeeze(-1)

    def extract_callosum_state(self, x: torch.Tensor, prefix_lens: torch.Tensor, h: torch.Tensor | None = None) -> torch.Tensor:
        """Return latent verification/reasoning state `(B, callosum_dim)` to feed back into Brain v12!"""
        if h is None:
            h = self.encode_hidden(x, prefix_lens)
        pfx_vec, ans_vec = self._pool_pfx_ans(x, prefix_lens, h)
        c_in = torch.cat((pfx_vec, ans_vec), dim=-1).to(self.callosum_out[0].weight.dtype)
        return self.callosum_out(c_in).float()

    def latent_step_jepa_loss(self, x: torch.Tensor, h: torch.Tensor, prefix_lens: torch.Tensor) -> tuple[torch.Tensor, float]:
        B = x.size(0)
        h_f = h.float()
        preds, tgts = [], []
        for bi in range(B):
            pl = int(prefix_lens[bi].item())
            row = x[bi].tolist()
            end_i = row.index(END) if END in row else len(row)
            delims = [i for i in range(pl, end_i) if row[i] in (SEMI, PIPE)]
            if len(delims) < 2:
                continue
            spans = []
            prev = pl
            for d in delims:
                if d > prev:
                    spans.append(h_f[bi, prev:d].mean(dim=0))
                prev = d + 1
            if len(spans) < 2:
                continue
            enc_dt = self.jepa_enc[0].weight.dtype
            pred_dt = self.jepa_pred[0].weight.dtype
            z = F.normalize(self.jepa_enc(torch.stack(spans, dim=0).to(enc_dt)).float(), dim=-1)
            zp = F.normalize(self.jepa_pred(z[:-1].to(pred_dt)).float(), dim=-1)
            preds.append(zp)
            tgts.append(z[1:].detach())
        if not preds:
            return x.new_tensor(0.0, dtype=torch.float32), 0.0
        p_all = torch.cat(preds, dim=0)
        t_all = torch.cat(tgts, dim=0)
        cos = (p_all * t_all).sum(dim=-1).mean()
        return 1.0 - cos, float(cos.item())

    @torch.no_grad()
    def generate_verified(
        self,
        prompt_ids: list[int],
        max_new: int = 160,
        best_of_n: int = 4,
        z_intent: torch.Tensor | None = None,
        device: str | torch.device = "cpu",
    ) -> tuple[list[int], float, int, torch.Tensor]:
        """Adaptive test-time compute + Verifier Best-of-N returning `(out_ids, conf, loops, z_math_state)`!"""
        was_tr = self.training
        self.eval()
        pfx_len = len(prompt_ids)

        def _rollout(n_loops: int, temp: float) -> tuple[list[int], float, torch.Tensor]:
            seq = list(prompt_ids)
            pfx = torch.tensor([pfx_len], dtype=torch.long, device=device)
            for _ in range(max_new):
                x_t = torch.tensor([seq[-self.cfg.max_seq_len :]], dtype=torch.long, device=device)
                pl = min(pfx_len, x_t.size(1))
                lg = self.forward(x_t, torch.tensor([pl], dtype=torch.long, device=device), n_loops=n_loops, z_intent=z_intent)[0, -1].float()
                lg[PAD] = -1e9
                if temp <= 1e-5:
                    nxt = int(lg.argmax().item())
                else:
                    probs = F.softmax(lg / temp, dim=-1)
                    nxt = int(torch.multinomial(probs, num_samples=1).item())
                seq.append(nxt)
                if nxt == END:
                    break
            full_t = torch.tensor([seq[-self.cfg.max_seq_len :]], dtype=torch.long, device=device)
            pl_f = torch.tensor([min(pfx_len, full_t.size(1))], dtype=torch.long, device=device)
            h_f = self.encode_hidden(full_t, pl_f, n_loops=n_loops, z_intent=z_intent)
            conf = float(torch.sigmoid(self.verify_logits(full_t, pl_f, h=h_f))[0].item())
            z_out = self.extract_callosum_state(full_t, pl_f, h=h_f)  # (1, callosum_dim)
            return seq[pfx_len:], conf, z_out

        best_ids, best_conf, best_z = _rollout(self.cfg.core_loops, 0.0)
        used_loops = self.cfg.core_loops
        if best_conf < 0.85 and best_of_n > 1:
            used_loops = self.cfg.max_core_loops
            c_ids, c_conf, c_z = _rollout(used_loops, 0.0)
            if c_conf > best_conf:
                best_ids, best_conf, best_z = c_ids, c_conf, c_z
            for _ in range(max(0, best_of_n - 2)):
                s_ids, s_conf, s_z = _rollout(used_loops, 0.35)
                if s_conf > best_conf:
                    best_ids, best_conf, best_z = s_ids, s_conf, s_z

        self.train(was_tr)
        return best_ids, best_conf, used_loops, best_z
