"""NeuroSleep v11 — MathNetV11 (~18M params, 100% DENSE, ZERO MoE, ZERO Python Math at Inference).

Upgrades over MathNet v10:
  - `VOCAB_SIZE_V11 = 131` (100% backward-compatible superset of `v7+v10` + `identita` for algebraic identities like `x^2 = x^2`).
  - Native Flash/MemEfficient SDPA (`F.scaled_dot_product_attention`) with ALiBi + Shift-Pointer Bookmark + SwiGLU.
  - **Adaptive Universal Loops (`2 -> 4` at inference)**: when the post-`|` internal Verifier has low confidence,
    MathNet v11 dynamically re-runs deeper recursive core loops (`core_loops -> max_core_loops`) + Best-of-N!
  - Preserves Math-JEPA (Latent-Step + Algebraic-Equivalence) and calibrated post-`|` Verifier (`AUROC > 0.94`).
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from neurosleep.models import alibi_slopes
from neurosleep.vocab import END, EQ, PAD, PIPE, SEMI, SEP
from neurosleep.v10.vocab_v10 import ID_TO_TOKEN_V10
from neurosleep.v11.brain_v11 import RMSNormV11, SwiGLUFFN

V11_EXTRA_TOKENS: tuple[str, ...] = (
    "identita", "<=", ">=",
    # v11-Pro MAX: Calculus, Linear Algebra, Complex, Modular, Probability, Analytic Geometry & Physics (82 families!)
    "deriva2", "integra", "integrale", "limite", "log", "->", "inf",
    "det2", "det3", "mat2", "scalare", "vettoriale",
    "complesso", "i", "mod2",
    "potmod", "invmod", "base", "bin", "hex", "dec",
    "permuta", "probabilita", "varianza",
    "geometria", "retta", "pi", "triangolo", "cerchio", "trapezio", "volume", "punto_medio",
    "fisica", "forza", "energia", "lavoro", "potenza_fis", "pressione", "densita",
)
ID_TO_TOKEN_V11: tuple[str, ...] = ID_TO_TOKEN_V10 + V11_EXTRA_TOKENS
TOKEN_TO_ID_V11: dict[str, int] = {tok: idx for idx, tok in enumerate(ID_TO_TOKEN_V11)}
VOCAB_SIZE_V11: int = len(ID_TO_TOKEN_V11)
assert len(TOKEN_TO_ID_V11) == VOCAB_SIZE_V11, "Duplicate token in ID_TO_TOKEN_V11!"

_SYM_V11_RE = re.compile(r"<=|>=|->|[0-9]+|[a-zA-Z_][a-zA-Z0-9_]*|[^\s]")
_DEC_COMMA_RE = re.compile(r"(?<=\d),(?=\d)")


def encode_text_v11(text: str, append_eq: bool = False, append_end: bool = False) -> list[int]:
    """Encode canonical v11 math string with strictly atomic ASCII digits `0..9`.
    Normalizes Italian decimal comma (`3,2` -> `3.2`) and inserts `SEP` (`,`) between adjacent
    space-separated numbers (never across `.`).
    """
    raw = _DEC_COMMA_RE.sub(".", text.strip().lower()).replace("**", "^")
    ids: list[int] = []
    prev_was_num = False
    for m in _SYM_V11_RE.findall(raw):
        if m[0].isdigit():
            if prev_was_num:
                ids.append(SEP)
            for ch in m:
                ids.append(int(ch))
            prev_was_num = True
            continue
        prev_was_num = False
        if m in TOKEN_TO_ID_V11:
            ids.append(TOKEN_TO_ID_V11[m])
            continue
        raise ValueError(f"Unknown MathNet v11 token: {m!r} in {text!r}")
    if append_eq and (not ids or ids[-1] != EQ):
        ids.append(EQ)
    if append_end:
        ids.append(END)
    return ids


def encode_prompt_v11(prompt: str) -> list[int]:
    return encode_text_v11(prompt, append_eq=True, append_end=False)


def encode_example_v11(prompt: str, scratchpad: str, final_answer: str) -> tuple[list[int], int]:
    pfx = encode_prompt_v11(prompt)
    ans: list[int] = []
    if scratchpad.strip():
        ans.extend(encode_text_v11(scratchpad, append_eq=False, append_end=False))
        ans.append(PIPE)
    ans.extend(encode_text_v11(final_answer, append_eq=False, append_end=True))
    return pfx + ans, len(pfx)


def decode_tokens_v11(ids: list[int], show_work: bool = False) -> str:
    toks: list[str] = []
    for i in ids:
        if i == END:
            break
        if i == PAD:
            continue
        if 0 <= i < VOCAB_SIZE_V11:
            toks.append(ID_TO_TOKEN_V11[i])
    if not show_work and "|" in toks:
        toks = toks[toks.index("|") + 1 :]
    out: list[str] = []
    for t in toks:
        if out and len(t) == 1 and t.isdigit() and out[-1][-1].isdigit():
            out[-1] += t
        elif out and t.isdigit() and out[-1] == "-" and (len(out) == 1 or out[-2] in ("=", ",", ";", "|", "(", "~", "<", ">", "<=", ">=", "->", "+", "*", "/", "^")):
            out[-1] += t
        else:
            out.append(t)
    res = " ".join(out).strip()
    res = re.sub(r"(\d)\s*\.\s*(\d)", r"\1.\2", res)
    return res


@dataclass
class MathNetV11Config:
    vocab_size: int = VOCAB_SIZE_V11
    width: int = 448
    heads: int = 8
    enc_layers: int = 2
    core_layers: int = 2
    core_loops: int = 2
    max_core_loops: int = 4
    dec_layers: int = 2
    jepa_dim: int = 256
    dropout: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


MATHNET_PRESETS_V11: dict[str, dict[str, int]] = {
    # ~18M 100% Dense (RTX 3050 local / fast cloud)
    "base18m": dict(width=448, heads=8, enc_layers=2, core_layers=2, dec_layers=2, jepa_dim=256),
    # ~42M 100% Dense Frontier (Cloud RTX 4090/A100/H100 -> up to 12 digits across all 60 tasks, <90MB BF16 local infer!)
    "pro40m": dict(width=640, heads=10, enc_layers=3, core_layers=3, dec_layers=3, jepa_dim=384),
}


def _alibi_prefix_bias(
    B: int,
    T: int,
    heads: int,
    device: torch.device,
    prefix_lens: torch.Tensor,
    slopes: torch.Tensor,
    pad_mask: torch.Tensor | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Prefix-LM ALiBi attention bias `(B, H, T, T)` compatible with Flash/MemEfficient SDPA."""
    pos = torch.arange(T, device=device)
    dist = pos[None, :] - pos[:, None]  # (T, T)
    alibi = -dist.abs().float()[None, :, :] * slopes.float()[:, None, None]  # (H, T, T)
    causal = pos[None, :] <= pos[:, None]  # (T, T)
    in_pfx = pos[None, None, :] < prefix_lens[:, None, None]  # (B, 1, T)
    allowed = causal[None, :, :] | in_pfx  # (B, T, T)
    if pad_mask is not None:
        allowed = allowed & (~pad_mask[:, None, :])
    bias = alibi.unsqueeze(0).expand(B, -1, -1, -1).clone()
    bias = bias.masked_fill(~allowed[:, None, :, :], float("-inf"))
    return bias.to(dtype)


class _DenseMathBlockV11(nn.Module):
    """100% DENSE Transformer Block (ZERO MoE!) with QK-Norm, ALiBi Flash SDPA, and SwiGLU."""

    def __init__(self, width: int, heads: int, dropout: float = 0.0):
        super().__init__()
        self.width = width
        self.heads = heads
        self.head_dim = width // heads
        self.dropout = dropout
        self.n1 = RMSNormV11(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.q_norm = RMSNormV11(self.head_dim)
        self.k_norm = RMSNormV11(self.head_dim)
        self.proj = nn.Linear(width, width, bias=False)
        self.n2 = RMSNormV11(width)
        self.ffn = SwiGLUFFN(width, dropout=dropout)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        B, T, W = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).view(B, T, 3, self.heads, self.head_dim).unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        p_drop = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias.to(q.dtype), dropout_p=p_drop, is_causal=False)
        x = x + self.proj(out.transpose(1, 2).contiguous().view(B, T, W))
        return x + self.ffn(self.n2(x))


class _ShiftPointerBookmarkV11(nn.Module):
    """Differentiable digit-column Shift-Pointer Bookmark (carry-safe multi-digit alignment!)."""

    def __init__(self, width: int):
        super().__init__()
        self.gru = nn.GRU(width, width, batch_first=True)
        self.gate = nn.Linear(width * 2, width)
        self.norm = RMSNormV11(width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        if x.is_cuda and self.gru.weight_ih_l0.dtype == torch.bfloat16:
            # PyTorch 2.1 CUDA cuDNN GRU lacks BFloat16 kernels; safely run GRU weights in FP16 (same 2 bytes/param)
            self.gru.to(dtype=torch.float16)
        w_dtype = self.gru.weight_ih_l0.dtype
        with torch.autocast(device_type=x.device.type, enabled=False):
            self.gru.flatten_parameters()
            h, _ = self.gru(x.to(w_dtype))
        h = h.to(in_dtype)
        g = torch.sigmoid(self.gate(torch.cat((x, h), dim=-1)))
        return self.norm(x + g * h)


class MathNetV11(nn.Module):
    """NeuroSleep v11 Dense Neural Math & Formal Logic Engine (~18M params, ZERO MoE, ZERO Python at inference!)."""

    def __init__(self, cfg: MathNetV11Config):
        super().__init__()
        self.cfg = cfg
        W = cfg.width

        self.tok = nn.Embedding(cfg.vocab_size, W)
        self.register_buffer("slopes", alibi_slopes(cfg.heads), persistent=False)

        self.enc_blocks = nn.ModuleList([_DenseMathBlockV11(W, cfg.heads, cfg.dropout) for _ in range(cfg.enc_layers)])
        self.pointer = _ShiftPointerBookmarkV11(W)
        self.core_blocks = nn.ModuleList([_DenseMathBlockV11(W, cfg.heads, cfg.dropout) for _ in range(cfg.core_layers)])
        self.cycle_emb = nn.Embedding(cfg.max_core_loops + 2, W)
        self.cycle_alpha = nn.Parameter(torch.tensor(0.30))
        self.dec_blocks = nn.ModuleList([_DenseMathBlockV11(W, cfg.heads, cfg.dropout) for _ in range(cfg.dec_layers)])
        self.norm = RMSNormV11(W)
        self.lm_head = nn.Linear(W, cfg.vocab_size, bias=False)
        # Tie token embeddings with output LM head
        self.lm_head.weight = self.tok.weight

        # Math-JEPA + Algebraic-Equivalence + Post-'|' Calibrated Verifier
        self.jepa_enc = nn.Sequential(nn.Linear(W, W, bias=False), nn.SiLU(), nn.Linear(W, cfg.jepa_dim, bias=False))
        self.jepa_pred = nn.Sequential(nn.Linear(cfg.jepa_dim, cfg.jepa_dim), nn.SiLU(), nn.Linear(cfg.jepa_dim, cfg.jepa_dim))
        self.eq_proj = nn.Sequential(nn.Linear(W, W, bias=False), nn.SiLU(), nn.Linear(W, cfg.jepa_dim, bias=False))
        self.verifier = nn.Sequential(nn.Linear(W * 2, W), nn.SiLU(), nn.Linear(W, 1))

    def encode_hidden(self, x: torch.Tensor, prefix_lens: torch.Tensor, n_loops: int | None = None) -> torch.Tensor:
        B, T = x.shape
        pad_mask = x == PAD
        h = self.tok(x)
        bias = _alibi_prefix_bias(B, T, self.cfg.heads, x.device, prefix_lens, self.slopes, pad_mask=pad_mask, dtype=h.dtype)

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

    def forward(self, x: torch.Tensor, prefix_lens: torch.Tensor, n_loops: int | None = None) -> torch.Tensor:
        return self.lm_head(self.encode_hidden(x, prefix_lens, n_loops=n_loops))

    def encode_problem_concept(self, prompt_ids: torch.Tensor) -> torch.Tensor:
        B, T = prompt_ids.shape
        pfx = torch.full((B,), T, dtype=torch.long, device=prompt_ids.device)
        h = self.encode_hidden(prompt_ids, pfx)
        valid = (prompt_ids != PAD).float().unsqueeze(-1)
        pooled = (h.float() * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        return F.normalize(self.eq_proj(pooled.to(self.eq_proj[0].weight.dtype)).float(), dim=-1)

    def verify_logits(self, x: torch.Tensor, prefix_lens: torch.Tensor, h: torch.Tensor | None = None) -> torch.Tensor:
        if h is None:
            h = self.encode_hidden(x, prefix_lens)
        B, T, _ = h.shape
        pos = torch.arange(T, device=x.device)[None, :]
        valid = x != PAD
        pfx_m = (pos < prefix_lens[:, None]) & valid
        ans_m = (pos >= prefix_lens[:, None]) & valid

        # Post-'|' answer pooling (keys directly on final answer tokens!)
        is_pipe = (x == PIPE) & ans_m
        pipe_pos = torch.where(is_pipe, pos, torch.full_like(pos, -1)).max(dim=1).values
        has_pipe = pipe_pos >= 0
        post_pipe_m = (pos > pipe_pos[:, None]) & ans_m
        use_ans_m = torch.where(has_pipe[:, None], post_pipe_m, ans_m)

        h_f = h.float()
        pfx_vec = (h_f * pfx_m.float().unsqueeze(-1)).sum(dim=1) / pfx_m.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        ans_vec = (h_f * use_ans_m.float().unsqueeze(-1)).sum(dim=1) / use_ans_m.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        v_in = torch.cat((pfx_vec, ans_vec), dim=-1).to(self.verifier[0].weight.dtype)
        return self.verifier(v_in).float().squeeze(-1)

    def latent_step_jepa_loss(self, x: torch.Tensor, h: torch.Tensor, prefix_lens: torch.Tensor) -> tuple[torch.Tensor, float]:
        B, T, _ = h.shape
        h_f = h.float()
        preds: list[torch.Tensor] = []
        tgts: list[torch.Tensor] = []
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
            if end_i > prev:
                spans.append(h_f[bi, prev:end_i].mean(dim=0))
            if len(spans) < 2:
                continue
            z = F.normalize(self.jepa_enc(torch.stack(spans, dim=0)), dim=-1)
            z_pred = F.normalize(self.jepa_pred(z[:-1]), dim=-1)
            preds.append(z_pred)
            tgts.append(z[1:].detach())
        if not preds:
            return torch.zeros((), device=x.device), 0.0
        P = torch.cat(preds, dim=0)
        G = torch.cat(tgts, dim=0)
        cos = (P * G).sum(dim=-1)
        return (1.0 - cos).mean(), float(cos.mean().item())

    @torch.no_grad()
    def generate_single(
        self,
        prompt_ids: list[int],
        max_new: int = 160,
        temperature: float = 0.0,
        n_loops: int | None = None,
        device: str | torch.device = "cpu",
    ) -> tuple[list[int], float]:
        was_tr = self.training
        self.eval()
        pfx_len = len(prompt_ids)
        seq = list(prompt_ids)
        pfx_t = torch.tensor([pfx_len], dtype=torch.long, device=device)

        for _ in range(max_new):
            x_t = torch.tensor([seq], dtype=torch.long, device=device)
            logits = self.forward(x_t, pfx_t, n_loops=n_loops)[0, -1, :].float()
            logits[PAD] = -1e9
            if temperature <= 1e-5:
                nxt = int(logits.argmax().item())
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                nxt = int(torch.multinomial(probs, num_samples=1).item())
            seq.append(nxt)
            if nxt == END:
                break

        x_fin = torch.tensor([seq], dtype=torch.long, device=device)
        conf = float(torch.sigmoid(self.verify_logits(x_fin, pfx_t)).item())
        self.train(was_tr)
        return seq[pfx_len:], conf

    @torch.no_grad()
    def generate_verified(
        self,
        prompt_ids: list[int],
        max_new: int = 160,
        best_of_n: int = 4,
        rerank_threshold: float = 0.88,
        device: str | torch.device = "cpu",
    ) -> tuple[list[int], float, int]:
        """Adaptive Universal Loops (`core_loops -> max_core_loops`) + Best-of-N Verifier Reranking (ZERO Python math!)."""
        best_ids, best_conf = self.generate_single(prompt_ids, max_new=max_new, temperature=0.0, n_loops=self.cfg.core_loops, device=device)
        loops_used = self.cfg.core_loops
        if best_conf >= rerank_threshold:
            return best_ids, best_conf, loops_used

        # Adaptive Compute: try deeper universal loops deterministically first!
        if self.cfg.max_core_loops > self.cfg.core_loops:
            deep_ids, deep_conf = self.generate_single(prompt_ids, max_new=max_new, temperature=0.0, n_loops=self.cfg.max_core_loops, device=device)
            if deep_conf > best_conf:
                best_ids, best_conf = deep_ids, deep_conf
                loops_used = self.cfg.max_core_loops
            if best_conf >= rerank_threshold:
                return best_ids, best_conf, loops_used

        # Stochastic Best-of-N exploration with deeper loops
        for temp in (0.35, 0.55, 0.70)[: max(0, best_of_n - 1)]:
            cand_ids, cand_conf = self.generate_single(prompt_ids, max_new=max_new, temperature=temp, n_loops=self.cfg.max_core_loops, device=device)
            if cand_conf > best_conf:
                best_ids, best_conf = cand_ids, cand_conf
                loops_used = self.cfg.max_core_loops
        return best_ids, best_conf, loops_used
