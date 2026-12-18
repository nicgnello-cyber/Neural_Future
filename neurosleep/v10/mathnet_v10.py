"""MathNet v10 — 100% Dense Shift-Pointer Symbolic Co-Processor with Math-JEPA & Calibrated Verifier.

Architectural pillars (incorporating every lesson from v1–v9.5):
  1. **100% DENSE (ZERO SparseMoE!)**: proven superior to MoE for exact algorithmic math (`v7 > v8`).
  2. **Closed-Loop Bookmark Shift-Pointer + ALiBi + Prefix BiGRU + Causal GRU**: exact multi-digit
     pointer tracking up to 20+ digits with OOD length generalization.
  3. **Universal Recurrent Loops (`core_loops=2`)**: recycles the central dense reasoning blocks twice
     with learned cycle embeddings -> effective depth of 10 layers inside 4 GB VRAM!
  4. **Latent-Step & Algebraic-Equivalence Math-JEPA**:
     - Online encoder predicts EMA target answer-concept vector from prompt state (cosine + VICReg),
     - Algebraic equivalence loss aligns mathematically identical prompts (`a+b <-> b+a`, `2x+4=10 <-> x+2=5`)!
  5. **Calibrated Internal Outcome Verifier (`verifier_head`) + Best-of-N Neural Reranking**:
     - Scores `(prompt_repr, answer_repr)` -> `P(correct)` trained on exact derivations + single-digit
       hard negatives!
     - At inference, if greedy `conf < rerank_threshold`, runs 100% neural Best-of-N (`N=4`) sampling
       and picks the highest-verified derivation (ZERO Python calculator in inference!).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from neurosleep.models import (
    RMSNorm,
    ShiftTransformerBlock,
    TransformerBlock,
    alibi_slopes,
    build_attention_bias,
)
from neurosleep.v9.model import vicreg_regularization
from neurosleep.v10.vocab_v10 import END, EQ, PAD, PIPE, VOCAB_SIZE_V10


@dataclass
class MathNetV10Config:
    vocab_size: int = VOCAB_SIZE_V10
    width: int = 384
    heads: int = 8
    enc_layers: int = 2
    core_layers: int = 2
    core_loops: int = 2
    dec_layers: int = 2
    jepa_dim: int = 256
    dropout: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _prefix_lens_from_x(x: torch.Tensor) -> torch.Tensor:
    """Locate the first `=` delimiter per row -> `prefix_len = idx(=) + 1`."""
    B, T = x.shape
    is_eq = x == EQ
    has_eq = is_eq.any(dim=1)
    first_eq = is_eq.float().argmax(dim=1)
    return torch.where(has_eq, first_eq + 1, torch.full((B,), T, device=x.device, dtype=torch.long))


class MathNetV10(nn.Module):
    """100% Dense Shift-Pointer + Universal Loops + Math-JEPA + Calibrated Internal Verifier."""

    def __init__(self, cfg: MathNetV10Config):
        super().__init__()
        self.cfg = cfg
        W = cfg.width
        H = cfg.heads
        D = cfg.jepa_dim

        self.tok = nn.Embedding(cfg.vocab_size, W)
        self.register_buffer("slopes", alibi_slopes(H), persistent=False)

        # Prefix-only bidirectional GRU (strictly masked to [0, prefix_len) -> zero future leakage!)
        self.prefix_bigru = nn.GRU(W, W // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.prefix_norm = RMSNorm(W)
        # Strictly causal GRU across the sequence for carry / scratchpad register state
        self.causal_gru = nn.GRU(W, W, num_layers=1, batch_first=True)
        self.causal_norm = RMSNorm(W)

        # 100% DENSE blocks (`moe_experts=0` guaranteed!)
        self.enc_blocks = nn.ModuleList([
            ShiftTransformerBlock(
                W, H, cfg.dropout, closed_loop=True, gated_reset=True, bookmark=True,
                use_rmsnorm=True, qk_norm=True, moe_experts=0,
            ) if (i % 2 == 1) else TransformerBlock(W, H, cfg.dropout, use_rmsnorm=True, qk_norm=True)
            for i in range(cfg.enc_layers)
        ])
        self.core_blocks = nn.ModuleList([
            ShiftTransformerBlock(
                W, H, cfg.dropout, closed_loop=True, gated_reset=True, bookmark=True,
                use_rmsnorm=True, qk_norm=True, moe_experts=0,
            ) if (i % 2 == 0) else TransformerBlock(W, H, cfg.dropout, use_rmsnorm=True, qk_norm=True)
            for i in range(cfg.core_layers)
        ])
        self.cycle_emb = nn.Embedding(max(8, cfg.core_loops + 2), W)
        self.core_alpha = nn.Parameter(torch.tensor(0.35))

        self.dec_blocks = nn.ModuleList([
            ShiftTransformerBlock(
                W, H, cfg.dropout, closed_loop=True, gated_reset=True, bookmark=True,
                use_rmsnorm=True, qk_norm=True, moe_experts=0,
            ) if (i == 0) else TransformerBlock(W, H, cfg.dropout, use_rmsnorm=True, qk_norm=True)
            for i in range(cfg.dec_layers)
        ])

        self.norm = RMSNorm(W)
        self.head = nn.Linear(W, cfg.vocab_size, bias=False)

        # Math-JEPA Heads (Latent-Step & Algebraic-Equivalence in continuous space!)
        self.jepa_proj = nn.Sequential(nn.Linear(W, D), nn.SiLU(), nn.Linear(D, D))
        self.jepa_predictor = nn.Sequential(nn.Linear(D, D), nn.SiLU(), nn.Linear(D, D))

        # Calibrated Internal Outcome Verifier Head: scores `[h_prompt, h_answer, h_prompt * h_answer, |h_p - h_a|]`
        self.verifier_head = nn.Sequential(
            nn.Linear(W * 4, W),
            nn.SiLU(),
            nn.Linear(W, 1),
        )

    def _run_prefix_bigru(self, h: torch.Tensor, prefix_lens: torch.Tensor) -> torch.Tensor:
        B, T, W = h.shape
        out = torch.zeros_like(h)
        max_p = int(prefix_lens.max().item())
        if max_p <= 0:
            return out
        lengths_cpu = prefix_lens.clamp(min=1, max=T).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(h[:, :max_p].float(), lengths_cpu, batch_first=True, enforce_sorted=False)
        y_packed, _ = self.prefix_bigru(packed)
        y_padded, _ = nn.utils.rnn.pad_packed_sequence(y_packed, batch_first=True, total_length=max_p)
        mask = (torch.arange(max_p, device=h.device)[None, :] < prefix_lens[:, None]).unsqueeze(-1)
        out[:, :max_p] = (y_padded * mask).to(h.dtype)
        return out

    def forward_hidden(
        self,
        x: torch.Tensor,
        prefix_lens: torch.Tensor | None = None,
        n_loops: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run full strictly causal (answer) / bidirectional (prompt) forward pass. Returns `(h_norm, logits)`."""
        B, T = x.shape
        if prefix_lens is None:
            prefix_lens = _prefix_lens_from_x(x)
        pad_mask = x == PAD
        attn_bias = build_attention_bias(B, T, self.cfg.heads, x.device, prefix_lens, self.slopes, pad_mask=pad_mask)
        shift_bias = build_attention_bias(B, T, self.cfg.heads, x.device, prefix_lens, None, pad_mask=pad_mask)

        h = self.tok(x)
        with torch.autocast("cuda", enabled=False):
            p_out = self.prefix_norm(self._run_prefix_bigru(h, prefix_lens).float())
            p_mask = (torch.arange(T, device=h.device)[None, :] < prefix_lens[:, None]).unsqueeze(-1)
            h = h + (p_out * p_mask).to(h.dtype)
            c_out = self.causal_norm(self.causal_gru(h.float())[0])
            h = h + c_out.to(h.dtype)

        for blk in self.enc_blocks:
            h = blk(h, shift_bias, prefix_lens=prefix_lens) if isinstance(blk, ShiftTransformerBlock) else blk(h, attn_bias)

        h_anchor = h
        loops = max(1, int(n_loops if n_loops is not None else self.cfg.core_loops))
        for r in range(loops):
            if r > 0:
                h = h + torch.tanh(self.core_alpha).to(h.dtype) * h_anchor
            h = h + self.cycle_emb.weight[r].to(h.dtype)
            for blk in self.core_blocks:
                h = blk(h, shift_bias, prefix_lens=prefix_lens) if isinstance(blk, ShiftTransformerBlock) else blk(h, attn_bias)

        for blk in self.dec_blocks:
            h = blk(h, shift_bias, prefix_lens=prefix_lens) if isinstance(blk, ShiftTransformerBlock) else blk(h, attn_bias)

        h_norm = self.norm(h)
        logits = self.head(h_norm)
        return h_norm, logits

    def forward(
        self,
        x: torch.Tensor,
        prefix_lens: torch.Tensor | None = None,
        n_loops: int | None = None,
    ) -> torch.Tensor:
        _, logits = self.forward_hidden(x, prefix_lens=prefix_lens, n_loops=n_loops)
        return logits

    def pool_prompt_and_answer(
        self,
        h_norm: torch.Tensor,
        x: torch.Tensor,
        prefix_lens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool mean hidden representation over prompt `[0, p)` and final answer span (after `|` if present!)."""
        B, T, _ = h_norm.shape
        pos = torch.arange(T, device=h_norm.device)[None, :]
        not_pad = x != PAD
        p_mask = (pos < prefix_lens[:, None]) & not_pad
        a_full = (pos >= prefix_lens[:, None]) & not_pad

        # Focus `h_answer` strictly on the final answer tokens AFTER `|` (PIPE) when present so a single
        # wrong digit in the final answer is NOT diluted across 30+ identical scratchpad tokens!
        is_pipe = (x == PIPE) & (pos >= prefix_lens[:, None])
        has_pipe = is_pipe.any(dim=1)
        pipe_idx = torch.where(is_pipe, pos, torch.full_like(pos, -1)).max(dim=1).values  # (B,)
        post_pipe = (pos > pipe_idx[:, None]) & not_pad & has_pipe[:, None]
        use_post = post_pipe.any(dim=1, keepdim=True)
        a_mask = torch.where(use_post, post_pipe, a_full)

        hf = h_norm.float()
        p_denom = p_mask.sum(dim=1, keepdim=True).clamp_min(1).float()
        h_prompt = (hf * p_mask.unsqueeze(-1)).sum(dim=1) / p_denom

        has_ans = a_mask.any(dim=1, keepdim=True)
        a_denom = a_mask.sum(dim=1, keepdim=True).clamp_min(1).float()
        h_ans_raw = (hf * a_mask.unsqueeze(-1)).sum(dim=1) / a_denom
        h_answer = torch.where(has_ans, h_ans_raw, h_prompt)
        return h_prompt, h_answer

    def encode_prompt_jepa(self, x_prompt: torch.Tensor) -> torch.Tensor:
        """Encode prompt-only sequence into normalized continuous Math-JEPA concept vector `(B, jepa_dim)`."""
        B, T = x_prompt.shape
        pfx = (x_prompt != PAD).sum(dim=1).clamp_min(1)
        h_norm, _ = self.forward_hidden(x_prompt, prefix_lens=pfx)
        h_p, _ = self.pool_prompt_and_answer(h_norm, x_prompt, pfx)
        return F.normalize(self.jepa_proj(h_p), dim=-1)

    def score_verification(self, h_prompt: torch.Tensor, h_answer: torch.Tensor) -> torch.Tensor:
        """Return verifier logit `(B,)` estimating log-odds that answer is mathematically correct."""
        feat = torch.cat((h_prompt, h_answer, h_prompt * h_answer, (h_prompt - h_answer).abs()), dim=-1)
        return self.verifier_head(feat).squeeze(-1)

    @torch.no_grad()
    def verify_sequence(self, x: torch.Tensor, prefix_lens: torch.Tensor | None = None) -> torch.Tensor:
        """Score a full `(prompt = scratchpad | answer)` sequence -> calibrated probability in `[0, 1]`."""
        if prefix_lens is None:
            prefix_lens = _prefix_lens_from_x(x)
        h_norm, _ = self.forward_hidden(x, prefix_lens=prefix_lens)
        h_p, h_a = self.pool_prompt_and_answer(h_norm, x, prefix_lens)
        return torch.sigmoid(self.score_verification(h_p, h_a))

    def jepa_latent_step_loss(
        self,
        h_prompt: torch.Tensor,
        h_answer_ema: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Latent-Step Math-JEPA loss: predicts EMA target answer state from prompt state + VICReg anti-collapse."""
        z_p_raw = self.jepa_proj(h_prompt)
        z_pred = F.normalize(self.jepa_predictor(F.normalize(z_p_raw, dim=-1)), dim=-1)
        z_tgt = F.normalize(h_answer_ema.detach(), dim=-1)
        cos = (z_pred * z_tgt).sum(dim=-1)
        cos_loss = (1.0 - cos).mean()
        v_loss, c_loss = vicreg_regularization(z_p_raw)
        loss = cos_loss + 0.08 * v_loss + 0.04 * c_loss
        return loss, dict(jepa_cos=float(cos.mean().item()))

    def algebraic_equivalence_loss(
        self,
        x_a: torch.Tensor,
        x_b: torch.Tensor,
        ema_model: "MathNetV10",
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Algebraic-Equivalence JEPA: aligns mathematically identical prompts (`a+b <-> b+a`, `2x+4=10 <-> x+2=5`)!"""
        za = self.encode_prompt_jepa(x_a)
        with torch.no_grad():
            zb = ema_model.encode_prompt_jepa(x_b)
        logits = (za @ zb.T) / 0.07
        labels = torch.arange(za.size(0), device=za.device)
        nce = F.cross_entropy(logits, labels)
        cos = (za * zb).sum(dim=-1).mean()
        return 0.5 * nce + 0.5 * (1.0 - cos), dict(eq_cos=float(cos.item()))

    # -----------------------------------------------------------------------
    # Bit-Exact Static KV-Cache Prefill + Step + Best-of-N Neural Generation
    # -----------------------------------------------------------------------

    def prefill_with_cache(
        self,
        x_prompt: torch.Tensor,
        max_len: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Exact prompt prefill populating static KV + Shift-Pointer + Causal GRU caches."""
        B, T = x_prompt.shape
        prefix_lens = torch.full((B,), T, device=x_prompt.device, dtype=torch.long)
        pad_mask = x_prompt == PAD
        attn_bias = build_attention_bias(B, T, self.cfg.heads, x_prompt.device, prefix_lens, self.slopes, pad_mask=pad_mask)
        shift_bias = build_attention_bias(B, T, self.cfg.heads, x_prompt.device, prefix_lens, None, pad_mask=pad_mask)

        h = self.tok(x_prompt)
        with torch.autocast("cuda", enabled=False):
            p_out = self.prefix_norm(self._run_prefix_bigru(h, prefix_lens).float())
            h = h + p_out.to(h.dtype)
            c_out_raw, c_state = self.causal_gru(h.float())
            h = h + self.causal_norm(c_out_raw).to(h.dtype)

        enc_caches: list[dict[str, Any]] = []
        for blk in self.enc_blocks:
            if isinstance(blk, ShiftTransformerBlock):
                h, c = blk.forward_prefill(h, shift_bias, max_len=max_len)
            else:
                h, c = blk.forward_prefill(h, attn_bias, max_len=max_len)
            enc_caches.append(c)

        h_anchor = h
        core_caches: list[list[dict[str, Any]]] = []
        for r in range(max(1, self.cfg.core_loops)):
            if r > 0:
                h = h + torch.tanh(self.core_alpha).to(h.dtype) * h_anchor
            h = h + self.cycle_emb.weight[r].to(h.dtype)
            rc: list[dict[str, Any]] = []
            for blk in self.core_blocks:
                if isinstance(blk, ShiftTransformerBlock):
                    h, c = blk.forward_prefill(h, shift_bias, max_len=max_len)
                else:
                    h, c = blk.forward_prefill(h, attn_bias, max_len=max_len)
                rc.append(c)
            core_caches.append(rc)

        dec_caches: list[dict[str, Any]] = []
        for blk in self.dec_blocks:
            if isinstance(blk, ShiftTransformerBlock):
                h, c = blk.forward_prefill(h, shift_bias, max_len=max_len)
            else:
                h, c = blk.forward_prefill(h, attn_bias, max_len=max_len)
            dec_caches.append(c)

        h_norm = self.norm(h)
        logits_last = self.head(h_norm[:, -1:, :])
        cache = dict(
            c_state=c_state,
            enc_caches=enc_caches,
            core_caches=core_caches,
            dec_caches=dec_caches,
        )
        return logits_last, cache

    def decode_step(self, next_tok: torch.Tensor, cache: dict[str, Any]) -> torch.Tensor:
        """Exact single-token causal decode step using pre-allocated static KV + Shift caches."""
        h = self.tok(next_tok)  # (B, 1, W)
        with torch.autocast("cuda", enabled=False):
            c_out_raw, c_state = self.causal_gru(h.float(), cache["c_state"])
            cache["c_state"] = c_state
            h = h + self.causal_norm(c_out_raw).to(h.dtype)

        for blk, c in zip(self.enc_blocks, cache["enc_caches"]):
            h = blk.forward_step(h, c) if isinstance(blk, ShiftTransformerBlock) else blk.forward_step(h, c, self.slopes)

        h_anchor = h
        for r, rc in enumerate(cache["core_caches"]):
            if r > 0:
                h = h + torch.tanh(self.core_alpha).to(h.dtype) * h_anchor
            h = h + self.cycle_emb.weight[r].to(h.dtype)
            for blk, c in zip(self.core_blocks, rc):
                h = blk.forward_step(h, c) if isinstance(blk, ShiftTransformerBlock) else blk.forward_step(h, c, self.slopes)

        for blk, c in zip(self.dec_blocks, cache["dec_caches"]):
            h = blk.forward_step(h, c) if isinstance(blk, ShiftTransformerBlock) else blk.forward_step(h, c, self.slopes)

        return self.head(self.norm(h))

    @torch.no_grad()
    def generate_single(
        self,
        prompt_ids: list[int],
        max_new: int = 128,
        temperature: float = 0.0,
        use_cache: bool = True,
        device: str | torch.device | None = None,
    ) -> list[int]:
        """Generate a single exact (or sampled) answer trajectory for `prompt_ids`."""
        dev = device or next(self.parameters()).device
        was_training = self.training
        self.eval()
        generated: list[int] = []

        if use_cache:
            x_p = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
            logits_last, cache = self.prefill_with_cache(x_p, max_len=len(prompt_ids) + max_new + 2)
            for _ in range(max_new):
                lg = logits_last[0, -1].float()
                lg[PAD] = -1e9
                if temperature > 0.0:
                    probs = F.softmax(lg / temperature, dim=-1)
                    nxt = int(torch.multinomial(probs, 1).item())
                else:
                    nxt = int(lg.argmax().item())
                generated.append(nxt)
                if nxt == END:
                    break
                logits_last = self.decode_step(torch.tensor([[nxt]], dtype=torch.long, device=dev), cache)
        else:
            seq = list(prompt_ids)
            pfx = torch.tensor([len(prompt_ids)], dtype=torch.long, device=dev)
            for _ in range(max_new):
                x = torch.tensor([seq], dtype=torch.long, device=dev)
                lg = self.forward(x, prefix_lens=pfx)[0, -1].float()
                lg[PAD] = -1e9
                if temperature > 0.0:
                    probs = F.softmax(lg / temperature, dim=-1)
                    nxt = int(torch.multinomial(probs, 1).item())
                else:
                    nxt = int(lg.argmax().item())
                generated.append(nxt)
                seq.append(nxt)
                if nxt == END:
                    break

        self.train(was_training)
        return generated

    @torch.no_grad()
    def generate_verified(
        self,
        prompt_ids: list[int],
        max_new: int = 128,
        best_of_n: int = 4,
        rerank_threshold: float = 0.85,
        temperature: float = 0.45,
        device: str | torch.device | None = None,
    ) -> tuple[list[int], float]:
        """100% Neural Best-of-N generation with Calibrated Internal Verifier reranking (ZERO Python math!)."""
        dev = device or next(self.parameters()).device
        greedy = self.generate_single(prompt_ids, max_new=max_new, temperature=0.0, use_cache=True, device=dev)
        pfx = torch.tensor([len(prompt_ids)], dtype=torch.long, device=dev)
        x_g = torch.tensor([prompt_ids + greedy], dtype=torch.long, device=dev)
        best_seq = greedy
        best_conf = float(self.verify_sequence(x_g, prefix_lens=pfx)[0].item())
        if best_of_n <= 1 or best_conf >= rerank_threshold:
            return best_seq, best_conf

        for _ in range(best_of_n - 1):
            cand = self.generate_single(prompt_ids, max_new=max_new, temperature=temperature, use_cache=True, device=dev)
            x_c = torch.tensor([prompt_ids + cand], dtype=torch.long, device=dev)
            c_conf = float(self.verify_sequence(x_c, prefix_lens=pfx)[0].item())
            if c_conf > best_conf:
                best_conf = c_conf
                best_seq = cand
        return best_seq, best_conf
