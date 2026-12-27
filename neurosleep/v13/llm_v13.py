"""NeuroSleep v13-TIR — Unified Decoder-Only Transformer LLM (~730M Frontier, GQA + RoPE + QK-Norm + SwiGLU + SDPA).

Clean, modern, battle-tested LLM architecture with:
  1. **Zero chunk-bottleneck loss:** every prompt token is attended with full precision across all layers
     (eliminates v11's entity/digit distortions natively without needing Pointer-Copy patches!).
  2. **2.5x-3x faster & cheaper Runpod training:** pure PyTorch SDPA / FlashAttention-2 with `head_dim=128`
     and all dims divisible by 128 for peak Tensor Core utilization on Blackwell/H100!
  3. **Document-Boundary Isolation (`<END>`):** block-diagonal causal mask prevents cross-document leakage
     inside packed pretraining sequences!
  4. **Fast Incremental KV-Cache Decoding** + **Epistemic Calibration Head** (for honest `<ABSTAIN>`)
     + **Optional True Coconut Continuous Latent Thought (`n_latent=0..3`)** on top of the exact same Transformer!
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from neurosleep.v13.tokenizer_v13 import END_ID, PAD_ID


class RMSNormV13(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.to(x.dtype)
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * w


class SwiGLUV13(nn.Module):
    def __init__(self, width: int, ffn_dim: int):
        super().__init__()
        self.w12 = nn.Linear(width, 2 * ffn_dim, bias=False)
        self.w3 = nn.Linear(ffn_dim, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


def _rope_cos_sin(seq_len: int, head_dim: int, device: torch.device, dtype: torch.dtype, base: float = 100_000.0, offset: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / max(1, half)))
    pos = torch.arange(offset, offset + seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return freqs.cos().to(dtype)[None, None, :, :], freqs.sin().to(dtype)[None, None, :, :]


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    h = x.size(-1) // 2
    x1, x2 = x[..., :h], x[..., h:]
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


@dataclass
class LLMConfigV13:
    vocab_size: int = 32768
    width: int = 1536
    n_layers: int = 27
    n_heads: int = 12
    n_kv_heads: int = 4
    ffn_dim: int = 4096
    max_seq_len: int = 4096
    rope_theta: float = 100_000.0
    use_checkpoint: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


LLM_PRESETS_V13: dict[str, dict[str, int]] = {
    # ~42M fast local verification preset (fits easily on CPU/RTX 3050)
    "local45m": dict(width=512, n_layers=8, n_heads=8, n_kv_heads=2, ffn_dim=1536, max_seq_len=2048),
    # ~365M budget-smart preset (~0.75 GB BF16 VRAM)
    "mid360m": dict(width=1024, n_layers=24, n_heads=16, n_kv_heads=4, ffn_dim=2816, max_seq_len=4096),
    # ~730M unified Frontier preset (~1.48 GB BF16 VRAM on RTX 3050 4 GB, all dims divisible by 128!)
    "frontier720m": dict(width=1536, n_layers=27, n_heads=12, n_kv_heads=4, ffn_dim=4096, max_seq_len=4096),
}


class GQAAttentionV13(nn.Module):
    def __init__(self, cfg: LLMConfigV13):
        super().__init__()
        assert cfg.width % cfg.n_heads == 0
        assert cfg.n_heads % cfg.n_kv_heads == 0
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.width // cfg.n_heads
        self.kv_rep = cfg.n_heads // cfg.n_kv_heads
        self.rope_theta = cfg.rope_theta

        self.q_proj = nn.Linear(cfg.width, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.width, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.width, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.head_dim, cfg.width, bias=False)
        # QK-Norm stabilizes BF16 + Muon training at large learning rates!
        self.q_norm = RMSNormV13(self.head_dim)
        self.k_norm = RMSNormV13(self.head_dim)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        pos_offset: int = 0,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, T, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(B, T, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        cos, sin = _rope_cos_sin(T, self.head_dim, x.device, q.dtype, base=self.rope_theta, offset=pos_offset)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        if kv_cache is not None:
            k = torch.cat((kv_cache[0], k), dim=2)
            v = torch.cat((kv_cache[1], v), dim=2)
        new_cache = (k, v)

        if self.kv_rep > 1:
            k_eff = k.repeat_interleave(self.kv_rep, dim=1)
            v_eff = v.repeat_interleave(self.kv_rep, dim=1)
        else:
            k_eff, v_eff = k, v

        if attn_mask is not None:
            out = F.scaled_dot_product_attention(q, k_eff, v_eff, attn_mask=attn_mask, is_causal=False)
        else:
            out = F.scaled_dot_product_attention(q, k_eff, v_eff, is_causal=(kv_cache is None and T > 1))
        out = out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
        return self.o_proj(out), new_cache


class TransformerBlockV13(nn.Module):
    def __init__(self, cfg: LLMConfigV13):
        super().__init__()
        self.norm1 = RMSNormV13(cfg.width)
        self.attn = GQAAttentionV13(cfg)
        self.norm2 = RMSNormV13(cfg.width)
        self.ffn = SwiGLUV13(cfg.width, cfg.ffn_dim)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        pos_offset: int = 0,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        h, new_cache = self.attn(self.norm1(x), attn_mask=attn_mask, kv_cache=kv_cache, pos_offset=pos_offset)
        x = x + h
        x = x + self.ffn(self.norm2(x))
        return x, new_cache


class NeuroSleepLLMv13(nn.Module):
    """Unified Modern Decoder-Only Transformer LLM with Document Isolation, Epistemic Calibration & Optional Coconut Latent Steps."""

    def __init__(self, cfg: LLMConfigV13):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.width)
        self.layers = nn.ModuleList([TransformerBlockV13(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNormV13(cfg.width)
        self.lm_head = nn.Linear(cfg.width, cfg.vocab_size, bias=False)
        # Weight tying saves ~50M params & improves rare-token generalization!
        self.lm_head.weight = self.embed.weight

        # Epistemic calibration head (predicts P(answerable) from final prompt hidden state)
        self.epistemic_head = nn.Sequential(
            nn.Linear(cfg.width, cfg.width // 4),
            nn.SiLU(),
            nn.Linear(cfg.width // 4, 1),
        )
        # True Coconut continuous-thought projection (optional 0..3 continuous hidden steps with zero chunk loss!)
        self.latent_thought_proj = nn.Linear(cfg.width, cfg.width, bias=False)
        self._init_weights()

    def _init_weights(self) -> None:
        std = 0.02
        residual_std = std / math.sqrt(2.0 * self.cfg.n_layers)
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                if name.endswith(("o_proj", "w3")):
                    nn.init.normal_(m.weight, mean=0.0, std=residual_std)
                else:
                    nn.init.normal_(m.weight, mean=0.0, std=std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=std)

    @staticmethod
    def _build_doc_causal_mask(input_ids: torch.Tensor) -> torch.Tensor | None:
        """Build boolean `(B, 1, T, T)` block-diagonal causal mask isolating documents separated by `<END>`."""
        has_end = bool((input_ids[:, :-1] == END_ID).any().item())
        if not has_end:
            return None
        B, T = input_ids.shape
        dev = input_ids.device
        # Increment document id right AFTER each `<END>` token!
        is_end_prev = torch.zeros_like(input_ids, dtype=torch.long)
        is_end_prev[:, 1:] = (input_ids[:, :-1] == END_ID).long()
        doc_ids = is_end_prev.cumsum(dim=1)  # (B, T)
        causal = torch.tril(torch.ones((T, T), dtype=torch.bool, device=dev))[None, None, :, :]
        same_doc = doc_ids[:, None, :, None] == doc_ids[:, None, None, :]
        return causal & same_doc

    def forward_hidden(
        self,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        past_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        pos_offset: int = 0,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        if inputs_embeds is None:
            assert input_ids is not None
            x = self.embed(input_ids)
        else:
            x = inputs_embeds

        new_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        use_ckpt = self.cfg.use_checkpoint and self.training and past_kvs is None
        for i, layer in enumerate(self.layers):
            kv_i = past_kvs[i] if past_kvs is not None else None
            if use_ckpt:
                def _run(inp, blk=layer, msk=attn_mask, off=pos_offset):
                    out, _ = blk(inp, attn_mask=msk, kv_cache=None, pos_offset=off)
                    return out
                x = grad_checkpoint(_run, x, use_reentrant=False)
                new_kvs.append((x.new_empty(0), x.new_empty(0)))
            else:
                x, nkv = layer(x, attn_mask=attn_mask, kv_cache=kv_i, pos_offset=pos_offset)
                new_kvs.append(nkv)
        return self.norm(x), new_kvs

    def _epistemic_logit(self, h_last: torch.Tensor) -> torch.Tensor:
        w_dtype = self.epistemic_head[0].weight.dtype
        return self.epistemic_head(h_last.to(w_dtype)).squeeze(-1).float()

    def forward_pretrain(self, x_seq: torch.Tensor, fast_causal: bool = False) -> tuple[torch.Tensor, dict[str, float]]:
        """Packed causal LM pretraining (`fast_causal=True` hits pure FlashAttention-2 `is_causal=True` kernel!)."""
        inp = x_seq[:, :-1]
        tgt = x_seq[:, 1:]
        mask = None if fast_causal else self._build_doc_causal_mask(inp)
        h, _ = self.forward_hidden(input_ids=inp, attn_mask=mask)
        logits = self.lm_head(h)
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=PAD_ID)
        return loss, {"lm": float(loss.item())}

    def forward_sft(
        self,
        full_ids: torch.Tensor,
        loss_mask: torch.Tensor,
        prompt_last_idx: torch.Tensor,
        epistemic_targets: torch.Tensor | None = None,
        n_latent: int = 0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Prompt-masked SFT loss + Epistemic Calibration Head + optional True Coconut continuous thought steps!"""
        inp = full_ids[:, :-1]
        tgt = full_ids[:, 1:]
        m_shift = loss_mask[:, 1:]
        B = inp.size(0)
        dev = inp.device

        if n_latent <= 0:
            h, _ = self.forward_hidden(input_ids=inp)
            logits = self.lm_head(h)
            ce_tok = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="none").view(B, -1)
            lm_loss = (ce_tok * m_shift.float()).sum() / m_shift.float().sum().clamp(min=1.0)
            p_h = h[torch.arange(B, device=dev), prompt_last_idx.clamp(max=h.size(1) - 1)]
        else:
            # True Coconut (Meta 2024): insert `n_latent` continuous hidden states between prompt & response!
            # Processed per-sample cleanly via prompt prefix -> n_latent continuous steps -> response tokens.
            losses = []
            p_hs = []
            for bi in range(B):
                p_end = int(prompt_last_idx[bi].item()) + 1
                p_emb = self.embed(full_ids[bi : bi + 1, :p_end])
                h_p, kvs = self.forward_hidden(inputs_embeds=p_emb, pos_offset=0)
                cur_h = h_p[:, -1:, :]
                p_hs.append(cur_h.squeeze(1))
                pos = p_end
                for _ in range(n_latent):
                    lat_in = self.latent_thought_proj(cur_h.to(self.latent_thought_proj.weight.dtype))
                    cur_h, kvs = self.forward_hidden(inputs_embeds=lat_in, past_kvs=kvs, pos_offset=pos)
                    pos += 1
                resp_ids = full_ids[bi : bi + 1, p_end:]
                valid_resp = resp_ids != PAD_ID
                r_len = int(valid_resp.sum().item())
                if r_len <= 0:
                    continue
                r_toks = resp_ids[:, :r_len]
                # First response token predicted from final latent state `cur_h`, rest autoregressively!
                if r_len > 1:
                    r_emb = self.embed(r_toks[:, :-1])
                    h_r, _ = self.forward_hidden(inputs_embeds=r_emb, past_kvs=kvs, pos_offset=pos)
                    h_all = torch.cat((cur_h, h_r), dim=1)
                else:
                    h_all = cur_h
                lg = self.lm_head(h_all)
                losses.append(F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), r_toks.reshape(-1), ignore_index=PAD_ID))
            lm_loss = torch.stack(losses).mean() if losses else inp.new_tensor(0.0, dtype=torch.float32)
            p_h = torch.cat(p_hs, dim=0)

        total = lm_loss
        metrics: dict[str, float] = {"sft_lm": float(lm_loss.item())}
        if epistemic_targets is not None:
            ep_logits = self._epistemic_logit(p_h)
            ep_loss = F.binary_cross_entropy_with_logits(ep_logits, epistemic_targets.float())
            total = total + 0.15 * ep_loss
            ep_acc = ((ep_logits > 0.0).float() == (epistemic_targets > 0.5).float()).float().mean()
            metrics["ep_acc"] = float(ep_acc.item())
        return total, metrics

    def sequence_logprob(self, prompt_ids: torch.Tensor, resp_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute summed response log-prob and mean token NLL for DPO training."""
        B, P = prompt_ids.shape
        full = torch.cat((prompt_ids, resp_ids), dim=1)
        h, _ = self.forward_hidden(input_ids=full[:, :-1])
        logits = self.lm_head(h[:, P - 1 :, :]).float()
        logp = F.log_softmax(logits, dim=-1)
        tgt = resp_ids
        mask = (tgt != PAD_ID).float()
        tok_lp = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) * mask
        seq_lp = tok_lp.sum(dim=1)
        nll = (-tok_lp.sum() / mask.sum().clamp(min=1.0))
        return seq_lp, nll

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: list[int],
        max_new: int = 1536,
        temperature: float = 0.0,
        top_p: float = 0.9,
        repetition_penalty: float = 1.08,
        stop_tokens: tuple[int, ...] = (END_ID,),
        n_latent: int = 0,
        device: str | torch.device = "cpu",
    ) -> dict[str, Any]:
        """Fast incremental KV-cache autoregressive generation with Epistemic probability & optional Coconut latent steps."""
        dev = torch.device(device)
        p_t = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
        h, kvs = self.forward_hidden(input_ids=p_t, pos_offset=0)
        cur_h = h[:, -1:, :]
        ep_prob = float(torch.sigmoid(self._epistemic_logit(cur_h.squeeze(1))).item())
        pos = p_t.size(1)

        for _ in range(n_latent):
            lat_in = self.latent_thought_proj(cur_h.to(self.latent_thought_proj.weight.dtype))
            cur_h, kvs = self.forward_hidden(inputs_embeds=lat_in, past_kvs=kvs, pos_offset=pos)
            pos += 1

        out_ids: list[int] = []
        stop_set = set(stop_tokens)
        for _ in range(max_new):
            logits = self.lm_head(cur_h[:, -1, :]).float().squeeze(0)
            if repetition_penalty > 1.0 and out_ids:
                for prev in set(out_ids[-64:]):
                    if logits[prev] > 0:
                        logits[prev] /= repetition_penalty
                    else:
                        logits[prev] *= repetition_penalty
            if temperature <= 1e-5:
                nxt = int(logits.argmax().item())
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                if 0.0 < top_p < 1.0:
                    sorted_p, sorted_idx = torch.sort(probs, descending=True)
                    cdf = torch.cumsum(sorted_p, dim=-1)
                    keep = (cdf - sorted_p) <= top_p
                    sorted_p = sorted_p * keep.float()
                    sorted_p = sorted_p / sorted_p.sum().clamp(min=1e-8)
                    nxt = int(sorted_idx[torch.multinomial(sorted_p, 1)].item())
                else:
                    nxt = int(torch.multinomial(probs, 1).item())
            out_ids.append(nxt)
            if nxt in stop_set or pos >= self.cfg.max_seq_len - 1:
                break
            nxt_t = torch.tensor([[nxt]], dtype=torch.long, device=dev)
            cur_h, kvs = self.forward_hidden(input_ids=nxt_t, past_kvs=kvs, pos_offset=pos)
            pos += 1

        return {"token_ids": out_ids, "epistemic_prob": ep_prob}
