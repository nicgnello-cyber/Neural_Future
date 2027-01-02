"""NeuroSleep v13-Max — Unified Frontier Transformer LLM (`Dense 733M` OR `1.65B Fine-Grained MoE / ~630M Active`).

Frontier 2026 architecture upgrades:
  1. **Fine-Grained Shared + Routed MoE (DeepSeek-V3 / Qwen3-MoE style):**
     `1 Shared Expert + 8 Routed Experts (Top-2)` with **Aux-Loss-Free Dynamic Bias Load Balancing**
     -> `2.2x` total knowledge capacity (`~1.65B` params) at the compute cost of a `~630M` dense model!
  2. **Multi-Token Prediction (`MTP-2`, DeepSeek-V3):**
     Auxiliary `t+2` prediction head active ONLY during pretraining (`+0.25 * mtp_loss`, zero inference VRAM!).
  3. **Value Residual (`ResFormer` / modded-nanogpt):**
     Mixes layer-0 `V` into deeper layers (`v = (1 - lam)*v + lam*v0`) for lower `val_ppl` & sharper prompt fidelity.
  4. **Pure-PyTorch Weight-Only `INT8` Quantization (`quantize_model_int8_v13`):**
     Runs the full `~1.65B` MoE comfortably in **`~1.8 GB` peak VRAM on an RTX 3050 4 GB** with zero extra libraries!
  5. **GQA + RoPE (`theta=100k`) + QK-Norm + SwiGLU + FlashAttention-2 SDPA + KV-Cache + Epistemic Head + Optional Coconut!**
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


class Int8LinearV13(nn.Module):
    """Pure-PyTorch per-channel symmetric weight-only INT8 linear layer (50% VRAM, zero extra deps!)."""

    def __init__(self, qweight: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor | None = None):
        super().__init__()
        self.register_buffer("qweight", qweight)
        self.register_buffer("scale", scale)
        if bias is not None:
            self.register_buffer("bias", bias)
        else:
            self.bias = None

    @classmethod
    @torch.no_grad()
    def from_linear(cls, lin: nn.Linear) -> "Int8LinearV13":
        w = lin.weight.detach().float()
        scale = (w.abs().amax(dim=1, keepdim=True).clamp(min=1e-6) / 127.0).to(torch.float16)
        qw = (w / scale.float()).round().clamp(-127, 127).to(torch.int8)
        b = lin.bias.detach().clone() if lin.bias is not None else None
        return cls(qw, scale, b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.qweight.to(x.dtype) * self.scale.to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


def quantize_model_int8_v13(model: nn.Module) -> nn.Module:
    """Replace internal Linear layers (excluding tied `lm_head` & tiny routers) with `Int8LinearV13` in-place."""
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full_name = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear):
                if child_name in ("lm_head", "router") or min(child.weight.shape) < 32:
                    continue
                setattr(module, child_name, Int8LinearV13.from_linear(child))
    return model


class FineGrainedMoEFFNV13(nn.Module):
    """DeepSeek-V3 style Fine-Grained MoE: 1 Shared Expert + N Routed Experts (Top-K) + Aux-Loss-Free Bias Balancing."""

    def __init__(self, width: int, n_routed: int, top_k: int, expert_ffn_dim: int, shared_ffn_dim: int):
        super().__init__()
        self.n_routed = n_routed
        self.top_k = top_k
        self.shared = SwiGLUV13(width, shared_ffn_dim)
        self.router = nn.Linear(width, n_routed, bias=False)
        self.experts = nn.ModuleList([SwiGLUV13(width, expert_ffn_dim) for _ in range(n_routed)])
        # Aux-loss-free load-balancing bias (updated without gradients during training!)
        self.register_buffer("expert_bias", torch.zeros(n_routed, dtype=torch.float32))
        self.balance_gamma = 0.001

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        flat_x = x.reshape(-1, orig_shape[-1])  # (N, D)
        shared_out = self.shared(flat_x)

        logits = self.router(flat_x.to(self.router.weight.dtype)).float()
        probs = torch.sigmoid(logits)
        sel_scores = probs + self.expert_bias.unsqueeze(0)
        _, topk_idx = sel_scores.topk(self.top_k, dim=-1)  # (N, K)
        topk_w = probs.gather(-1, topk_idx)
        topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)).to(flat_x.dtype)

        # Aux-loss-free dynamic load balance update (DeepSeek-V3!)
        if self.training:
            with torch.no_grad():
                counts = torch.bincount(topk_idx.reshape(-1), minlength=self.n_routed).float()
                mean_c = counts.mean()
                self.expert_bias.add_(self.balance_gamma * torch.sign(mean_c - counts))
                self.expert_bias.clamp_(-2.0, 2.0)

        routed_out = torch.zeros_like(flat_x)
        for e_idx, expert in enumerate(self.experts):
            tok_pos, slot_pos = torch.where(topk_idx == e_idx)
            if tok_pos.numel() == 0:
                continue
            y_e = expert(flat_x[tok_pos])
            w_e = topk_w[tok_pos, slot_pos].unsqueeze(-1)
            routed_out.index_add_(0, tok_pos, (y_e * w_e).to(routed_out.dtype))

        return (shared_out + routed_out).view(orig_shape)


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
    # Frontier MoE, MTP-2 & ResFormer options (default 0/False preserves 100% dense compatibility!)
    n_routed_experts: int = 0
    moe_top_k: int = 2
    expert_ffn_dim: int = 1792
    shared_ffn_dim: int = 1792
    use_value_residual: bool = True
    use_mtp: bool = False
    use_checkpoint: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


LLM_PRESETS_V13: dict[str, dict[str, Any]] = {
    # ~42M fast local dense verification preset
    "local45m": dict(width=512, n_layers=8, n_heads=8, n_kv_heads=2, ffn_dim=1536, max_seq_len=2048, use_value_residual=True, use_mtp=True),
    # ~68M fast local MoE verification preset
    "local_moe": dict(width=384, n_layers=6, n_heads=6, n_kv_heads=2, ffn_dim=1024, n_routed_experts=4, moe_top_k=2, expert_ffn_dim=512, shared_ffn_dim=512, max_seq_len=2048, use_value_residual=True, use_mtp=True),
    # ~365M budget-smart dense preset
    "mid360m": dict(width=1024, n_layers=24, n_heads=16, n_kv_heads=4, ffn_dim=2816, max_seq_len=4096, use_value_residual=True, use_mtp=True),
    # ~733M unified Frontier dense preset (~1.49 GB BF16 VRAM)
    "frontier720m": dict(width=1536, n_layers=27, n_heads=12, n_kv_heads=4, ffn_dim=4096, max_seq_len=4096, use_value_residual=True, use_mtp=True),
    # ~1.65B Fine-Grained MoE (~632M active/token!) + MTP-2 + Value Residual -> ~1.8 GB INT8 on RTX 3050 4 GB!
    "max1700m_moe": dict(
        width=1280, n_layers=24, n_heads=10, n_kv_heads=2, ffn_dim=1792,
        n_routed_experts=8, moe_top_k=2, expert_ffn_dim=1792, shared_ffn_dim=1792,
        max_seq_len=4096, use_value_residual=True, use_mtp=True,
    ),
}


class GQAAttentionV13(nn.Module):
    def __init__(self, cfg: LLMConfigV13, layer_idx: int = 0):
        super().__init__()
        assert cfg.width % cfg.n_heads == 0
        assert cfg.n_heads % cfg.n_kv_heads == 0
        self.layer_idx = layer_idx
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.width // cfg.n_heads
        self.kv_rep = cfg.n_heads // cfg.n_kv_heads
        self.rope_theta = cfg.rope_theta
        self.use_v_res = cfg.use_value_residual and layer_idx > 0

        self.q_proj = nn.Linear(cfg.width, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.width, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.width, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.head_dim, cfg.width, bias=False)
        self.q_norm = RMSNormV13(self.head_dim)
        self.k_norm = RMSNormV13(self.head_dim)
        if self.use_v_res:
            self.v_res_logit = nn.Parameter(torch.tensor(-1.5, dtype=torch.float32))

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        pos_offset: int = 0,
        v0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        B, T, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(B, T, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim)).transpose(1, 2)
        v_raw = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.use_v_res and v0 is not None:
            lam = torch.sigmoid(self.v_res_logit).to(v_raw.dtype)
            v = (1.0 - lam) * v_raw + lam * v0
        else:
            v = v_raw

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
        return self.o_proj(out), new_cache, v_raw


class TransformerBlockV13(nn.Module):
    def __init__(self, cfg: LLMConfigV13, layer_idx: int = 0, force_dense: bool = False):
        super().__init__()
        self.norm1 = RMSNormV13(cfg.width)
        self.attn = GQAAttentionV13(cfg, layer_idx=layer_idx)
        self.norm2 = RMSNormV13(cfg.width)
        if cfg.n_routed_experts > 0 and not force_dense:
            self.ffn: nn.Module = FineGrainedMoEFFNV13(
                cfg.width, cfg.n_routed_experts, cfg.moe_top_k, cfg.expert_ffn_dim, cfg.shared_ffn_dim
            )
        else:
            self.ffn = SwiGLUV13(cfg.width, cfg.ffn_dim)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        pos_offset: int = 0,
        v0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        h, new_cache, v_raw = self.attn(self.norm1(x), attn_mask=attn_mask, kv_cache=kv_cache, pos_offset=pos_offset, v0=v0)
        x = x + h
        x = x + self.ffn(self.norm2(x))
        return x, new_cache, v_raw


class MTPHeadV13(nn.Module):
    """DeepSeek-V3 Multi-Token Prediction (`t+2`) head — active ONLY during pretraining (`0` inference VRAM!)."""

    def __init__(self, cfg: LLMConfigV13):
        super().__init__()
        self.norm_h = RMSNormV13(cfg.width)
        self.norm_e = RMSNormV13(cfg.width)
        self.proj = nn.Linear(2 * cfg.width, cfg.width, bias=False)
        self.block = TransformerBlockV13(cfg, layer_idx=0, force_dense=True)
        self.out_norm = RMSNormV13(cfg.width)

    def forward(self, h_prev: torch.Tensor, next_emb: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        fused = self.proj(torch.cat((self.norm_h(h_prev), self.norm_e(next_emb)), dim=-1))
        out, _, _ = self.block(fused, attn_mask=attn_mask)
        return self.out_norm(out)


class NeuroSleepLLMv13(nn.Module):
    """Unified Modern Decoder-Only Transformer LLM (Dense OR Fine-Grained MoE + MTP-2 + Value Residual + INT8)."""

    def __init__(self, cfg: LLMConfigV13):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.width)
        self.layers = nn.ModuleList([TransformerBlockV13(cfg, layer_idx=i) for i in range(cfg.n_layers)])
        self.norm = RMSNormV13(cfg.width)
        self.lm_head = nn.Linear(cfg.width, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

        self.epistemic_head = nn.Sequential(
            nn.Linear(cfg.width, cfg.width // 4),
            nn.SiLU(),
            nn.Linear(cfg.width // 4, 1),
        )
        self.latent_thought_proj = nn.Linear(cfg.width, cfg.width, bias=False)
        self.mtp_head: MTPHeadV13 | None = MTPHeadV13(cfg) if cfg.use_mtp else None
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

    def param_summary(self) -> dict[str, int]:
        """Return exact total, inference (excl. MTP), and active-per-token parameter counts."""
        total = sum(p.numel() for p in self.parameters())
        mtp_p = sum(p.numel() for p in self.mtp_head.parameters()) if self.mtp_head is not None else 0
        infer_total = total - mtp_p
        if self.cfg.n_routed_experts > 0:
            inactive_experts = self.cfg.n_routed_experts - self.cfg.moe_top_k
            one_exp_p = sum(p.numel() for p in self.layers[0].ffn.experts[0].parameters())  # type: ignore[union-attr]
            active = infer_total - self.cfg.n_layers * inactive_experts * one_exp_p
        else:
            active = infer_total
        return {"total": total, "inference_total": infer_total, "active_per_token": active, "mtp": mtp_p}

    def drop_mtp_for_inference(self) -> None:
        """Free pretraining-only MTP head before local INT8/BF16 deployment."""
        self.mtp_head = None

    @staticmethod
    def _build_doc_causal_mask(input_ids: torch.Tensor) -> torch.Tensor | None:
        has_end = bool((input_ids[:, :-1] == END_ID).any().item())
        if not has_end:
            return None
        B, T = input_ids.shape
        dev = input_ids.device
        is_end_prev = torch.zeros_like(input_ids, dtype=torch.long)
        is_end_prev[:, 1:] = (input_ids[:, :-1] == END_ID).long()
        doc_ids = is_end_prev.cumsum(dim=1)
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
        v0: torch.Tensor | None = None
        for i, layer in enumerate(self.layers):
            kv_i = past_kvs[i] if past_kvs is not None else None
            if use_ckpt:
                if i == 0:
                    x, _, v0 = layer(x, attn_mask=attn_mask, kv_cache=None, pos_offset=pos_offset, v0=None)
                else:
                    def _run(inp, v_zero, blk=layer, msk=attn_mask, off=pos_offset):
                        out, _, _ = blk(inp, attn_mask=msk, kv_cache=None, pos_offset=off, v0=v_zero)
                        return out
                    x = grad_checkpoint(_run, x, v0, use_reentrant=False)
                new_kvs.append((x.new_empty(0), x.new_empty(0)))
            else:
                x, nkv, v_raw = layer(x, attn_mask=attn_mask, kv_cache=kv_i, pos_offset=pos_offset, v0=(None if i == 0 else v0))
                if i == 0:
                    v0 = v_raw
                new_kvs.append(nkv)
        return self.norm(x), new_kvs

    def _epistemic_logit(self, h_last: torch.Tensor) -> torch.Tensor:
        w = getattr(self.epistemic_head[0], "weight", None)
        w_dtype = w.dtype if w is not None else h_last.dtype
        return self.epistemic_head(h_last.to(w_dtype)).squeeze(-1).float()

    def forward_pretrain(
        self,
        x_seq: torch.Tensor,
        fast_causal: bool = False,
        selective_ratio: float = 1.0,
        ref_token_losses: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Packed causal LM pretraining with optional FlashAttention-2 `fast_causal`, DeepSeek-V3 `MTP-2`,
        AND statistical Goldilocks/RHO-1 Selective Token Weighting (`selective_ratio < 1.0`)!
        """
        inp = x_seq[:, :-1]
        tgt = x_seq[:, 1:]
        mask = None if fast_causal else self._build_doc_causal_mask(inp)
        h, _ = self.forward_hidden(input_ids=inp, attn_mask=mask)
        logits = self.lm_head(h)
        flat_tgt = tgt.reshape(-1)
        valid = flat_tgt != PAD_ID
        ce_tok = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), flat_tgt, reduction="none")
        raw_lm = (ce_tok * valid.float()).sum() / valid.float().sum().clamp(min=1.0)
        metrics: dict[str, float] = {"lm": float(raw_lm.item())}

        if selective_ratio < 0.999 and self.training and int(valid.sum().item()) > 16:
            with torch.no_grad():
                ce_det = ce_tok.detach()
                val_ce = ce_det[valid]
                mu = val_ce.mean()
                std = val_ce.std().clamp(min=1e-4)
                z = (ce_det - mu) / std
                is_outlier = z > 3.5
                if ref_token_losses is not None:
                    score = ce_det - ref_token_losses.detach().reshape(-1)
                else:
                    score = ce_det
                clean_mask = valid & (~is_outlier)
                pool = score[clean_mask] if int(clean_mask.sum().item()) > 8 else score[valid]
                q_thr = torch.quantile(pool.float(), max(0.0, min(0.95, 1.0 - selective_ratio)))
                # Informative tokens = 1.0, trivial grammar tokens = 0.15 (soft attenuation!), extreme noise outliers = 0.25
                w = torch.where(score >= q_thr, torch.ones_like(ce_det), torch.full_like(ce_det, 0.15))
                w = torch.where(is_outlier, torch.full_like(ce_det, 0.25), w)
                w = w * valid.float()
                metrics["outlier_frac"] = float((is_outlier & valid).float().sum().item() / valid.float().sum().clamp(min=1.0).item())
            lm_loss = (ce_tok * w).sum() / w.sum().clamp(min=1.0)
            metrics["sel_lm"] = float(lm_loss.item())
        else:
            lm_loss = raw_lm

        total = lm_loss

        if self.mtp_head is not None and inp.size(1) > 2:
            # Predict token `t+2` conditioned on `h[t]` and `embed(tgt[t])`!
            next_emb = self.embed(tgt[:, :-1])
            m_mtp = mask[:, :, :-1, :-1] if mask is not None else None
            h_mtp = self.mtp_head(h[:, :-1], next_emb, attn_mask=m_mtp)
            mtp_logits = self.lm_head(h_mtp)
            mtp_tgt = tgt[:, 1:]
            mtp_loss = F.cross_entropy(mtp_logits.float().reshape(-1, mtp_logits.size(-1)), mtp_tgt.reshape(-1), ignore_index=PAD_ID)
            total = total + 0.25 * mtp_loss
            metrics["mtp"] = float(mtp_loss.item())

        return total, metrics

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
                    w_lt = getattr(self.latent_thought_proj, "weight", None)
                    lat_in = self.latent_thought_proj(cur_h.to(w_lt.dtype if w_lt is not None else cur_h.dtype))
                    cur_h, kvs = self.forward_hidden(inputs_embeds=lat_in, past_kvs=kvs, pos_offset=pos)
                    pos += 1
                resp_ids = full_ids[bi : bi + 1, p_end:]
                r_len = int((resp_ids != PAD_ID).sum().item())
                if r_len <= 0:
                    continue
                r_toks = resp_ids[:, :r_len]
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
        dev = torch.device(device)
        p_t = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
        h, kvs = self.forward_hidden(input_ids=p_t, pos_offset=0)
        cur_h = h[:, -1:, :]
        ep_logit = float(self._epistemic_logit(cur_h.squeeze(1)).item())
        ep_prob = float(torch.sigmoid(torch.tensor(ep_logit)).item())
        pos = p_t.size(1)

        for _ in range(n_latent):
            w_lt = getattr(self.latent_thought_proj, "weight", None)
            lat_in = self.latent_thought_proj(cur_h.to(w_lt.dtype if w_lt is not None else cur_h.dtype))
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

        return {"token_ids": out_ids, "epistemic_prob": ep_prob, "epistemic_logit": ep_logit}
