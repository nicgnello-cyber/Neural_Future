"""NeuroSleep v9: Dual-Stream Concept World Model (Next-Concept Prediction + Predictive JEPA).

Strict architectural separation of Ears, Brain, Precision Co-Processor, and Mouth:
  1. ConceptEncoder (E_theta):
     Maps any Italian sentence, logical rule, or formal equation into ONE continuous concept vector
     c in R^D via bidirectional RMSNorm+QK-Norm Transformer + Attention Pooling.
     Trained with Symmetric InfoNCE + VICReg anti-collapse (verified via spectral Effective Rank).
  2. PredictiveConceptCore (W_theta) — 100% TOKEN-FREE BRAIN:
     Has ZERO vocabulary, ZERO nn.Embedding, ZERO next-token cross-entropy!
     Operates strictly on sequences of continuous concept vectors [c_1, ..., c_k] using:
       - Variable-depth Looped Transformer + SparseMoEFFN (8 experts Top-2)
       - Strictly causal DifferentiableSlotMemory (16-slot Conceptual RAM for entity/state binding)
       - Conditional Rectified Flow-Matching Head predicting sharp next concepts c_{k+1} in R^D
       - Internal Verify Head enabling adaptive extra thinking cycles at test-time!
  3. ConceptDecoder (D_theta) — Lightweight Outer "Mouth":
     Translates a finished concept vector c into readable Italian / symbols via AdaLN-conditioned
     causal Transformer with exact KV-cache (verbalizes only; NEVER reasons).
  4. DensePointerBridge — Lesson from v8:
     100% DENSE (ZERO MoE!) Shift-Attention Dual-Bookmark module for exact arbitrary-length digit
     operations without MoE routing noise.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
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
from neurosleep.vocab import END, PAD
from neurosleep.v9.tokenizer import BOS_TXT


@dataclass
class ConceptConfig:
    vocab_size: int = 2048
    concept_dim: int = 256
    width: int = 256
    heads: int = 8
    enc_layers: int = 4
    core_layers: int = 4
    core_loops: int = 2
    core_moe_experts: int = 8
    core_moe_top_k: int = 2
    core_moe_dim: int = 256
    n_memory_slots: int = 16
    dec_layers: int = 3
    pointer_layers: int = 2
    dropout: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Anti-Collapse Losses & Spectral Effective Rank Telemetry
# ---------------------------------------------------------------------------

def effective_rank(z: torch.Tensor) -> float:
    """Compute Roy-Vetterli spectral Effective Rank of concept matrix z of shape (N, D).
    Values near D indicate healthy isotropic utilization; values near 1 indicate collapse.
    """
    with torch.no_grad():
        zf = z.detach().float()
        if zf.size(0) < 2:
            return 1.0
        zc = zf - zf.mean(dim=0, keepdim=True)
        s = torch.linalg.svdvals(zc)
        p = (s * s)
        total = p.sum().clamp_min(1e-12)
        p = (p / total).clamp_min(1e-12)
        entropy = -(p * p.log()).sum()
        return float(torch.exp(entropy).item())


def vicreg_regularization(z: torch.Tensor, eps: float = 1e-4) -> tuple[torch.Tensor, torch.Tensor]:
    """VICReg Variance + Covariance regularization (Bardes et al.) preventing dimensional collapse."""
    zf = z.float()
    B, D = zf.shape
    std = torch.sqrt(zf.var(dim=0, unbiased=False) + eps)
    var_loss = F.relu(1.0 - std).mean()
    zc = zf - zf.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(B - 1, 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = (off_diag.pow(2).sum()) / float(D)
    return var_loss, cov_loss


def concept_encoder_loss(
    za_unit: torch.Tensor,
    zb_unit: torch.Tensor,
    za_raw: torch.Tensor,
    zb_raw: torch.Tensor,
    tau: float = 0.10,
    var_weight: float = 0.10,
    cov_weight: float = 0.04,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Symmetric InfoNCE across equivalent views + VICReg anti-collapse on pre-normalized vectors."""
    logits = (za_unit.float() @ zb_unit.float().T) / max(tau, 1e-3)
    labels = torch.arange(za_unit.size(0), device=logits.device)
    nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
    va, ca = vicreg_regularization(za_raw)
    vb, cb = vicreg_regularization(zb_raw)
    var_l = 0.5 * (va + vb)
    cov_l = 0.5 * (ca + cb)
    total = nce + var_weight * var_l + cov_weight * cov_l
    with torch.no_grad():
        pos_cos = float((za_unit.float() * zb_unit.float()).sum(dim=-1).mean().item())
        top1 = float((logits.argmax(dim=-1) == labels).float().mean().item())
    return total, dict(
        nce=float(nce.item()),
        var=float(var_l.item()),
        cov=float(cov_l.item()),
        pos_cos=pos_cos,
        batch_top1=top1,
    )


# ---------------------------------------------------------------------------
# 1. ConceptEncoder (E_theta): Text/Formula -> Single Continuous Concept Vector
# ---------------------------------------------------------------------------

class ConceptEncoder(nn.Module):
    """Compresses an entire Italian sentence or formal expression into ONE concept vector c in R^D."""

    def __init__(self, cfg: ConceptConfig):
        super().__init__()
        self.cfg = cfg
        W = cfg.width
        self.tok = nn.Embedding(cfg.vocab_size, W)
        self.register_buffer("slopes", alibi_slopes(cfg.heads), persistent=False)
        self.blocks = nn.ModuleList([
            TransformerBlock(W, cfg.heads, cfg.dropout, use_rmsnorm=True, qk_norm=True)
            for _ in range(cfg.enc_layers)
        ])
        self.norm = RMSNorm(W)
        # Learned multi-aspect attention pooling over all valid (non-PAD) tokens
        self.pool_score = nn.Linear(W, 1)
        self.proj = nn.Sequential(
            nn.Linear(W, W),
            nn.SiLU(),
            nn.Linear(W, cfg.concept_dim),
        )

    def forward(self, x: torch.Tensor, return_raw: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        B, T = x.shape
        pad_mask = x == PAD
        # Full bidirectional attention over the entire sentence/proposition!
        lengths = torch.full((B,), T, dtype=torch.long, device=x.device)
        bias = build_attention_bias(B, T, self.cfg.heads, x.device, lengths, self.slopes, pad_mask=pad_mask)
        h = self.tok(x)
        for blk in self.blocks:
            h = blk(h, bias)
        h = self.norm(h)
        scores = self.pool_score(h.float()).squeeze(-1)  # (B, T)
        scores = scores.masked_fill(pad_mask, -1e9)
        attn_w = F.softmax(scores, dim=-1).unsqueeze(-1)  # (B, T, 1)
        pooled = (h.float() * attn_w).sum(dim=1)          # (B, W)
        c_raw = self.proj(pooled)                         # (B, D)
        c_unit = F.normalize(c_raw, dim=-1)
        if return_raw:
            return c_unit, c_raw
        return c_unit


# ---------------------------------------------------------------------------
# 2. DifferentiableSlotMemory: Strictly Causal Conceptual RAM (16 Slots)
# ---------------------------------------------------------------------------

class DifferentiableSlotMemory(nn.Module):
    """Strictly causal 16-slot Conceptual RAM for binding entities, locations, and hypotheses across steps."""

    def __init__(self, width: int, n_slots: int = 16):
        super().__init__()
        self.width = width
        self.n_slots = n_slots
        self.init_slots = nn.Parameter(torch.randn(1, n_slots, width) * (1.0 / math.sqrt(width)))
        self.norm_s = RMSNorm(width)
        self.norm_x = RMSNorm(width)
        self.write_q = nn.Linear(width, width, bias=False)
        self.write_k = nn.Linear(width, width, bias=False)
        self.write_v = nn.Linear(width, width, bias=False)
        self.write_gate = nn.Linear(width * 2, width)
        self.slot_gru = nn.GRUCell(width, width)
        self.read_q = nn.Linear(width, width, bias=False)
        self.read_k = nn.Linear(width, width, bias=False)
        self.read_v = nn.Linear(width, width, bias=False)
        self.out_proj = nn.Linear(width, width)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Causal slot update & readout across concept sequence h of shape (B, L, W).
        Position t ONLY reads/writes concepts <= t (zero future-concept leakage!).
        """
        B, L, W = h.shape
        with torch.autocast("cuda", enabled=False):
            slots = self.init_slots.expand(B, self.n_slots, W).float()
            scale = 1.0 / math.sqrt(W)
            outs: list[torch.Tensor] = []

            for t in range(L):
                ht = self.norm_x(h[:, t].float())                # (B, W)
                sn = self.norm_s(slots)                          # (B, S, W)
                # 1. Competitive slot write: which slots attend to incoming concept ht?
                wq = self.write_q(sn)                            # (B, S, W)
                wk = self.write_k(ht).unsqueeze(1)               # (B, 1, W)
                wv = self.write_v(ht).unsqueeze(1)               # (B, 1, W)
                w_logits = (wq * wk).sum(dim=-1) * scale         # (B, S)
                w_attn = F.softmax(w_logits, dim=-1).unsqueeze(-1)  # (B, S, 1)
                upd = w_attn * wv                                # (B, S, W)
                gate = torch.sigmoid(self.write_gate(torch.cat((sn, upd), dim=-1)))
                gru_out = self.slot_gru(
                    upd.reshape(B * self.n_slots, W),
                    slots.reshape(B * self.n_slots, W),
                ).view(B, self.n_slots, W)
                slots = slots + gate * (gru_out - slots)

                # 2. Concept readout from updated conceptual RAM
                sn2 = self.norm_s(slots)
                rq = self.read_q(ht).unsqueeze(1)                # (B, 1, W)
                rk = self.read_k(sn2)                            # (B, S, W)
                rv = self.read_v(sn2)                            # (B, S, W)
                r_attn = F.softmax(torch.bmm(rq, rk.transpose(1, 2)) * scale, dim=-1)  # (B, 1, S)
                read = torch.bmm(r_attn, rv).squeeze(1)          # (B, W)
                outs.append(self.out_proj(read))

            return torch.stack(outs, dim=1).to(h.dtype)


# ---------------------------------------------------------------------------
# 3. Conditional Rectified Flow-Matching Head (Continuous Next-Concept Generator)
# ---------------------------------------------------------------------------

class _AdaLNBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.ada = nn.Linear(dim, 3 * dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.ada(F.silu(cond)).chunk(3, dim=-1)
        h = self.norm(x) * (1.0 + scale) + shift
        h = self.fc2(F.silu(self.fc1(h)))
        return x + gate * h


class ConceptFlowHead(nn.Module):
    """Conditional Rectified Flow velocity predictor v_theta(x_t, t, h_ctx) -> R^D (sharp concepts, no MSE blur!)."""

    def __init__(self, concept_dim: int, cond_dim: int, n_blocks: int = 3):
        super().__init__()
        self.concept_dim = concept_dim
        self.time_mlp = nn.Sequential(
            nn.Linear(64, concept_dim),
            nn.SiLU(),
            nn.Linear(concept_dim, concept_dim),
        )
        self.cond_proj = nn.Linear(cond_dim, concept_dim)
        self.x_in = nn.Linear(concept_dim, concept_dim)
        self.blocks = nn.ModuleList([_AdaLNBlock(concept_dim) for _ in range(n_blocks)])
        self.out_norm = RMSNorm(concept_dim)
        self.v_out = nn.Linear(concept_dim, concept_dim)

    @staticmethod
    def _sin_time_emb(t: torch.Tensor, dim: int = 64) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t.float().unsqueeze(-1) * freqs
        return torch.cat((torch.sin(args), torch.cos(args)), dim=-1)

    def velocity(self, x_t: torch.Tensor, t: torch.Tensor, h_ctx: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_mlp(self._sin_time_emb(t, 64))
        cond = self.cond_proj(h_ctx.float()) + t_emb
        h = self.x_in(x_t.float())
        for blk in self.blocks:
            h = blk(h, cond)
        return self.v_out(self.out_norm(h))

    def flow_loss(self, h_ctx: torch.Tensor, c_target: torch.Tensor,
                  valid_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, dict[str, float]]:
        """Rectified Flow MSE + 1-step denoised cosine alignment strictly on valid concept transitions."""
        c_tgt = F.normalize(c_target.float(), dim=-1)
        shape = c_tgt.shape[:-1]
        t = torch.rand(shape, device=c_tgt.device, dtype=torch.float32)
        eps = torch.randn_like(c_tgt)
        t_ex = t.unsqueeze(-1)
        x_t = (1.0 - t_ex) * eps + t_ex * c_tgt
        target_v = c_tgt - eps

        pred_v = self.velocity(x_t, t, h_ctx)
        mse_per = (pred_v - target_v).pow(2).mean(dim=-1)
        c1_hat = F.normalize(x_t + (1.0 - t_ex) * pred_v, dim=-1)
        cos_per = (c1_hat * c_tgt).sum(dim=-1)
        cos_loss_per = 1.0 - cos_per

        if valid_mask is not None:
            w = valid_mask.float()
            denom = w.sum().clamp_min(1.0)
            mse_l = (mse_per * w).sum() / denom
            cos_l = (cos_loss_per * w).sum() / denom
            mean_cos = float(((cos_per.detach() * w).sum() / denom).item())
        else:
            mse_l = mse_per.mean()
            cos_l = cos_loss_per.mean()
            mean_cos = float(cos_per.detach().mean().item())

        total = mse_l + 0.35 * cos_l
        return total, dict(flow_mse=float(mse_l.item()), cos_loss=float(cos_l.item()), c1_cos=mean_cos)

    @torch.no_grad()
    def sample(self, h_ctx: torch.Tensor, n_steps: int = 8, deterministic: bool = True,
               seed: int = 1234) -> torch.Tensor:
        """Integrate learned Rectified Flow ODE from true in-distribution x_0 ~ N(0, I) -> sharp concept in R^D."""
        shape = h_ctx.shape[:-1] + (self.concept_dim,)
        if deterministic:
            g = torch.Generator(device="cpu").manual_seed(seed)
            x = torch.randn(shape, generator=g, dtype=torch.float32).to(h_ctx.device)
        else:
            x = torch.randn(shape, device=h_ctx.device, dtype=torch.float32)
        dt = 1.0 / float(max(n_steps, 1))
        for i in range(n_steps):
            t_cur = torch.full(h_ctx.shape[:-1], i * dt, device=h_ctx.device, dtype=torch.float32)
            v1 = self.velocity(x, t_cur, h_ctx)
            # Midpoint (RK2) integration for sharper concept trajectories in just 8 steps!
            x_mid = x + 0.5 * dt * v1
            t_mid = torch.full(h_ctx.shape[:-1], (i + 0.5) * dt, device=h_ctx.device, dtype=torch.float32)
            v2 = self.velocity(x_mid, t_mid, h_ctx)
            x = x + dt * v2
        return F.normalize(x, dim=-1)


# ---------------------------------------------------------------------------
# 4. PredictiveConceptCore (W_theta): 100% Token-Free Concept World Model!
# ---------------------------------------------------------------------------

class PredictiveConceptCore(nn.Module):
    """Pure concept-space reasoning core: ZERO vocabulary, ZERO token embeddings, ZERO next-token loss!"""

    def __init__(self, cfg: ConceptConfig):
        super().__init__()
        self.cfg = cfg
        W = cfg.width
        self.in_proj = nn.Linear(cfg.concept_dim, W)
        self.register_buffer("slopes", alibi_slopes(cfg.heads), persistent=False)
        self.blocks = nn.ModuleList([
            TransformerBlock(
                W, cfg.heads, cfg.dropout, use_rmsnorm=True, qk_norm=True,
                moe_experts=cfg.core_moe_experts, moe_top_k=cfg.core_moe_top_k,
                moe_expert_dim=cfg.core_moe_dim,
            )
            for _ in range(cfg.core_layers)
        ])
        self.slot_memory = DifferentiableSlotMemory(W, n_slots=cfg.n_memory_slots)
        self.cycle_emb = nn.Embedding(8, W)
        self.core_alpha = nn.Parameter(torch.full((W,), 0.15))
        self.norm = RMSNorm(W)
        # Direct JEPA Latent Predictor (sharp deterministic c_hat trained with Cosine + Concept InfoNCE!)
        self.direct_head = nn.Sequential(
            nn.Linear(W, W * 2),
            nn.SiLU(),
            nn.Linear(W * 2, cfg.concept_dim),
        )
        self.flow_head = ConceptFlowHead(cfg.concept_dim, W, n_blocks=3)
        # Internal Verify Head: scores coherence of (context, candidate_next_concept) for adaptive test-time loops!
        self.verify_head = nn.Sequential(
            nn.Linear(W + cfg.concept_dim, W),
            nn.SiLU(),
            nn.Linear(W, 1),
        )
        self._last_moe_loss: torch.Tensor | None = None

    def clear_aux_cache(self) -> None:
        self._last_moe_loss = None
        for blk in self.blocks:
            if getattr(blk, "moe", None) is not None:
                blk.moe.last_aux_loss = None

    def encode_context(self, c_seq: torch.Tensor, n_cycles: int | None = None,
                       pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Process continuous concept sequence c_seq (B, L, D) strictly causally -> context h_ctx (B, L, W)."""
        B, L, _ = c_seq.shape
        bias = build_attention_bias(B, L, self.cfg.heads, c_seq.device, None, self.slopes, pad_mask=pad_mask)
        h_anchor = self.in_proj(c_seq)
        h = h_anchor
        loops = max(1, min(n_cycles if n_cycles is not None else self.cfg.core_loops, 8))
        mid_idx = max(0, len(self.blocks) // 2 - 1)
        moe_losses: list[torch.Tensor] = []

        for r in range(loops):
            if r > 0:
                h = h + torch.tanh(self.core_alpha).to(h.dtype) * h_anchor
            h = h + self.cycle_emb.weight[r].to(h.dtype)
            for idx, blk in enumerate(self.blocks):
                h = blk(h, bias)
                if getattr(blk, "moe", None) is not None and blk.moe.last_aux_loss is not None:
                    moe_losses.append(blk.moe.last_aux_loss)
                if idx == mid_idx:
                    h = h + self.slot_memory(h)

        self._last_moe_loss = (
            torch.stack(moe_losses).mean() if (moe_losses and torch.is_grad_enabled()) else None
        )
        return self.norm(h)

    def verify_score(self, h_ctx: torch.Tensor, c_cand: torch.Tensor) -> torch.Tensor:
        """Return verification logit for `(h_ctx, c_cand)` (higher = more coherent next concept)."""
        return self.verify_head(torch.cat((h_ctx.float(), c_cand.float()), dim=-1)).squeeze(-1)

    def forward_loss(
        self,
        c_seq: torch.Tensor,
        valid_lens: torch.Tensor,
        n_cycles: int | None = None,
        moe_weight: float = 0.01,
        verify_weight: float = 0.15,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Pure Next-Concept Prediction training loss (Rectified Flow + Contrastive Verify Head + MoE balance).
        Predicts c_seq[:, t+1] from c_seq[:, :t+1] for all valid transitions (ZERO tokens involved!).
        """
        B, L, D = c_seq.shape
        assert L >= 2, "Concept chain needs at least 2 steps"
        c_in = c_seq[:, :-1]      # (B, L-1, D)
        c_tgt = c_seq[:, 1:]      # (B, L-1, D)
        pos = torch.arange(L - 1, device=c_seq.device)[None, :]
        valid_mask = pos < (valid_lens[:, None] - 1)
        pad_in = pos >= (valid_lens[:, None] - 1)

        h_ctx = self.encode_context(c_in, n_cycles=n_cycles, pad_mask=pad_in)
        fl_loss, metrics = self.flow_head.flow_loss(h_ctx, c_tgt, valid_mask=valid_mask)

        # Direct JEPA Latent Predictor loss: Cosine + Concept-Space InfoNCE on valid transitions (ZERO tokens!)
        c_dir = F.normalize(self.direct_head(h_ctx.float()), dim=-1)
        c_tgt_u = F.normalize(c_tgt.float(), dim=-1)
        w = valid_mask.float()
        dir_cos_per = (c_dir * c_tgt_u).sum(dim=-1)
        dir_cos_loss = ((1.0 - dir_cos_per) * w).sum() / w.sum().clamp_min(1.0)
        # Concept-space InfoNCE across all valid transitions in batch (sharp discriminative targets, no blur!)
        flat_mask = valid_mask.reshape(-1)
        pred_v = c_dir.reshape(-1, D)[flat_mask]
        tgt_v = c_tgt_u.reshape(-1, D)[flat_mask]
        if pred_v.size(0) >= 2:
            # Cap InfoNCE matrix size cleanly if huge
            if pred_v.size(0) > 256:
                pred_v, tgt_v = pred_v[:256], tgt_v[:256]
            c_logits = (pred_v @ tgt_v.T) / 0.08
            c_nce = F.cross_entropy(c_logits, torch.arange(pred_v.size(0), device=c_logits.device))
        else:
            c_nce = torch.zeros((), device=c_seq.device)
        metrics["dir_cos"] = float(((dir_cos_per.detach() * w).sum() / w.sum().clamp_min(1.0)).item())
        metrics["c_nce"] = float(c_nce.item())

        # Verify Head contrastive loss: true next concept vs shifted hard-negative concept in batch!
        neg_tgt = torch.roll(c_tgt_u, shifts=1, dims=0)
        pos_logit = self.verify_score(h_ctx.detach(), c_tgt_u)
        neg_logit = self.verify_score(h_ctx.detach(), neg_tgt)
        v_pos = F.binary_cross_entropy_with_logits(pos_logit, torch.ones_like(pos_logit), reduction="none")
        v_neg = F.binary_cross_entropy_with_logits(neg_logit, torch.zeros_like(neg_logit), reduction="none")
        ver_l = (0.5 * (v_pos + v_neg) * w).sum() / w.sum().clamp_min(1.0)
        with torch.no_grad():
            ver_acc = (0.5 * ((pos_logit > 0).float() + (neg_logit < 0).float()) * w).sum() / w.sum().clamp_min(1.0)
            metrics["verify_acc"] = float(ver_acc.item())

        total = 0.5 * fl_loss + dir_cos_loss + 0.25 * c_nce + verify_weight * ver_l
        if self._last_moe_loss is not None:
            total = total + moe_weight * self._last_moe_loss
            metrics["moe_loss"] = float(self._last_moe_loss.item())
        self.clear_aux_cache()
        return total, metrics

    @torch.no_grad()
    def predict_next_concept(
        self,
        c_seq: torch.Tensor,
        n_flow_steps: int = 8,
        min_cycles: int | None = None,
        max_cycles: int = 4,
        verify_threshold: float = 0.70,
        deterministic: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Predict next concept vector c_{L+1} purely in concept space, choosing best of Direct JEPA vs Flow ODE via verify_head."""
        c_min = min_cycles if min_cycles is not None else self.cfg.core_loops
        best_c = None
        best_conf = None
        used_cycles = c_min
        for k in range(c_min, max(c_min, max_cycles) + 1):
            h_ctx = self.encode_context(c_seq, n_cycles=k)
            h_last = h_ctx[:, -1]  # (B, W)
            c_dir = F.normalize(self.direct_head(h_last.float()), dim=-1)
            c_flw = self.flow_head.sample(h_last, n_steps=n_flow_steps, deterministic=deterministic)
            conf_dir = torch.sigmoid(self.verify_score(h_last, c_dir))
            conf_flw = torch.sigmoid(self.verify_score(h_last, c_flw))
            pick_flw = (conf_flw > conf_dir).unsqueeze(-1)
            c_hat = torch.where(pick_flw, c_flw, c_dir)
            conf = torch.maximum(conf_dir, conf_flw)
            best_c, best_conf, used_cycles = c_hat, conf, k
            if float(conf.mean().item()) >= verify_threshold:
                break
        return best_c, best_conf, used_cycles  # type: ignore[return-value]

    @torch.no_grad()
    def think_concepts(
        self,
        c_seq: torch.Tensor,
        n_thought_steps: int = 2,
        n_flow_steps: int = 8,
        deterministic: bool = True,
    ) -> list[torch.Tensor]:
        """Multi-step pure-latent thinking rollout: generates `n_thought_steps` concepts without emitting any token!"""
        cur = c_seq
        generated: list[torch.Tensor] = []
        for _ in range(n_thought_steps):
            c_next, _, _ = self.predict_next_concept(cur, n_flow_steps=n_flow_steps, deterministic=deterministic)
            generated.append(c_next)
            cur = torch.cat((cur, c_next.unsqueeze(1)), dim=1)
        return generated


# ---------------------------------------------------------------------------
# 5. ConceptDecoder (D_theta): Lightweight Outer "Mouth" (Concept -> Text)
# ---------------------------------------------------------------------------

class ConceptDecoder(nn.Module):
    """Verbalizes a single finished concept vector c in R^D into Italian or symbolic text (exact KV-cache)."""

    def __init__(self, cfg: ConceptConfig):
        super().__init__()
        self.cfg = cfg
        W = cfg.width
        self.tok = nn.Embedding(cfg.vocab_size, W)
        self.concept_prefix = nn.Linear(cfg.concept_dim, W)
        self.concept_cond = nn.Linear(cfg.concept_dim, W)
        self.register_buffer("slopes", alibi_slopes(cfg.heads), persistent=False)
        self.blocks = nn.ModuleList([
            TransformerBlock(W, cfg.heads, cfg.dropout, use_rmsnorm=True, qk_norm=True)
            for _ in range(cfg.dec_layers)
        ])
        self.norm = RMSNorm(W)
        self.head = nn.Linear(W, cfg.vocab_size, bias=False)

    def forward(self, c: torch.Tensor, x_tok: torch.Tensor) -> torch.Tensor:
        """Teacher-forced forward: prepends concept vector c as pos 0, returns logits for x_tok (B, T, V)."""
        B, T = x_tok.shape
        c_tok = self.concept_prefix(c.float()).unsqueeze(1)          # (B, 1, W)
        c_bias = self.concept_cond(c.float()).unsqueeze(1)           # (B, 1, W)
        h_tok = self.tok(x_tok) + c_bias.to(self.tok.weight.dtype)
        h = torch.cat((c_tok.to(h_tok.dtype), h_tok), dim=1)         # (B, 1+T, W)
        pad_mask = torch.cat((torch.zeros((B, 1), dtype=torch.bool, device=x_tok.device), x_tok == PAD), dim=1)
        bias = build_attention_bias(B, T + 1, self.cfg.heads, x_tok.device, None, self.slopes, pad_mask=pad_mask)
        for blk in self.blocks:
            h = blk(h, bias)
        # Position 0 (concept token) predicts token 0, ..., position T-1 predicts token T-1 (or standard shift on 1..T)
        # Return logits at positions [1 .. T] aligned with standard next-token shift on x_tok (where x_tok[:,0]=BOS_TXT)
        return self.head(self.norm(h[:, 1:]))

    @torch.no_grad()
    def generate_from_concept(self, c: torch.Tensor, max_new: int = 64, use_cache: bool = True) -> list[list[int]]:
        """Greedy verbalization of batch of concept vectors c (B, D) with optional bit-exact KV-cache."""
        was_training = self.training
        self.eval()
        B = c.size(0)
        dev = c.device
        if not use_cache:
            seq = torch.full((B, 1), BOS_TXT, dtype=torch.long, device=dev)
            done = [False] * B
            out: list[list[int]] = [[] for _ in range(B)]
            for _ in range(max_new):
                logits = self.forward(c, seq)[:, -1]
                nxt = logits.argmax(dim=-1)
                seq = torch.cat((seq, nxt.unsqueeze(1)), dim=1)
                for i in range(B):
                    if not done[i]:
                        tid = int(nxt[i].item())
                        out[i].append(tid)
                        if tid == END:
                            done[i] = True
                if all(done):
                    break
            self.train(was_training)
            return out

        # Exact KV-cache decode: prefill [concept_tok, BOS_TXT] then step token-by-token!
        c_tok = self.concept_prefix(c.float()).unsqueeze(1)
        c_bias = self.concept_cond(c.float()).unsqueeze(1)
        bos = torch.full((B, 1), BOS_TXT, dtype=torch.long, device=dev)
        h0 = torch.cat((c_tok, self.tok(bos).float() + c_bias), dim=1).to(self.tok.weight.dtype)
        bias0 = build_attention_bias(B, 2, self.cfg.heads, dev, None, self.slopes)
        caches: list[dict[str, torch.Tensor]] = []
        h = h0
        for blk in self.blocks:
            h, bc = blk.forward_prefill(h, bias0, max_len=2 + max_new)
            caches.append(bc)
        logits = self.head(self.norm(h[:, -1]))
        done = [False] * B
        out = [[] for _ in range(B)]
        for _ in range(max_new):
            nxt = logits.argmax(dim=-1)
            for i in range(B):
                if not done[i]:
                    tid = int(nxt[i].item())
                    out[i].append(tid)
                    if tid == END:
                        done[i] = True
            if all(done):
                break
            hx = (self.tok(nxt.unsqueeze(1)).float() + c_bias).to(self.tok.weight.dtype)
            for blk, bc in zip(self.blocks, caches):
                hx = blk.forward_step(hx, bc, self.slopes)
            logits = self.head(self.norm(hx[:, -1]))
        self.train(was_training)
        return out


# ---------------------------------------------------------------------------
# 6. DensePointerBridge (Lesson from v8: 100% DENSE Shift-Pointers, ZERO MoE!)
# ---------------------------------------------------------------------------

class DensePointerBridge(nn.Module):
    """Strictly dense (zero MoE) Shift-Attention precision bridge for arbitrary-length digit computations."""

    def __init__(self, cfg: ConceptConfig):
        super().__init__()
        self.cfg = cfg
        W = cfg.width
        self.concept_gate = nn.Linear(cfg.concept_dim, W)
        self.register_buffer("slopes", alibi_slopes(cfg.heads), persistent=False)
        self.blocks = nn.ModuleList([
            ShiftTransformerBlock(
                W, cfg.heads, cfg.dropout,
                closed_loop=True, gated_reset=True, dual_bookmark=True,
                use_rmsnorm=True, qk_norm=True, logit_cap=30.0,
                moe_experts=0,  # STRICTLY DENSE: preserves 20-digit OOD pointer stability!
            ) if i % 2 == 0
            else TransformerBlock(W, cfg.heads, cfg.dropout, use_rmsnorm=True, qk_norm=True, moe_experts=0)
            for i in range(max(2, cfg.pointer_layers))
        ])
        self.norm = RMSNorm(W)

    def forward(self, h: torch.Tensor, prefix_lens: torch.Tensor, concept_cond: torch.Tensor | None = None) -> torch.Tensor:
        B, T, _ = h.shape
        if concept_cond is not None:
            h = h + self.concept_gate(concept_cond.float()).unsqueeze(1).to(h.dtype)
        shift_bias = build_attention_bias(B, T, self.cfg.heads, h.device, prefix_lens, None)
        alibi_bias = build_attention_bias(B, T, self.cfg.heads, h.device, prefix_lens, self.slopes)
        for blk in self.blocks:
            h = blk(h, shift_bias, prefix_lens=prefix_lens) if isinstance(blk, ShiftTransformerBlock) else blk(h, alibi_bias)
        return self.norm(h)


# ---------------------------------------------------------------------------
# 7. Full Dual-Stream ConceptWorldModel v9 Wrapper
# ---------------------------------------------------------------------------

class ConceptWorldModel(nn.Module):
    """Unified NeuroSleep v9 container bundling E_theta, W_theta (zero-token brain), D_theta, and DensePointerBridge."""

    def __init__(self, cfg: ConceptConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = ConceptEncoder(cfg)
        self.core = PredictiveConceptCore(cfg)
        self.decoder = ConceptDecoder(cfg)
        self.pointer_bridge = DensePointerBridge(cfg)

    def param_breakdown(self) -> dict[str, int]:
        return dict(
            encoder=sum(p.numel() for p in self.encoder.parameters()),
            core=sum(p.numel() for p in self.core.parameters()),
            decoder=sum(p.numel() for p in self.decoder.parameters()),
            pointer_bridge=sum(p.numel() for p in self.pointer_bridge.parameters()),
            total=sum(p.numel() for p in self.parameters()),
        )
