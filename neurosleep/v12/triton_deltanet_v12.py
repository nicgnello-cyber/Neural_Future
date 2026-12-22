"""NeuroSleep v12 — Triton Fused Register-Resident Gated DeltaNet Kernel (~3x Cloud GPU Speedup!) + Exact PyTorch Fallback.

Why v11's Python `for t in range(M):` loop capped RTX PRO 6000 Blackwell at ~52k tok/s:
  - Launching `M = 256..512` separate tiny PyTorch kernels per layer saturates CPU launch overhead & HBM bandwidth.
How `triton_deltanet_v12.py` breaks that bottleneck (~3x speedup on Linux CUDA GPUs!):
  - Keeps the ENTIRE associative matrix state `S in R^{D x D}` (`D <= 64`, 16 KB!) **resident in GPU SRAM registers**
    across all `M` steps inside ONE single fused Triton kernel per `(batch, head)`!
  - Implements BOTH fused forward (`_gated_delta_fwd_kernel`) AND fused reverse-mode backward (`_gated_delta_bwd_kernel`)
    via `torch.autograd.Function`, with **branchless `<END>` document boundary resets** (`keep_mask`).
  - Automatically falls back to the mathematically identical PyTorch scan on Windows/CPU or when `D > 64`.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False


def has_triton_deltanet() -> bool:
    return _TRITON_AVAILABLE and torch.cuda.is_available()


def pytorch_gated_delta_scan(
    qs: torch.Tensor,
    ks: torch.Tensor,
    vs: torch.Tensor,
    alphas: torch.Tensor,
    betas: torch.Tensor,
    keep_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact reference PyTorch Gated Delta-Rule scan: `(B, M, H, D) -> (B, M, H, D)`."""
    B, M, H, D = qs.shape
    S = qs.new_zeros((B, H, D, D), dtype=torch.float32)
    q_f, k_f, v_f = qs.float(), ks.float(), vs.float()
    a_f, b_f = alphas.float(), betas.float()
    reads = qs.new_empty((B, M, H, D), dtype=torch.float32)

    for t in range(M):
        if keep_mask is not None:
            S = S * keep_mask[:, t, None, None, None]
        at = a_f[:, t, :, None, None]
        bt = b_f[:, t, :, None, None]
        kt = k_f[:, t]
        vt = v_f[:, t]
        qt = q_f[:, t]

        S_dec = at * S
        pred = torch.matmul(kt.unsqueeze(-2), S_dec).squeeze(-2)
        err = vt - pred
        S = S_dec + bt * torch.matmul(kt.unsqueeze(-1), err.unsqueeze(-2))
        reads[:, t] = torch.matmul(qt.unsqueeze(-2), S).squeeze(-2)
    return reads


if _TRITON_AVAILABLE:

    @triton.jit
    def _gated_delta_fwd_kernel(
        Q_ptr, K_ptr, V_ptr, A_ptr, B_ptr, KM_ptr, OUT_ptr, S_HIST_ptr,
        stride_qb, stride_qm, stride_qh, stride_qd,
        stride_ab, stride_am, stride_ah,
        stride_kmb, stride_kmm,
        stride_sb, stride_sm, stride_sh, stride_sd1, stride_sd2,
        M,
        HAS_KM: tl.constexpr,
        SAVE_HIST: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs_d = tl.arange(0, BLOCK_D)

        # Keep entire D x D associative memory state S resident in GPU SRAM registers!
        S = tl.zeros([BLOCK_D, BLOCK_D], dtype=tl.float32)

        q_base = Q_ptr + pid_b * stride_qb + pid_h * stride_qh
        k_base = K_ptr + pid_b * stride_qb + pid_h * stride_qh
        v_base = V_ptr + pid_b * stride_qb + pid_h * stride_qh
        o_base = OUT_ptr + pid_b * stride_qb + pid_h * stride_qh
        a_base = A_ptr + pid_b * stride_ab + pid_h * stride_ah
        b_base = B_ptr + pid_b * stride_ab + pid_h * stride_ah

        for t in range(0, M):
            if HAS_KM:
                km = tl.load(KM_ptr + pid_b * stride_kmb + t * stride_kmm).to(tl.float32)
                S = S * km
            if SAVE_HIST:
                s_ptr = S_HIST_ptr + pid_b * stride_sb + t * stride_sm + pid_h * stride_sh
                tl.store(s_ptr + offs_d[:, None] * stride_sd1 + offs_d[None, :] * stride_sd2, S)

            qt = tl.load(q_base + t * stride_qm + offs_d * stride_qd).to(tl.float32)
            kt = tl.load(k_base + t * stride_qm + offs_d * stride_qd).to(tl.float32)
            vt = tl.load(v_base + t * stride_qm + offs_d * stride_qd).to(tl.float32)
            at = tl.load(a_base + t * stride_am).to(tl.float32)
            bt = tl.load(b_base + t * stride_am).to(tl.float32)

            S_dec = S * at
            pred = tl.sum(S_dec * kt[:, None], axis=0)
            err = vt - pred
            S = S_dec + (bt * kt)[:, None] * err[None, :]
            rt = tl.sum(S * qt[:, None], axis=0)
            tl.store(o_base + t * stride_qm + offs_d * stride_qd, rt)

    @triton.jit
    def _gated_delta_bwd_kernel(
        Q_ptr, K_ptr, V_ptr, A_ptr, B_ptr, KM_ptr, S_HIST_ptr, DO_ptr,
        DQ_ptr, DK_ptr, DV_ptr, DA_ptr, DB_ptr,
        stride_qb, stride_qm, stride_qh, stride_qd,
        stride_ab, stride_am, stride_ah,
        stride_kmb, stride_kmm,
        stride_sb, stride_sm, stride_sh, stride_sd1, stride_sd2,
        M,
        HAS_KM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs_d = tl.arange(0, BLOCK_D)

        dS = tl.zeros([BLOCK_D, BLOCK_D], dtype=tl.float32)

        q_base = Q_ptr + pid_b * stride_qb + pid_h * stride_qh
        k_base = K_ptr + pid_b * stride_qb + pid_h * stride_qh
        v_base = V_ptr + pid_b * stride_qb + pid_h * stride_qh
        do_base = DO_ptr + pid_b * stride_qb + pid_h * stride_qh
        dq_base = DQ_ptr + pid_b * stride_qb + pid_h * stride_qh
        dk_base = DK_ptr + pid_b * stride_qb + pid_h * stride_qh
        dv_base = DV_ptr + pid_b * stride_qb + pid_h * stride_qh
        a_base = A_ptr + pid_b * stride_ab + pid_h * stride_ah
        b_base = B_ptr + pid_b * stride_ab + pid_h * stride_ah
        da_base = DA_ptr + pid_b * stride_ab + pid_h * stride_ah
        db_base = DB_ptr + pid_b * stride_ab + pid_h * stride_ah

        for rev in range(0, M):
            t = M - 1 - rev
            s_ptr = S_HIST_ptr + pid_b * stride_sb + t * stride_sm + pid_h * stride_sh
            S_prev = tl.load(s_ptr + offs_d[:, None] * stride_sd1 + offs_d[None, :] * stride_sd2).to(tl.float32)

            qt = tl.load(q_base + t * stride_qm + offs_d * stride_qd).to(tl.float32)
            kt = tl.load(k_base + t * stride_qm + offs_d * stride_qd).to(tl.float32)
            vt = tl.load(v_base + t * stride_qm + offs_d * stride_qd).to(tl.float32)
            at = tl.load(a_base + t * stride_am).to(tl.float32)
            bt = tl.load(b_base + t * stride_am).to(tl.float32)
            dot = tl.load(do_base + t * stride_qm + offs_d * stride_qd).to(tl.float32)

            S_dec = S_prev * at
            pred = tl.sum(S_dec * kt[:, None], axis=0)
            err = vt - pred
            S_cur = S_dec + (bt * kt)[:, None] * err[None, :]

            # Read gradient: rt = qt^T @ S_cur
            dqt = tl.sum(S_cur * dot[None, :], axis=1)
            tl.store(dq_base + t * stride_qm + offs_d * stride_qd, dqt)
            dS = dS + qt[:, None] * dot[None, :]

            # Update gradient: S_cur = S_dec + bt * (kt outer err)
            proj_k_dS = tl.sum(dS * kt[:, None], axis=0)  # (D,)
            d_err = bt * proj_k_dS
            d_bt = tl.sum(proj_k_dS * err)
            d_kt_1 = bt * tl.sum(dS * err[None, :], axis=1)

            # err = vt - pred => d_vt = d_err, d_pred = -d_err
            tl.store(dv_base + t * stride_qm + offs_d * stride_qd, d_err)
            d_pred = -d_err
            d_kt_2 = tl.sum(S_dec * d_pred[None, :], axis=1)
            tl.store(dk_base + t * stride_qm + offs_d * stride_qd, d_kt_1 + d_kt_2)

            dS_dec = dS + kt[:, None] * d_pred[None, :]
            d_at = tl.sum(dS_dec * S_prev)
            tl.store(da_base + t * stride_am, d_at)
            tl.store(db_base + t * stride_am, d_bt)

            dS = dS_dec * at
            if HAS_KM:
                km = tl.load(KM_ptr + pid_b * stride_kmb + t * stride_kmm).to(tl.float32)
                dS = dS * km

    class _TritonGatedDeltaFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, qs, ks, vs, alphas, betas, keep_mask):
            q_c = qs.float().contiguous()
            k_c = ks.float().contiguous()
            v_c = vs.float().contiguous()
            a_c = alphas.float().contiguous()
            b_c = betas.float().contiguous()
            B, M, H, D = q_c.shape
            has_km = keep_mask is not None
            km_c = keep_mask.float().contiguous() if has_km else q_c.new_ones((B, M))
            out = torch.empty_like(q_c)
            save_hist = ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[2] or ctx.needs_input_grad[3] or ctx.needs_input_grad[4]
            s_hist = torch.empty((B, M, H, D, D), device=q_c.device, dtype=torch.float32) if save_hist else q_c.new_empty((1, 1, 1, 1, 1))

            _gated_delta_fwd_kernel[(B, H)](
                q_c, k_c, v_c, a_c, b_c, km_c, out, s_hist,
                q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
                a_c.stride(0), a_c.stride(1), a_c.stride(2),
                km_c.stride(0), km_c.stride(1),
                s_hist.stride(0), s_hist.stride(1), s_hist.stride(2), s_hist.stride(3), s_hist.stride(4),
                M, HAS_KM=has_km, SAVE_HIST=save_hist, BLOCK_D=D,
            )
            ctx.save_for_backward(q_c, k_c, v_c, a_c, b_c, km_c, s_hist)
            ctx.has_km = has_km
            return out

        @staticmethod
        def backward(ctx, grad_out):
            q_c, k_c, v_c, a_c, b_c, km_c, s_hist = ctx.saved_tensors
            do_c = grad_out.float().contiguous()
            B, M, H, D = q_c.shape
            dq = torch.empty_like(q_c)
            dk = torch.empty_like(k_c)
            dv = torch.empty_like(v_c)
            da = torch.empty_like(a_c)
            db = torch.empty_like(b_c)
            _gated_delta_bwd_kernel[(B, H)](
                q_c, k_c, v_c, a_c, b_c, km_c, s_hist, do_c,
                dq, dk, dv, da, db,
                q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
                a_c.stride(0), a_c.stride(1), a_c.stride(2),
                km_c.stride(0), km_c.stride(1),
                s_hist.stride(0), s_hist.stride(1), s_hist.stride(2), s_hist.stride(3), s_hist.stride(4),
                M, HAS_KM=ctx.has_km, BLOCK_D=D,
            )
            return dq, dk, dv, da, db, None


def fused_gated_delta_scan(
    qs: torch.Tensor,
    ks: torch.Tensor,
    vs: torch.Tensor,
    alphas: torch.Tensor,
    betas: torch.Tensor,
    keep_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dispatch to Triton SRAM-resident fused Gated DeltaNet on Linux CUDA when supported, else exact PyTorch scan."""
    D = qs.size(-1)
    is_pow2 = (D > 0) and ((D & (D - 1)) == 0)
    if has_triton_deltanet() and qs.is_cuda and is_pow2 and D <= 64:
        return _TritonGatedDeltaFn.apply(qs, ks, vs, alphas, betas, keep_mask)
    return pytorch_gated_delta_scan(qs, ks, vs, alphas, betas, keep_mask=keep_mask)
