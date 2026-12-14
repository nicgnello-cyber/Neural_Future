"""PyTorch autograd wrapper for the fused CUDA Shift-Bookmark recurrence kernel (_cuda_shift.dll).

Provides bit-exact forward and exact analytical backward matching the TorchScript reference
implementations `_shift_attention_recurrence_bookmark` (v4, n_bm=1) and
`_shift_attention_recurrence_dual_bookmark` (v5, n_bm=2), with automatic fallback to TorchScript
on CPU, T > 512, or when the compiled DLL is unavailable.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional

import torch

MAX_CUDA_SHIFT_T = 512
_DLL: Optional[ctypes.CDLL] = None
_DLL_LOAD_ATTEMPTED = False


def _load_dll() -> Optional[ctypes.CDLL]:
    global _DLL, _DLL_LOAD_ATTEMPTED
    if _DLL_LOAD_ATTEMPTED:
        return _DLL
    _DLL_LOAD_ATTEMPTED = True
    dll_path = Path(__file__).resolve().with_name("_cuda_shift.dll")
    if not dll_path.exists():
        return None
    # On Windows + Python 3.8+, ensure CUDA Toolkit bin directory is on DLL search path
    if os.name == "nt":
        for cand in (
            os.environ.get("CUDA_PATH", ""),
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8",
        ):
            if cand:
                bdir = Path(cand) / "bin"
                if bdir.is_dir():
                    try:
                        os.add_dll_directory(str(bdir))
                    except OSError:
                        pass
    try:
        lib = ctypes.CDLL(str(dll_path))
        vp = ctypes.c_void_p
        ci = ctypes.c_int
        lib.shift_bookmark_fwd_cuda.argtypes = [
            vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, vp
        ]
        lib.shift_bookmark_fwd_cuda.restype = ci
        lib.shift_bookmark_bwd_cuda.argtypes = [
            vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, vp
        ]
        lib.shift_bookmark_bwd_cuda.restype = ci
        _DLL = lib
    except OSError:
        _DLL = None
    return _DLL


def cuda_shift_available() -> bool:
    return torch.cuda.is_available() and _load_dll() is not None


class _ShiftBookmarkCUDAFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        beta: torch.Tensor,
        ctrl_h: torch.Tensor,
        v_ctrl: torch.Tensor,
        allowed: torch.Tensor,
        prefix_lens: torch.Tensor,
        n_bm: int,
    ) -> torch.Tensor:
        lib = _load_dll()
        assert lib is not None
        beta_c = beta.contiguous().float()
        ctrl_c = ctrl_h.contiguous().float()
        vctrl_c = v_ctrl.contiguous().float()
        allow_c = allowed.contiguous().float()
        pfx_c = prefix_lens.contiguous().to(dtype=torch.int64, device=beta.device)

        B, H, T, _ = beta_c.shape
        n_ops = 5 + n_bm
        read_dim = n_ops + 1
        dev = beta_c.device

        alphas = torch.empty((B, H, T, T), dtype=torch.float32, device=dev)
        m1_all = torch.empty((B, H, T, T), dtype=torch.float32, device=dev)
        m2_all = torch.empty((B, H, T, T), dtype=torch.float32, device=dev) if n_bm == 2 else torch.empty(0, dtype=torch.float32, device=dev)
        g_all = torch.empty((B, H, T, n_ops), dtype=torch.float32, device=dev)
        ctrl_all = torch.empty((B, H, T, read_dim), dtype=torch.float32, device=dev)
        sum_all = torch.empty((B, H, T), dtype=torch.float32, device=dev)

        stream_ptr = torch.cuda.current_stream(dev).cuda_stream
        err = lib.shift_bookmark_fwd_cuda(
            beta_c.data_ptr(), ctrl_c.data_ptr(), vctrl_c.data_ptr(),
            allow_c.data_ptr(), pfx_c.data_ptr(),
            alphas.data_ptr(), m1_all.data_ptr(), m2_all.data_ptr() if n_bm == 2 else 0,
            g_all.data_ptr(), ctrl_all.data_ptr(), sum_all.data_ptr(),
            B, H, T, n_bm, stream_ptr,
        )
        if err != 0:
            raise RuntimeError(f"shift_bookmark_fwd_cuda failed with CUDA error {err}")

        ctx.n_bm = n_bm
        ctx.save_for_backward(beta_c, ctrl_c, vctrl_c, allow_c, pfx_c, alphas, m1_all, m2_all, g_all, ctrl_all, sum_all)
        return alphas

    @staticmethod
    def backward(ctx, grad_alphas: torch.Tensor):
        lib = _load_dll()
        assert lib is not None
        beta_c, ctrl_c, vctrl_c, allow_c, pfx_c, alphas, m1_all, m2_all, g_all, ctrl_all, sum_all = ctx.saved_tensors
        n_bm = ctx.n_bm
        da_c = grad_alphas.contiguous().float()
        B, H, T, _ = beta_c.shape
        dev = beta_c.device

        d_beta = torch.empty_like(beta_c)
        d_ctrl_h = torch.empty_like(ctrl_c)
        d_v_ctrl = torch.empty_like(vctrl_c)

        stream_ptr = torch.cuda.current_stream(dev).cuda_stream
        err = lib.shift_bookmark_bwd_cuda(
            da_c.data_ptr(), beta_c.data_ptr(), ctrl_c.data_ptr(),
            vctrl_c.data_ptr(), allow_c.data_ptr(), pfx_c.data_ptr(),
            alphas.data_ptr(), m1_all.data_ptr(), m2_all.data_ptr() if n_bm == 2 else 0,
            g_all.data_ptr(), ctrl_all.data_ptr(), sum_all.data_ptr(),
            d_beta.data_ptr(), d_ctrl_h.data_ptr(), d_v_ctrl.data_ptr(),
            B, H, T, n_bm, stream_ptr,
        )
        if err != 0:
            raise RuntimeError(f"shift_bookmark_bwd_cuda failed with CUDA error {err}")

        return d_beta, d_ctrl_h, d_v_ctrl, None, None, None


def shift_bookmark_cuda(
    beta: torch.Tensor,
    ctrl_h: torch.Tensor,
    v_f: torch.Tensor,
    read_gate_w: torch.Tensor,
    allowed: torch.Tensor,
    prefix_lens: torch.Tensor,
    n_bm: int,
) -> Optional[torch.Tensor]:
    """Run fused CUDA Shift-Bookmark recurrence if available and T <= 512, else return None."""
    if (not beta.is_cuda) or beta.size(2) > MAX_CUDA_SHIFT_T or _load_dll() is None:
        return None
    v_ctrl = torch.matmul(v_f, read_gate_w)
    return _ShiftBookmarkCUDAFn.apply(beta, ctrl_h, v_ctrl, allowed, prefix_lens, n_bm)
