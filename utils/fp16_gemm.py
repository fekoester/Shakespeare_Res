"""
Fast fp16 linear layers for the AMD RX 5700 (gfx1010): --precision fp16.

gfx1010 has no dot2 instruction, so PyTorch's fp16 GEMMs (fp16 inputs, fp32 accumulation) run no faster than
fp32. rocBLAS's pure-fp16 GEMM (rocblas_hgemm, packed v_pk_fma_f16) reaches ~15 TFLOPS, about 2x fp32, but
accumulates in fp16. Used here for every F.linear under fp16 autocast:

    forward       y  = x  @ W^T    fp16 accumulation over in_features
    input grad    gx = gy @ W      fp16 accumulation over out_features
    weight grad   gW = gy^T @ x    fp16 accumulation inside chunks of 256 tokens, chunks summed in fp32

Measured against float64: 0.2-0.9 % relative error on y, gx and gW (about bf16 level). Training is about 1.3x
faster than tuned fp32, but over a long run (GPT on TinyStories, 1500 steps) the loss ended 0.09-0.13 nats above
fp32; smaller chunks and a larger loss scale did not close the gap. Needs the tuned rocBLAS kernels (utils/gpu.py), which include
the pure-fp16 kernels; with the stock library rocblas_hgemm falls back to slow generic kernels.
"""

from __future__ import annotations

import ctypes
import glob
import os

import numpy as np
import torch
import torch.nn.functional as F

__all__ = ["available", "hgemm", "HLinearFn", "enable"]

KC = 256  # tokens per fp16-accumulated chunk of the weight gradient
_N, _T = 111, 112  # rocblas_operation_none / rocblas_operation_transpose
_lib = None
_handle = ctypes.c_void_p()
_one = ctypes.c_uint16(int(np.float16(1.0).view(np.uint16)))
_zero = ctypes.c_uint16(0)
_orig_linear = F.linear


def _load():
    global _lib
    if _lib is not None:
        return _lib
    if not torch.version.hip:
        raise RuntimeError("fp16 GEMMs via rocBLAS need a ROCm build of PyTorch")
    root = os.path.join(os.path.dirname(torch.__file__), "..", "_rocm_sdk_libraries", "lib")
    cands = glob.glob(os.path.join(root, "librocblas.so*")) or ["librocblas.so"]
    lib = ctypes.CDLL(cands[0])
    p, i, i64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
    lib.rocblas_hgemm.argtypes = [p, i, i, i, i, i, p, p, i, p, i, p, p, i]
    lib.rocblas_hgemm_strided_batched.argtypes = [p, i, i, i, i, i, p, p, i, i64, p, i, i64, p, p, i, i64, i]
    lib.rocblas_set_stream.argtypes = [p, p]
    if lib.rocblas_create_handle(ctypes.byref(_handle)) != 0:
        raise RuntimeError("rocblas_create_handle failed")
    _lib = lib
    return lib


def available() -> bool:
    try:
        _load()
        return True
    except Exception:
        return False


def _layout(x):
    """(rocBLAS op, leading dimension) for a row-major matrix or a transposed view of one."""
    if x.stride(1) == 1 and x.stride(0) >= x.shape[1]:
        return _N, x.stride(0)
    if x.stride(0) == 1 and x.stride(1) >= x.shape[0]:
        return _T, x.stride(1)
    raise ValueError("hgemm needs a contiguous matrix or a transposed view of one")


def hgemm(a, b, kc: int = 0, out_dtype=torch.float16):
    """a @ b with fp16 accumulation. kc > 0 accumulates over K in chunks of kc and sums the chunks in fp32."""
    lib = _load()
    M, K = a.shape
    N = b.shape[1]
    lib.rocblas_set_stream(_handle, ctypes.c_void_p(torch.cuda.current_stream(a.device).cuda_stream))
    # row-major C = A B  <=>  column-major C^T = B^T A^T
    opa, lda = _layout(a)
    opb, ldb = _layout(b)
    if kc <= 0 or kc >= K or K % kc:
        c = torch.empty(M, N, device=a.device, dtype=torch.float16)
        st = lib.rocblas_hgemm(_handle, opb, opa, N, M, K, ctypes.byref(_one), b.data_ptr(), ldb, a.data_ptr(), lda,
                               ctypes.byref(_zero), c.data_ptr(), N)
        if st != 0:
            raise RuntimeError(f"rocblas_hgemm failed ({st})")
        return c if out_dtype == torch.float16 else c.to(out_dtype)
    nb = K // kc
    parts = torch.empty(nb, M, N, device=a.device, dtype=torch.float16)
    sa = kc * (1 if opa == _N else lda)  # step along K in elements
    sb = kc * (ldb if opb == _N else 1)
    st = lib.rocblas_hgemm_strided_batched(_handle, opb, opa, N, M, kc, ctypes.byref(_one), b.data_ptr(), ldb, sb,
                                           a.data_ptr(), lda, sa, ctypes.byref(_zero), parts.data_ptr(), N, M * N, nb)
    if st != 0:
        raise RuntimeError(f"rocblas_hgemm_strided_batched failed ({st})")
    return parts.sum(0, dtype=torch.float32).to(out_dtype)


class HLinearFn(torch.autograd.Function):
    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda", cast_inputs=torch.float16)
    def forward(ctx, x, w, b):
        shape = x.shape
        x2 = x.reshape(-1, shape[-1])
        x2 = x2 if x2.is_contiguous() else x2.contiguous()
        w = w if w.is_contiguous() else w.contiguous()
        y = hgemm(x2, w.t())
        if b is not None:
            y += b
        ctx.save_for_backward(x2, w)
        ctx.has_bias, ctx.shape = b is not None, shape
        return y.view(*shape[:-1], w.shape[0])

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, gy):
        x2, w = ctx.saved_tensors
        g2 = gy.reshape(-1, gy.shape[-1])
        g2 = (g2 if g2.is_contiguous() else g2.contiguous()).half()
        gx = hgemm(g2, w).view(ctx.shape) if ctx.needs_input_grad[0] else None
        gw = hgemm(g2.t(), x2, KC) if ctx.needs_input_grad[1] else None
        gb = g2.sum(0, dtype=torch.float32) if ctx.has_bias and ctx.needs_input_grad[2] else None
        return gx, gw, gb


def _linear(x, weight, bias=None):
    if (x.is_cuda and x.dim() >= 2 and weight.dim() == 2 and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.float16):
        return HLinearFn.apply(x, weight, bias)
    return _orig_linear(x, weight, bias)


def enable():
    """Route F.linear (also used by nn.Linear and nn.MultiheadAttention) through HLinearFn whenever fp16
    autocast is active. Outside fp16 autocast nothing changes."""
    _load()
    F.linear = _linear
