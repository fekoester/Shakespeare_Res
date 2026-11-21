"""
GPU setup, mainly for the AMD RX 5700 (gfx1010) with AMD's TheRock PyTorch wheels.

On gfx1010 the rocBLAS shipped with those wheels has only generic fallback GEMM kernels. Three things make
training much faster there (measured 2026-11-21, GPT on TinyStories: +50-70 % tokens/s in fp32):

- tuned Tensile kernels (rocBLAS's navi21 kernels rebuilt for gfx1010), loaded through ROCBLAS_TENSILE_LIBPATH,
- PyTorch TunableOp, which picks the fastest rocBLAS kernel per GEMM shape and caches the choice in a CSV,
- fp32 instead of bf16 autocast: bf16 and PyTorch's fp16 GEMMs are slower than fp32 on this chip,
- or --precision fp16, which routes linear layers through rocBLAS's pure-fp16 GEMM (utils/fp16_gemm.py, ~2x fp32).

Everything here is a no-op on CPU and, apart from the precision choice, on other GPUs.
"""

from __future__ import annotations

import os
from contextlib import contextmanager, nullcontext

import torch

__all__ = ["TUNED_ROCBLAS_LIB", "gpu_arch", "resolve_precision", "amp_context", "setup_gpu", "tuning_paused"]

# built by ~/Work/gfx1010-tuned-rocblas/scripts/build.sh; override with --rocblas_lib
TUNED_ROCBLAS_LIB = os.path.expanduser("~/Work/gfx1010-tuned-rocblas/library")


def _drop_hsa_override():
    """HSA_OVERRIDE_GFX_VERSION makes gfx1030 code run on gfx1010, which silently corrupts training. With a torch build
    that has native gfx1010 kernels it is never needed. HIP reads it at its first call, so this runs at import time."""
    if "HSA_OVERRIDE_GFX_VERSION" not in os.environ or not torch.version.hip:
        return
    try:
        native = "gfx1010" in torch._C._cuda_getArchFlags().split()
    except Exception:  # private API; if it is gone, leave the environment alone
        return
    if native:
        os.environ.pop("HSA_OVERRIDE_GFX_VERSION")


_drop_hsa_override()


def gpu_arch(device) -> str:
    """'gfx1010' etc. for an AMD GPU, the CUDA name for NVIDIA, '' for CPU."""
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return ""
    props = torch.cuda.get_device_properties(dev)
    return getattr(props, "gcnArchName", "").split(":")[0] or props.name


def resolve_precision(device, precision: str = "auto") -> str:
    """auto: fp32 on CPU and on gfx1010 (fastest there), bf16 autocast on other GPUs."""
    if precision != "auto":
        return precision
    if torch.device(device).type != "cuda":
        return "fp32"
    return "fp32" if gpu_arch(device) == "gfx1010" else "bf16"


def amp_context(device, precision: str = "auto"):
    """Autocast for the forward pass: bf16 or fp16 on CUDA when that is the resolved precision, otherwise fp32."""
    prec = resolve_precision(device, precision)
    if torch.device(device).type == "cuda" and prec in ("bf16", "fp16"):
        return torch.autocast("cuda", dtype=torch.bfloat16 if prec == "bf16" else torch.float16)
    return nullcontext()


def _disable_triton_overrides():
    """torch >= 2.15 routes some eager ops (e.g. the batched outer products in att_reservoir's backward) to Triton
    kernels, and Triton cannot compile for gfx1010 ('unsupported target'). Fall back to the ATen kernels."""
    try:
        from torch._native.registry import deregister_op_overrides
    except ImportError:  # older torch: no native overrides
        return
    deregister_op_overrides(disable_dsl_names="triton")


@contextmanager
def tuning_paused():
    """No new TunableOp tuning inside (cached choices are still used). For evaluation passes, whose many batch
    shapes would each be tuned once against hundreds of kernels; the library's default choice is good there."""
    try:
        import torch.cuda.tunable as tunable

        was = torch.cuda.is_available() and tunable.is_enabled() and tunable.tuning_is_enabled()
    except Exception:
        was = False
    if was:
        tunable.tuning_enable(False)
    try:
        yield
    finally:
        if was:
            tunable.tuning_enable(True)


def setup_gpu(device, rocblas_lib: str = "auto", tunableop: str = "auto", cache_dir: str = "checkpoints",
              verbose: bool = True) -> dict:
    """Call once before the first GPU matrix multiply (rocBLAS reads its kernel library when it first starts).

    rocblas_lib: 'auto' (the tuned library on gfx1010 if it exists), 'none', or a directory.
    tunableop:   'auto' (on for gfx1010), 'on' (tune new GEMM shapes, reuse cached ones), 'use' (cached only), 'off'.
    Returns what was configured, for the run's metrics."""
    info = {"arch": gpu_arch(device), "rocblas_lib": None, "tunableop_file": None}
    if not info["arch"] or not torch.version.hip:
        return info
    is_1010 = info["arch"] == "gfx1010"
    if is_1010:
        _disable_triton_overrides()

    if rocblas_lib == "auto":
        rocblas_lib = TUNED_ROCBLAS_LIB if is_1010 and os.path.isdir(TUNED_ROCBLAS_LIB) else "none"
    if rocblas_lib != "none":
        if not os.path.isfile(os.path.join(rocblas_lib, f"TensileLibrary_lazy_{info['arch']}.dat")):
            raise FileNotFoundError(f"no rocBLAS Tensile library for {info['arch']} in {rocblas_lib}")
        current = os.environ.get("ROCBLAS_TENSILE_LIBPATH")
        if current and os.path.realpath(current) != os.path.realpath(rocblas_lib):
            rocblas_lib = current  # an explicit environment setting wins
        os.environ["ROCBLAS_TENSILE_LIBPATH"] = rocblas_lib
        info["rocblas_lib"] = rocblas_lib

    if tunableop == "auto":
        tunableop = "on" if is_1010 else "off"
    if tunableop != "off":
        import torch.cuda.tunable as tunable

        # kernel indices differ between libraries, so each library gets its own cache file
        tag = "tuned" if info["rocblas_lib"] else "stock"
        path = os.path.join(cache_dir, f"tunableop_{info['arch']}_{tag}.csv")
        os.makedirs(cache_dir, exist_ok=True)
        # with a file name set, TunableOp loads the cached results on first use and saves new ones at exit
        tunable.enable(True)
        tunable.tuning_enable(tunableop == "on")
        # the tuned library offers hundreds of kernels per GEMM; short timings keep the first run cheap
        tunable.set_max_tuning_duration(5)
        tunable.set_max_tuning_iterations(10)
        tunable.set_filename(path, insert_device_ordinal=False)
        info["tunableop_file"] = path

    if verbose:
        print(f"GPU {info['arch']}: rocBLAS kernels {info['rocblas_lib'] or 'stock'}, "
              f"TunableOp {tunableop}" + (f" ({info['tunableop_file']})" if info["tunableop_file"] else ""))
    return info
