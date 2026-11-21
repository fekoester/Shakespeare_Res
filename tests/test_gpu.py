"""GPU setup and the fp16 rocBLAS GEMMs. The GEMM tests need a ROCm GPU and are skipped elsewhere."""

import pytest
import torch
import torch.nn.functional as F

from utils import fp16_gemm
from utils.gpu import amp_context, resolve_precision, setup_gpu

rocm = pytest.mark.skipif(not (torch.cuda.is_available() and torch.version.hip and fp16_gemm.available()),
                          reason="needs a ROCm GPU")


def test_cpu_defaults():
    assert resolve_precision("cpu") == "fp32"
    assert resolve_precision("cpu", "bf16") == "bf16"
    assert setup_gpu("cpu", verbose=False) == {"arch": "", "rocblas_lib": None, "tunableop_file": None}
    with amp_context("cpu", "fp16"):
        assert not torch.is_autocast_enabled("cuda")


def _rel(a, b):
    return ((a.double() - b).norm() / b.norm()).item()


@rocm
@pytest.mark.parametrize("ta,tb", [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize("kc", [0, 64])
def test_hgemm_matches_float64(ta, tb, kc):
    torch.manual_seed(0)
    M, N, K = 96, 80, 512
    a = (torch.randn(K, M, device="cuda").t() if ta else torch.randn(M, K, device="cuda")).half()
    b = (torch.randn(N, K, device="cuda").t() if tb else torch.randn(K, N, device="cuda")).half()
    assert _rel(fp16_gemm.hgemm(a, b, kc), a.double() @ b.double()) < 2e-2


@rocm
def test_hlinear_grads():
    torch.manual_seed(0)
    x = torch.randn(4, 128, 64, device="cuda", requires_grad=True)
    w = (torch.randn(96, 64, device="cuda") * 0.1).requires_grad_()
    b = torch.randn(96, device="cuda").requires_grad_()
    gy = torch.randn(4, 128, 96, device="cuda")
    ref = F.linear(x.double(), w.double(), b.double())
    ref_grads = torch.autograd.grad(ref, (x, w, b), gy.double())
    with torch.autocast("cuda", dtype=torch.float16):
        y = fp16_gemm.HLinearFn.apply(x, w, b)
    grads = torch.autograd.grad(y, (x, w, b), gy)
    assert _rel(y, ref) < 2e-2
    for g, r in zip(grads, ref_grads):
        assert g.dtype == torch.float32 and _rel(g, r) < 2e-2
