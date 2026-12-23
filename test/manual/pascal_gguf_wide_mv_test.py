"""Rearranged GGUF rows and their mat-vec (kernels/ops/gemm/gguf_wide_mv.py) against the fp32 dequantizer.

Needs a tensor-core card (sm_75):  CUDA_VISIBLE_DEVICES=0 python -m pytest -q test/manual/pascal_gguf_wide_mv_test.py
"""

import pytest
import torch

import sglang  # noqa: F401
from sglang.kernels.ops.gemm import gguf_wide_mv as G
from sglang.srt.pascal import has_tensor_cores
from sglang.srt.pascal.sgl_kernel_shim import _gguf_kernels as K

SIZE = {12: (256, 144), 13: (256, 176), 14: (256, 210), 20: (32, 18), 23: (256, 136)}
HALVES = {12: (0, 2), 13: (0, 2), 14: (208,), 20: (0,), 23: (0,)}  # fp16 scales of a block


def rows(qt, n, k):
    """Random bits with sane scales: every code of the format turns up."""
    cols, size = SIZE[qt]
    b = torch.randint(0, 256, (n, k // cols, size), dtype=torch.uint8)
    for o in HALVES[qt]:
        b[..., o : o + 2] = (torch.rand(n, k // cols, 1) * 1e-3 + 1e-4).half().view(torch.uint8)
    return b.reshape(n, -1)


SHAPES = [(12, 2560), (13, 3072), (12, 2048), (13, 2048), (14, 2560), (14, 3072), (14, 2048), (14, 6144), (23, 2560), (20, 640), (20, 2560)]


@pytest.mark.parametrize("qt,k", SHAPES)
def test_repack_round_trip(qt, k):
    w = rows(qt, 33, k)
    new = G.repack(w.clone(), qt)
    if qt in (12, 13):
        assert new is None
        return
    raw, back = G.unpack(new[0], new[1], k)
    assert back == qt and torch.equal(raw, w)


@pytest.mark.skipif(not torch.cuda.is_available() or not has_tensor_cores(), reason="needs sm_75")
@pytest.mark.parametrize("n", [5, 320, 1500])
@pytest.mark.parametrize("qt,k", SHAPES)
def test_matmul(qt, k, n):
    torch.manual_seed(0)
    w = rows(qt, n, k).cuda()
    dense = K.dequantize(w, qt, n, k, torch.float32).double()
    new, ty = G.repack(w.clone(), qt) or (w, qt)
    assert torch.equal(K.dequantize(new, ty, n, k, torch.float32).double(), dense)
    for m in (1, 2, 3, 4, 7, 8, 13, 24, 40):
        x = torch.randn(m + 1, k + 4, device="cuda").half()
        assert x.data_ptr() % 16 == 0 and x[:m, 4:].data_ptr() % 16 == 8
        for v in (x[:m, :k].contiguous(), x[:m, 4:]):  # the second one is not 16-byte aligned
            ref = v.double() @ dense.T
            err = float((K.matmul(new, v, ty, n).double() - ref).norm() / ref.norm())
            assert err < 1e-3, (m, v.data_ptr() % 16, err)
