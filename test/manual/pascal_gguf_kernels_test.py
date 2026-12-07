"""Pascal GGUF kernels (sgl_kernel.quantization shim) vs gguf-py's numpy reference.

Run on a Pascal GPU:
  CUDA_VISIBLE_DEVICES=3 python -m pytest -q test/manual/pascal_gguf_kernels_test.py

Q8_0 data is quantized with gguf-py; K-quant / IQ4_NL blocks are real rows sliced
from a llama.cpp GGUF (set PASCAL_GGUF_KQUANT_FILE; default: the local Qwen4 file).
"""

import os

import numpy as np
import pytest
import torch

import sglang  # noqa: F401  (installs the Pascal shim)

gguf = pytest.importorskip("gguf")
from gguf import GGMLQuantizationType as T  # noqa: E402

KQUANT_FILE = os.environ.get(
    "PASCAL_GGUF_KQUANT_FILE",
    "/home/kane/ai-stack/Models/Qwen4-35B-A3B-UD-Q4_K_XL/"
    "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
)
DEV = "cuda"


def _q8_0_rows(rows: int, cols: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((rows, cols), dtype=np.float32) * 0.05
    w[:, :32] *= 8.0  # uneven block scales
    return gguf.quants.quantize(w, T.Q8_0)


_reader = None


def _real_rows(qtype: T, rows: int) -> np.ndarray:
    """First `rows` rows (raw bytes) of the first 2-D-sliceable tensor of `qtype`."""
    global _reader
    if not os.path.exists(KQUANT_FILE):
        pytest.skip(f"{KQUANT_FILE} not present")
    if _reader is None:
        _reader = gguf.GGUFReader(KQUANT_FILE)
    for t in _reader.tensors:
        if t.tensor_type != qtype:
            continue
        data = t.data
        data = data.reshape(-1, data.shape[-1])  # experts flatten into rows
        if data.shape[0] >= rows:
            return np.ascontiguousarray(data[:rows])
    pytest.skip(f"no {qtype.name} tensor with {rows} rows in {KQUANT_FILE}")


def _case(qtype: T, rows: int):
    if qtype == T.Q8_0:
        q = _q8_0_rows(rows, 2048)
    else:
        q = _real_rows(qtype, rows)
    ref = gguf.quants.dequantize(q, qtype).astype(np.float32)  # [rows, cols]
    return torch.from_numpy(q).to(DEV), torch.from_numpy(ref)


TYPES = [T.Q8_0, T.Q4_K, T.Q5_K, T.Q6_K, T.IQ4_NL]


@pytest.mark.parametrize("qtype", TYPES, ids=lambda t: t.name)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_dequantize(qtype, dtype):
    from sgl_kernel.quantization import ggml_dequantize

    qw, ref = _case(qtype, 96)
    rows, cols = ref.shape
    out = ggml_dequantize(qw, int(qtype), rows, cols, dtype)
    assert out.shape == (rows, cols) and out.dtype == dtype and out.device.type == "cuda"
    expect = ref.to(dtype).float()  # fp16 rounding of the exact value
    torch.testing.assert_close(out.float().cpu(), expect, rtol=0, atol=1e-6 if dtype == torch.float32 else 0)


@pytest.mark.parametrize("qtype", TYPES, ids=lambda t: t.name)
@pytest.mark.parametrize("m", [1, 2, 5, 8, 16, 33, 200])
@pytest.mark.parametrize("fn", ["ggml_mul_mat_vec_a8", "ggml_mul_mat_a8"])
def test_mul_mat(qtype, m, fn):
    import sgl_kernel.quantization as q

    op = getattr(q, fn)
    qw, ref = _case(qtype, 160)
    rows, cols = ref.shape
    g = torch.Generator().manual_seed(m)
    x = (torch.randn(m, cols, generator=g) * 0.5).to(torch.float16)
    y = op(qw, x.to(DEV), int(qtype), rows)
    assert y.shape == (m, rows) and y.dtype == torch.float16
    expect = x.float() @ ref.T
    err = (y.float().cpu() - expect).norm() / expect.norm()
    assert err < 2e-3, f"{qtype.name} m={m} {fn}: rel err {err:.2e}"
    assert torch.isfinite(y).all()


def test_mul_mat_strided_x_and_large_n():
    """Activation rows with a stride (a view of a wider buffer) and a 17408-wide output."""
    from sgl_kernel.quantization import ggml_mul_mat_a8

    qw = torch.from_numpy(_q8_0_rows(17408, 256, seed=3)).to(DEV)
    ref = torch.from_numpy(gguf.quants.dequantize(qw.cpu().numpy(), T.Q8_0).astype(np.float32))
    wide = torch.randn(4, 512, dtype=torch.float16)
    x = wide[:, :256]
    y = ggml_mul_mat_a8(qw, x.to(DEV), int(T.Q8_0), 17408)
    expect = x.float() @ ref.T
    err = (y.float().cpu() - expect).norm() / expect.norm()
    assert err < 2e-3


def test_unsupported_type_raises():
    from sgl_kernel.quantization import ggml_mul_mat_a8

    qw = torch.zeros(4, 64, dtype=torch.uint8, device=DEV)
    x = torch.zeros(1, 64, dtype=torch.float16, device=DEV)
    with pytest.raises((NotImplementedError, ValueError)):
        ggml_mul_mat_a8(qw, x, int(T.IQ1_S), 4)


@pytest.mark.parametrize("m", [0, 1, 2, 16, 17, 200])
def test_q8_0_repacked(m):
    """Q8_0R (load-time repack, [int8 | fp16 scales] per row) gives the same results as Q8_0."""
    from sglang.srt.pascal.sgl_kernel_shim import _gguf_kernels as k

    qw = torch.from_numpy(_q8_0_rows(96, 1024, seed=5)).to(DEV)
    ref = torch.from_numpy(gguf.quants.dequantize(qw.cpu().numpy(), T.Q8_0).astype(np.float32))
    rp = k.repack_q8_0(qw)
    assert rp.shape == qw.shape
    torch.testing.assert_close(k.dequantize(rp, k.Q8_0R, 96, 1024, torch.float32).cpu(), ref, rtol=0, atol=1e-6)
    x = (torch.randn(m, 1024) * 0.5).to(torch.float16)
    y = k.matmul(rp, x.to(DEV), k.Q8_0R, 96)
    assert y.shape == (m, 96)
    if m:
        expect = x.float() @ ref.T
        assert (y.float().cpu() - expect).norm() / expect.norm() < 2e-3
    # row slices of a repacked tensor stay valid (merged-shard layout)
    y2 = k.matmul(rp[32:64], x.to(DEV), k.Q8_0R, 32)
    torch.testing.assert_close(y2, y[:, 32:64], rtol=1e-3, atol=1e-3)
