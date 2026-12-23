"""Dense GGUF mat-vec for the few rows of a decode step on tensor-core cards (sm_75), any even number of super-blocks.

``gguf_wide_mv(x [M <= 8, K], w [rows, packed], type)`` -> ``[M, rows]``. Q6_K, IQ4_XS and IQ4_NL rows are
rearranged once at load (``repack``: the same bits, at most 0.6% / 0% / 2.3% padding) so that every load is
16 bytes and used in full; Q4_K and Q5_K rows are read as they are.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS = 12, 13, 14, 20, 23
Q6RW, IQ4NLR, IQ4XSR = 1214, 1220, 1223  # internal types of the rearranged rows; 1014 (K = 2048) has the Q6RW layout
RAW_TYPE = {Q6RW: Q6_K, IQ4NLR: IQ4_NL, IQ4XSR: IQ4_XS}
_KERNEL = {Q6RW: 114, 1014: 114, IQ4NLR: 120, IQ4XSR: 123, Q4_K: 12, Q5_K: 13}
# raw type: (block columns, block bytes, [(offset, bytes) of the parts in their new order], row alignment, column multiple)
_LAYOUT = {
    Q6_K: (256, 210, ((0, 192), (192, 16), (208, 2)), 32, 512),
    IQ4_XS: (256, 136, ((8, 128), (0, 8)), 16, 512),
    IQ4_NL: (32, 18, ((2, 16), (0, 2)), 16, 64),
}
_NEW = {v: k for k, v in RAW_TYPE.items()}


@cache_once
def _module() -> Module:
    return load_jit("gguf_wide_mv", cuda_files=["moe/gguf_wide_mv.cuh"], cuda_wrappers=[("run", "gguf_wide_mv_run")])


def repack(w: torch.Tensor, quant_type: int):
    """(rearranged rows, internal type), or None when this type or width has no such layout."""
    lay = _LAYOUT.get(int(quant_type))
    if lay is None or w.dim() != 2 or w.dtype != torch.uint8 or w.shape[0] == 0:
        return None
    cols, size, parts, align, mult = lay
    rows, nbytes = w.shape
    if nbytes % size or nbytes // size * cols % mult:
        return None
    pad = -nbytes % align
    out = w if not pad and w.is_contiguous() else w.new_zeros((rows, nbytes + pad))
    for s in range(0, rows, 16384):  # in pieces: the LM head is 260 MB
        v = w[s : s + 16384].reshape(-1, nbytes // size, size)
        out[s : s + 16384, :nbytes] = torch.cat([v[..., o : o + n].reshape(v.shape[0], -1) for o, n in parts], dim=1)
    return out, _NEW[int(quant_type)]


def unpack(w: torch.Tensor, quant_type: int, k: int):
    """(raw GGUF rows of k columns, raw type) from rearranged ones."""
    raw = RAW_TYPE[int(quant_type)]
    cols, size, parts, _, _ = _LAYOUT[raw]
    nb = k // cols
    out = w.new_empty((w.shape[0], nb, size))
    pos = 0
    for o, n in parts:
        out[..., o : o + n] = w[:, pos : pos + nb * n].reshape(-1, nb, n)
        pos += nb * n
    return out.reshape(w.shape[0], -1), raw


def supported(x: torch.Tensor, w: torch.Tensor, quant_type: int) -> bool:
    k = x.shape[1]
    return (
        quant_type in _KERNEL and 0 < x.shape[0] <= 8 and x.dtype == torch.float16
        and k % (64 if quant_type == IQ4NLR else 512) == 0 and k <= 6144
        and x.stride(-1) == 1 and (x.shape[0] == 1 or x.stride(0) % 8 == 0) and x.data_ptr() % 16 == 0
        and w.stride(-1) == 1 and w.stride(0) % 16 == 0 and w.data_ptr() % 16 == 0
    )


def _plan(m: int, rows: int, k: int, quant_type: int):
    """(mode, blocks or warps a block, prefetch), measured on a T10.

    fp32 with x in registers for 1-2 rows (error 2e-4), tensor cores otherwise (3-4e-4) and for the LM head
    at 2 rows, where the fp32 kernel's time jumps between 0.91 and 1.1 ms (tensor cores: 0.93)."""
    head = rows > 20000
    if m <= 2 and quant_type not in (IQ4NLR, IQ4XSR) and not (head and m == 2):
        # prefetching a second row costs registers: with 2 rows of x and 512 columns a warp only one block fits
        return 0, 160 if head else 80, int(m == 1 or k % 1024 == 0)
    if head:
        return 2, 3, 1
    return 2, 6 if rows <= 1024 else 2, 0


def gguf_wide_mv(x: torch.Tensor, w: torch.Tensor, quant_type: int) -> torch.Tensor:
    y = torch.empty((x.shape[0], w.shape[0]), dtype=x.dtype, device=x.device)
    _module().run(x, w, y, _KERNEL[quant_type], *_plan(x.shape[0], w.shape[0], x.shape[1], quant_type))
    return y
