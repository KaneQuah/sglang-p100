"""Keep and reuse the attention index of an MTP draft layer, a CUDA JIT kernel each way.

Equivalent to the torch code of QSAMTPSharedSparseIndices, in one launch instead of about 20.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _module() -> Module:
    return load_jit(
        "qsa_mtp_indices",
        cuda_files=["attention/qsa_mtp_indices.cuh"],
        cuda_wrappers=[
            ("capture", "qsa_mtp_capture_run"),
            ("lookup", "qsa_mtp_lookup_run"),
        ],
    )


def qsa_mtp_capture(
    picked: torch.Tensor,
    *,
    indices: torch.Tensor,
    captured_len: torch.Tensor,
    extend_lens: torch.Tensor,
    num_accept_tokens: Optional[torch.Tensor],
    num_front_tokens: int,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
) -> None:
    """Store each request's last accepted row of ``picked`` [rows, width] in ``indices``
    [slots + 1, >= width]; the last slot takes requests without rows. Lengths are per request,
    ``seq_lens`` per row; without accept counts the kept row is the request's last."""
    _module().capture(
        picked,
        indices,
        captured_len,
        extend_lens,
        num_accept_tokens,
        req_pool_indices,
        seq_lens,
        extend_lens.shape[0],
        num_front_tokens,
    )


def qsa_mtp_lookup(
    *,
    indices: torch.Tensor,
    captured_len: torch.Tensor,
    req_pool_indices: torch.Tensor,
    positions: torch.Tensor,
    tail_width: int,
) -> torch.Tensor:
    """[batch, width]: the kept valid entries, the positions from the kept length up to
    ``positions``, then -1."""
    out = torch.empty(
        (req_pool_indices.shape[0], indices.shape[1]),
        dtype=torch.int32,
        device=indices.device,
    )
    _module().lookup(
        indices, captured_len, req_pool_indices, positions, out, tail_width
    )
    return out
