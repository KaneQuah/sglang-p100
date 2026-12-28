"""Speculative verify sampling ops, resolved once per platform.

A name is ``None`` where the platform has no kernel for it.
"""

from sglang.srt.utils import is_cuda, is_gfx95_supported, is_hip, is_musa, is_npu


def _is_pascal() -> bool:
    if not is_cuda():
        return False
    from sglang.srt.pascal import is_pascal

    return is_pascal()


if is_npu():
    try:
        from sgl_kernel_npu.operators.speculative import (
            chain_speculative_sampling as chain_speculative_sampling_triton,
        )
        from sgl_kernel_npu.operators.speculative import (
            tree_speculative_sampling_target_only,
        )
    except ImportError:
        chain_speculative_sampling_triton = None
        tree_speculative_sampling_target_only = None
else:
    from sglang.kernels.ops.speculative.reject_sampling import (
        chain_speculative_sampling_triton,
    )

    if _is_pascal() or (is_hip() and is_gfx95_supported()):
        # Triton port of the CUDA kernel below, same operands and results. The
        # CUDA one is built on FlashInfer headers, which need sm_70 and up.
        from sglang.kernels.ops.speculative.target_only_sampling import (
            tree_speculative_sampling_target_only_triton,
        )

        tree_speculative_sampling_target_only = (
            tree_speculative_sampling_target_only_triton
        )
    elif is_cuda():
        from sglang.kernels.ops.speculative.sampling import (
            tree_speculative_sampling_target_only,
        )
    elif is_musa():
        try:
            from sgl_kernel import tree_speculative_sampling_target_only
        except Exception:
            tree_speculative_sampling_target_only = None
    else:
        tree_speculative_sampling_target_only = None

__all__ = ["chain_speculative_sampling_triton", "tree_speculative_sampling_target_only"]
