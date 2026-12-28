"""Top-k / top-p probability renormalization, resolved once per platform.

A name is ``None`` where the platform has no kernel for it.
"""

from functools import partial

from sglang._lazy_import import LazyImport
from sglang.srt.utils import is_cuda, is_hip, is_musa, is_npu, is_xpu


def _is_pascal() -> bool:
    if not is_cuda():
        return False
    from sglang.srt.pascal import is_pascal

    return is_pascal()


if _is_pascal():
    # FlashInfer refuses GPUs below sm_75 at the first call, which would stop the
    # server. Sorting a few rows at a time keeps the top-k scratch small.
    from sglang.kernels.ops.sampling.renorm_triton import (
        top_k_renorm_probs_triton,
    )
    from sglang.kernels.ops.sampling.renorm_triton import (
        top_p_renorm_probs_triton as top_p_renorm_prob,
    )

    top_k_renorm_prob = partial(top_k_renorm_probs_triton, sort_rows=4)
elif is_cuda():
    # Resolved on first call: CUDA builds without FlashInfer must still import
    # this module.
    top_k_renorm_prob = LazyImport("flashinfer.sampling", "top_k_renorm_probs")
    top_p_renorm_prob = LazyImport("flashinfer.sampling", "top_p_renorm_probs")
elif is_hip():
    from sglang.kernels.ops.sampling.renorm_triton import (
        top_k_renorm_probs_triton as top_k_renorm_prob,
    )
    from sglang.kernels.ops.sampling.renorm_triton import (
        top_p_renorm_probs_triton as top_p_renorm_prob,
    )
elif is_npu():
    try:
        from sgl_kernel_npu.operators.sample import top_k_renorm_prob, top_p_renorm_prob
    except ImportError:
        top_k_renorm_prob = None
        top_p_renorm_prob = None
elif is_musa() or is_xpu():
    try:
        from sgl_kernel import top_k_renorm_prob, top_p_renorm_prob
    except Exception:
        top_k_renorm_prob = None
        top_p_renorm_prob = None
else:
    top_k_renorm_prob = None
    top_p_renorm_prob = None

__all__ = ["top_k_renorm_prob", "top_p_renorm_prob"]
