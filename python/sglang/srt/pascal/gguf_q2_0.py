"""ggml's Q2_0 blocks (type 42), which gguf-py 0.19 does not know.

Block of 64: ``d`` fp16, then 64 two-bit codes; value = (code - 1) * d. Qwen3.8-Flash-Next's GSQ
IQ3_S uses it for some expert down projections of 640 columns: 10 blocks, not divisible by 4 TP
ranks. The loader therefore cuts every block into two of 32 that repeat ``d`` (``Q2_0H``: 10 bytes
per 32 values, the same values exactly), so 4 ranks take 5 blocks each.
"""

from __future__ import annotations

import gguf
import numpy as np

Q2_0, Q2_0H = 42, 142


def register() -> None:
    """Make both types valid ``GGMLQuantizationType`` values with sizes; idempotent."""
    E = gguf.GGMLQuantizationType
    for name, value, size in (("Q2_0", Q2_0, (64, 18)), ("Q2_0H", Q2_0H, (32, 10))):
        if value not in E._value2member_map_:
            m = int.__new__(E, value)
            m._name_, m._value_ = name, value
            E._member_map_[name] = E._value2member_map_[value] = m
            E._member_names_.append(name)
            type.__setattr__(E, name, m)
        gguf.GGML_QUANT_SIZES.setdefault(E(value), size)


def halve_blocks(w: np.ndarray) -> np.ndarray:
    """Packed Q2_0 rows [..., 18 n] -> Q2_0H rows [..., 20 n]."""
    b = np.asarray(w).reshape(*w.shape[:-1], w.shape[-1] // 18, 18)
    out = np.concatenate([b[..., :10], b[..., :2], b[..., 10:]], axis=-1)
    return out.reshape(*w.shape[:-1], -1)


register()
