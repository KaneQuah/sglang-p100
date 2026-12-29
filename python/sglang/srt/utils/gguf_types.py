"""GGML types that the released ``gguf`` package does not know yet.

Q2_0 (llama.cpp ``block_q2_0``): 64 values in 18 bytes, an fp16 ``d`` and 2 bits a value, lowest first;
value = d (q - 1). Importing this module adds it to gguf's tables, so readers and ``gguf.quants`` handle it.
"""

import gguf
import numpy as np
from gguf import quants

Q2_0 = 42


def _add_type(name: str, value: int):
    enum = gguf.GGMLQuantizationType
    member = int.__new__(enum, value)
    member._name_, member._value_ = name, value
    member.__objclass__ = enum
    member._sort_order_ = len(enum._member_names_)
    enum._member_names_.append(name)
    enum._member_map_[name] = member
    enum._value2member_map_[value] = member
    type.__setattr__(enum, name, member)
    return member


def _register_q2_0() -> None:
    if Q2_0 in gguf.GGMLQuantizationType._value2member_map_:
        return
    qtype = _add_type("Q2_0", Q2_0)
    gguf.GGML_QUANT_SIZES[qtype] = (64, 18)

    class Q2_0Blocks(getattr(quants, "__Quant"), qtype=qtype):
        @classmethod
        def dequantize_blocks(cls, blocks: np.ndarray) -> np.ndarray:
            d = blocks[:, :2].copy().view(np.float16).astype(np.float32)
            q = blocks[:, 2:, None] >> np.array([0, 2, 4, 6], dtype=np.uint8) & 3
            return d * (q.reshape(len(blocks), 64).astype(np.float32) - 1)


_register_q2_0()
