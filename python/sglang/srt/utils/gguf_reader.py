"""A ``GGUFReader`` that opens files with a large vocabulary quickly.

gguf's reader makes several NumPy ``memmap`` views for every array element, so a header with
262,144 tokens and their merges takes many seconds, and a server opens the file many times
while it starts. ``FastGGUFReader`` slices plain arrays instead. Its fields and tensors equal
gguf's.
"""

import struct

import numpy as np
from gguf import GGUFReader, GGUFValueType

from sglang.srt.utils import gguf_types  # noqa: F401  (types gguf does not know)

_LEN = struct.Struct("<Q")


class FastGGUFReader(GGUFReader):
    def _get_field_parts(self, orig_offs, raw_type):
        little = self.byte_order == "I" and np.little_endian
        if raw_type != GGUFValueType.ARRAY or not little:
            return super()._get_field_parts(orig_offs, raw_type)
        item_type = self._get(orig_offs, np.uint32)
        count = self._get(orig_offs + 4, np.uint64)
        sub_type = GGUFValueType(item_type[0])
        n = int(count[0])
        start = orig_offs + 12
        raw = self.data.view(np.ndarray)
        parts = [item_type, count]
        types = [GGUFValueType.ARRAY, sub_type] if n else [GGUFValueType.ARRAY]

        dtype = self.gguf_scalar_to_np.get(sub_type)
        if dtype is not None:
            size = n * np.dtype(dtype).itemsize
            values = raw[start : start + size].view(dtype)
            parts += [values[i : i + 1] for i in range(n)]
            return 12 + size, parts, list(range(2, 2 + n)), types
        if sub_type != GGUFValueType.STRING:
            return super()._get_field_parts(orig_offs, raw_type)

        offs = start
        for _ in range(n):
            text = offs + 8
            end = text + _LEN.unpack_from(raw, offs)[0]
            if end > len(raw):
                raise ValueError(f"GGUF string at byte {offs} runs past the file's end")
            parts.append(raw[offs:text].view(np.uint64))
            parts.append(raw[text:end])
            offs = end
        return offs - orig_offs, parts, list(range(3, 3 + 2 * n, 2)), types
