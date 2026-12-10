"""Stream a one-tensor BF16 GGUF split (the Qwen4 PLE n-gram table) to Q8_0, keeping the split
metadata.  python -I tools/gguf_table_bf16_to_q8.py SRC.gguf DST.gguf  (~4 min, memory-mapped)"""
import struct, sys
import numpy as np
from gguf import GGUFReader, GGMLQuantizationType as GT
from gguf import quants as gq

src, dst = sys.argv[1], sys.argv[2]
r = GGUFReader(src)
t = r.tensors[0]
ne0, ne1 = int(t.shape[0]), int(t.shape[1])
data = np.memmap(src, dtype=np.uint16, mode="r", offset=t.data_offset, shape=(ne1, ne0))

def s(b):
    b = b.encode(); return struct.pack("<Q", len(b)) + b

with open(dst, "wb") as f:
    f.write(b"GGUF" + struct.pack("<IQQ", 3, 1, 3))
    f.write(s("split.no") + struct.pack("<IH", 2, 1))
    f.write(s("split.count") + struct.pack("<IH", 2, 2))
    f.write(s("split.tensors.count") + struct.pack("<Ii", 5, int(r.fields["split.tensors.count"].parts[-1][0])))
    f.write(s(t.name) + struct.pack("<I", 2) + struct.pack("<QQ", ne0, ne1) + struct.pack("<IQ", int(GT.Q8_0), 0))
    f.write(b"\0" * (-f.tell() % 32))
    step = 1 << 21
    for a in range(0, ne1, step):
        x = (data[a:a + step].astype(np.uint32) << 16).view(np.float32)
        f.write(gq.quantize(x, GT.Q8_0).tobytes())
        print(f"{a + x.shape[0]}/{ne1}", flush=True)
print("done")
