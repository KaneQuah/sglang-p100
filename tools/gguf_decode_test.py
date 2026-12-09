"""Pascal shim dequant vs gguf-py for every format the shim decodes.

  TRITON_INTERPRET=1 $PY tools/gguf_decode_test.py   (CPU, no GPU)
  TRITON_INTERPRET=0 $PY tools/gguf_decode_test.py   (on the card)
"""
import os, sys
os.environ.setdefault("TRITON_INTERPRET", "1")
import numpy as np, torch
from gguf import quants as gq, GGMLQuantizationType as GT
from sglang.srt.pascal.sgl_kernel_shim import _gguf_kernels as K
dev = "cuda" if os.environ.get("TRITON_INTERPRET") == "0" else "cpu"
rng = np.random.default_rng(0)
F16 = {  # byte offsets of fp16 fields to keep finite
    2: [0], 3: [0, 2], 6: [0], 7: [0, 2], 10: [80, 82], 11: [108], 16: [0], 17: [0], 18: [0], 19: [0],
    21: [0], 22: [0], 23: [0], 20: [0], 8: [0], 12: [0, 2], 13: [0, 2], 14: [208],
}
worst = {}
for qt in [2, 3, 6, 7, 10, 11, 23, 16, 17, 22, 18, 21, 19, 29, 8, 12, 13, 14, 20]:
    bs, ts = K.QUANT_SIZES[qt]
    rows, nb = 8, 512 // bs if bs == 32 else 2
    raw = rng.integers(0, 256, size=(rows, nb, ts), dtype=np.uint8)
    for off in F16.get(qt, []):
        d = (rng.uniform(0.01, 0.1, size=(rows, nb)) * rng.choice([-1, 1], size=(rows, nb))).astype(np.float16)
        raw[:, :, off:off + 2] = d.view(np.uint8).reshape(rows, nb, 2)
    if qt == 29:  # IQ1_M: d lives in the top nibbles of the 4 scale words
        dv = np.float16(0.05).view(np.uint16)
        sc = raw[:, :, 48:56].copy().view(np.uint16)
        for t in range(4):
            sc[..., t] = (sc[..., t] & 0x0FFF) | (((int(dv) >> (4 * t)) & 15) << 12)
        raw[:, :, 48:56] = sc.view(np.uint8)
    flat = raw.reshape(rows, nb * ts)
    ref = gq.dequantize(flat, GT(qt)).reshape(rows, -1).astype(np.float32)
    got = K.dequantize(torch.from_numpy(flat).to(dev), qt, rows, nb * bs, torch.float32).cpu().numpy()
    err = np.abs(got - ref).max() / max(np.abs(ref).max(), 1e-9)
    worst[GT(qt).name] = err
    print(f"{GT(qt).name:8s} max rel err {err:.2e}", "OK" if err < 1e-5 else "MISMATCH", flush=True)
bad = [k for k, v in worst.items() if v >= 1e-5]
print("ALL OK" if not bad else f"MISMATCH: {bad}")
