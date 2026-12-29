"""Q8_0 hyper-connection mix at Qwen3.8 Flash Next's size (low rank 320, 4 x 2560) on a P100:
error against fp32, time against the fp16 cuBLAS chain. Run: python test/manual/pascal_hc_wide_test.py"""

import torch
import torch.nn.functional as F

import sglang.srt.pascal  # noqa: F401
from sglang.srt.pascal.hc_mix import (
    dequantize_q8,
    hc_mix_q8,
    q8_weights_ok,
    quantize_q8,
)

HC, HS, LAYERS = 4, 2560, 30


def weights(lowrank, hs):
    k = HC * hs
    down = (torch.randn(lowrank, k, device="cuda") * 0.02).half()
    up = (torch.randn(k, lowrank, device="cuda") * 0.05).half()
    assert q8_weights_ok(down, up, HC, hs)
    return down, up


def reference(x, q8, hs):
    dq, dd, uq, ud = q8
    d = F.silu(F.linear(x.float(), dequantize_q8(dq, dd, torch.float32)) / HC)
    gate = torch.sigmoid(F.linear(d, dequantize_q8(uq, ud, torch.float32)))
    return (gate * x.float()).unflatten(-1, (HC, hs)).mean(-2)


def eager(x, down, up):
    gate = torch.sigmoid(F.linear(F.silu(F.linear(x, down) / HC), up))
    return (gate * x).unflatten(-1, (HC, HS)).mean(-2)


def microseconds(fn, repeats=10):
    fn(0)
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(repeats):
        for i in range(LAYERS):
            fn(i)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000 / (repeats * LAYERS)


@torch.no_grad()
def main():
    torch.manual_seed(0)
    for lowrank, hs in ((256, 2048), (320, 2560)):
        down, up = weights(lowrank, hs)
        q8 = (*quantize_q8(down), *quantize_q8(up))
        for m in range(1, 9):
            x = (torch.randn(m, HC * hs, device="cuda") * 3).half()
            want, got = reference(x, q8, hs), hc_mix_q8(x, *q8, HC, hs)
            error = ((got.float() - want).abs().max() / want.abs().max()).item()
            print(f"rank {lowrank} hidden {hs} rows {m}: largest error {error:.1e}")
            assert error < 2e-3
    # more weights than the 4 MB cache holds, as in a step
    raw = [weights(320, HS) for _ in range(LAYERS)]
    packed = [(*quantize_q8(d), *quantize_q8(u)) for d, u in raw]
    for m in (1, 2, 4, 8):
        x = (torch.randn(m, HC * HS, device="cuda") * 3).half()
        new = microseconds(lambda i: hc_mix_q8(x, *packed[i], HC, HS))
        old = microseconds(lambda i: eager(x, *raw[i]))
        print(f"rows {m}: Q8_0 pair {new:.0f} us, fp16 chain {old:.0f} us")


if __name__ == "__main__":
    main()
