"""Gated experts of 640 and 320 (Qwen3.8 Flash Next) against dequantized weights, with times. About a minute
after the kernels are compiled.

Needs a Pascal card: SGLANG_PASCAL=1 python test/manual/pascal_silu_experts_test.py
"""

import time

import gguf
import numpy as np
import torch
import torch.nn.functional as F

import sglang  # noqa: F401  (installs the Pascal shim)
from sglang.srt.layers.quantization.gguf import fused_moe_gguf
from sglang.srt.pascal import moe_gguf
from sglang.srt.pascal.host_experts import to_host_mapped
from sglang.srt.pascal.sgl_kernel_shim import _gguf_kernels as _k

torch.manual_seed(0)
HIDDEN, EXPERTS, TOP_K = 2560, 512, 10
Q2_0, IQ4_NL = 42, 20
PAIRS = [
    (16, Q2_0),
    (17, Q2_0),
    (22, Q2_0),
    (18, Q2_0),
    (21, Q2_0),
    (18, IQ4_NL),
    (21, IQ4_NL),
]


def packed(qtype: int, rows: int, cols: int) -> torch.Tensor:
    """[EXPERTS, rows, bytes] of random bits with a sane scale in each block."""
    block, size = _k.QUANT_SIZES[qtype]
    w = torch.randint(
        0, 256, (EXPERTS, rows, cols // block, size), dtype=torch.uint8, device="cuda"
    )
    d = (
        torch.rand(EXPERTS, rows, cols // block, 1, device="cuda") * 2e-3 + 1e-4
    ).half()
    w[..., :2] = d.view(torch.uint8)
    return w.view(EXPERTS, rows, -1)


def check_dequantize() -> None:
    for cols in (320, 640, 2560):
        raw = packed(Q2_0, 64, cols)[0]
        want = gguf.quants.dequantize(
            raw.cpu().numpy(), gguf.GGMLQuantizationType(Q2_0)
        )
        got = _k.dequantize(raw, Q2_0, 64, cols, torch.float32).cpu().numpy()
        assert np.array_equal(got, want), cols
        x = torch.randn(3, cols, device="cuda").half()
        err = (
            _k.matmul(raw, x, Q2_0, 64).float().cpu()
            - x.float().cpu() @ torch.from_numpy(want).T
        ).norm()
        assert err < 1e-3 * (x.float().cpu() @ torch.from_numpy(want).T).norm(), cols
    print("Q2_0 dequantize and matmul: ok", flush=True)


def exact(x, w1, w2, weights, ids, up, down):
    """fp32 with dequantized weights, for the tokens of x."""
    out = torch.zeros_like(x, dtype=torch.float32)
    inter = w1.shape[1] // 2
    for t in range(x.shape[0]):
        for k in range(TOP_K):
            e = int(ids[t, k])
            if e < 0:
                continue
            gu = (
                _k.dequantize(w1[e], up, 2 * inter, HIDDEN, torch.float32)
                @ x[t].float()
            )
            h = F.silu(gu[:inter]) * gu[inter:]
            out[t] += weights[t, k] * (
                _k.dequantize(w2[e], down, HIDDEN, inter, torch.float32) @ h
            )
    return out


def check_experts() -> None:
    for inter in (640, 320):
        for up, down in PAIRS:
            w1, w2 = packed(up, 2 * inter, HIDDEN), packed(down, HIDDEN, inter)
            for tokens in (1, 4, 65, 128, 129, 1024):
                x = (
                    torch.randn(tokens, HIDDEN, device="cuda")
                    * torch.linspace(0.1, 2, tokens, device="cuda")[:, None]
                ).half()
                ids = (
                    torch.rand(tokens, EXPERTS, device="cuda").topk(TOP_K).indices.int()
                )
                ids[0, 3] = -1
                weights = torch.rand(tokens, TOP_K, device="cuda")

                def run(a=w1, b=w2):
                    return fused_moe_gguf(x, a, b, weights, ids, up, down, "silu")

                got = run().float()
                pick = torch.unique(torch.linspace(0, tokens - 1, 3).long())
                want = exact(x[pick], w1, w2, weights[pick], ids[pick], up, down)
                err = float(((got[pick] - want).norm(dim=1) / want.norm(dim=1)).max())
                n = 200 if tokens < 64 else 10
                torch.cuda.synchronize()
                t = time.perf_counter()
                for i in range(n):
                    if tokens < 64:
                        ids = (
                            torch.roll(ids + (ids >= 0) * 37, 1, 1) % EXPERTS
                        )  # other, cold experts
                    run()
                torch.cuda.synchronize()
                us = (time.perf_counter() - t) / n * 1e6
                print(
                    f"I {inter} types {up:2d}/{down} {tokens:5d} tokens: error {err:.1e} {us:7.0f} us",
                    flush=True,
                )
                assert err < 2e-3
            if (up, down) == PAIRS[0]:
                r1, r2 = to_host_mapped(w1), to_host_mapped(w2)
                x, ids = x[:1].clone(), ids[:1].clone()
                weights = weights[:1].clone()
                a, b = run(), run(r1, r2)
                torch.cuda.synchronize()
                t = time.perf_counter()
                for i in range(50):
                    ids = (ids + 41) % EXPERTS
                    run(r1, r2)
                torch.cuda.synchronize()
                assert torch.equal(a, b)
                print(
                    f"I {inter} one token, experts in RAM: {(time.perf_counter() - t) / 50 * 1e6:.0f} us",
                    flush=True,
                )
            del w1, w2


assert moe_gguf.enabled()
check_dequantize()
check_experts()
print("all passed")
