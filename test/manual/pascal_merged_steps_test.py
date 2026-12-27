"""Merged decode kernels (pascal/merged_steps.py) against the separate operations, with times.

Usage: SGLANG_PASCAL=1 CUDA_VISIBLE_DEVICES=0 python test/manual/pascal_merged_steps_test.py
Times are of a step that walks over 64 MB of weights, so that none are in the 4 MB L2.
"""

import torch
import torch.nn.functional as F

from sglang.kernels.ops.gemm import gguf_l8_multi_mv as mv
from sglang.kernels.ops.gemm.fp32_mv import fp32_mv
from sglang.kernels.ops.layernorm.stream_residual import (
    rms_norm_fp16,
    stream_residual,
)
from sglang.srt.environ import envs
from sglang.srt.layers.quantization.gguf import fused_moe_gguf
from sglang.srt.models.nemochonk import route_score_space
from sglang.srt.models.nemotron_shortcut import clamped_relu2
from sglang.srt.pascal.sgl_kernel_shim import _gguf_kernels

COLD_BYTES = 64 << 20
FP16_SCALE = torch.tensor([0.01], dtype=torch.float16).view(torch.uint8)


def make_weight(qtype: int, rows: int, cols: int) -> torch.Tensor:
    if qtype == 1:
        return torch.randn(rows, cols, device="cuda", dtype=torch.float16)
    size = mv.ROW_BYTES[qtype]
    w = torch.randint(
        0, 256, (rows, cols // 256, size), dtype=torch.uint8, device="cuda"
    )
    scale = FP16_SCALE.cuda()
    if qtype == 20:  # a scale in each 18 bytes
        w = w.view(rows, -1, 18)
    if qtype == 29:  # the scale is in the top nibbles of four shorts
        w[..., 49::2] &= 0x0F
        w[..., 53] |= 0x30
    else:
        w[..., :2] = scale
    if qtype == 12:
        w[..., 2:4] = scale
    return w.reshape(rows, -1)


def queued_us(fns: list, laps: int = 20) -> float:
    """GPU time of one call, with the calls queued behind a long one."""
    block = torch.randn(6000, 6000, device="cuda")
    for fn in fns:
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    for _ in range(4):
        block = block @ block * 1e-3
    start.record()
    for _ in range(max(1, min(laps, 600 // len(fns)))):
        for fn in fns:
            fn()
    end.record()
    torch.cuda.synchronize()
    return (
        start.elapsed_time(end) * 1e3 / (max(1, min(laps, 600 // len(fns))) * len(fns))
    )


def separate(fn):
    with envs.SGLANG_PASCAL_MERGED_STEPS.override(False):
        return fn()


def check_mat_vecs() -> None:
    print("type  cols  rows  M  same bits  separate us  ahead us")
    for qtype in (16, 17, 18, 21, 22, 23, 12):
        for cols, rows in (
            (3072, 1536),
            (3072, 4608),
            (2048, 3072),
            (768, 3072),
            (3072, 13),
        ):
            for tokens in (1, 2):
                x = torch.randn(tokens, cols, device="cuda").half()
                w = make_weight(qtype, rows, cols)
                old = separate(lambda: _gguf_kernels.matmul(w, x, qtype, rows))
                new = mv.gguf_l8_multi_mv(
                    x, mv.matrix_table([(w, qtype, rows)], cols), rows
                )
                same = torch.equal(old, new)
                error = float((old.float() - new.float()).norm() / old.float().norm())
                if qtype == 12:  # its separate kernel is the less exact one
                    dense = _gguf_kernels.dequantize(
                        w, qtype, rows, cols, torch.float32
                    )
                    ref = x.double() @ dense.double().T
                    error = float((new - ref).norm() / ref.norm())
                assert new.isfinite().all() and error < 1e-3, (qtype, cols, rows, error)
                assert same or qtype == 12, (qtype, cols, rows, "not bit for bit")
                times = "-"
                if tokens == 1 and rows > 13:
                    many = [w.clone() for _ in range(COLD_BYTES // w.numel() + 1)]
                    tables = [mv.matrix_table([(m, qtype, rows)], cols) for m in many]
                    before = separate(
                        lambda: queued_us(
                            [
                                lambda m=m: _gguf_kernels.matmul(m, x, qtype, rows)
                                for m in many
                            ]
                        )
                    )
                    after = queued_us(
                        [lambda t=t: mv.gguf_l8_multi_mv(x, t, rows) for t in tables]
                    )
                    times = f"{before:8.1f} {after:8.1f}"
                print(
                    f"{qtype:4} {cols:5} {rows:5} {tokens:2}  {same!s:5} {times}",
                    flush=True,
                )


def check_group() -> None:
    """One GDP layer's projections: v, k, q, gate, alpha, beta."""
    x = torch.randn(1, 3072, device="cuda").half()
    shapes = [(23, 2304), (21, 4608), (18, 1536), (12, 768), (1, 12), (1, 36)]
    layers = [[(make_weight(t, r, 3072), t, r) for t, r in shapes] for _ in range(6)]
    tables = [mv.matrix_table(layer, 3072) for layer in layers]
    rows = sum(r for _, r in shapes)

    def apart(layer):
        return [
            x @ w.T if t == 1 else _gguf_kernels.matmul(w, x, t, r) for w, t, r in layer
        ]

    for layer, table in zip(layers, tables):
        old = torch.cat(separate(lambda: apart(layer)), 1).float()
        new = mv.gguf_l8_multi_mv(x, table, rows).float()
        assert float((old - new).norm() / old.norm()) < 1e-2  # Q4_K, as below
    before = separate(lambda: queued_us([lambda a=a: apart(a) for a in layers]))
    after = queued_us([lambda t=t: mv.gguf_l8_multi_mv(x, t, rows) for t in tables])
    print(
        f"GDP projections of one layer: {before:.1f} us apart, {after:.1f} us in one launch"
    )

    w = make_weight(23, 2048, 3072)
    table = mv.matrix_table([(w, 23, 2048)], 3072)
    scale = 40.0  # past the clamp and fp16's flat part
    up = separate(lambda: _gguf_kernels.matmul(w, x * scale, 23, 2048))
    for clamp in (4.0, 100.0):
        old = clamped_relu2(up, clamp)
        new = mv.gguf_l8_multi_mv(x * scale, table, 2048, clamp)
        error = float((old.float() - new.float()).abs().max() / old.float().abs().max())
        print(f"squared ReLU, clamp {clamp:g}: largest difference {error:.1e}")
        assert error < 3e-3


def check_streams() -> None:
    for tokens in (1, 2, 300):
        for updates in (0, 1, 2):
            for reads in (1, 2):
                streams = torch.randn(tokens, 3, 3072, device="cuda") * 50
                ups = tuple(
                    torch.randn(tokens, 3072, device="cuda").half()
                    for _ in range(updates)
                )
                ret, wr = torch.rand(3, device="cuda"), torch.rand(3, device="cuda")
                rd = [
                    (torch.rand(3, device="cuda"), torch.rand(3072, device="cuda"))
                    for _ in range(reads)
                ]

                def apart():
                    s = streams
                    if ups:
                        u = (
                            ups[0].float()
                            if updates == 1
                            else ups[0].float() + ups[1].float()
                        )
                        s = torch.addcmul(
                            s * ret.view(1, 3, 1), u.unsqueeze(1), wr.view(1, 3, 1)
                        )
                    return s, [
                        F.rms_norm((w @ s).float(), (3072,), n, 1e-5).half()
                        for w, n in rd
                    ]

                want, outs = apart()
                got = streams.clone()
                new = (
                    stream_residual(got, rd, 1e-5, ups, ret, wr)
                    if ups
                    else stream_residual(got, rd, 1e-5)
                )
                torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-4)
                for a, b in zip(new, outs):
                    torch.testing.assert_close(a, b, rtol=2e-3, atol=1e-3)
                if tokens != 2:
                    t0 = queued_us([apart])
                    t1 = queued_us(
                        [lambda: stream_residual(got, rd, 1e-5, ups, ret, wr)]
                    )
                    print(
                        f"streams, {tokens} tokens, {updates} updates, {reads} reads: {t0:.1f} -> {t1:.1f} us"
                    )
    x = torch.randn(1, 768, device="cuda").half()
    norm, one = torch.rand(768, device="cuda"), torch.ones(1, device="cuda")
    want = F.rms_norm(x.float(), (768,), norm, 1e-5).half()
    torch.testing.assert_close(
        rms_norm_fp16(x, norm, one, 1e-5), want, rtol=2e-3, atol=1e-3
    )
    t0 = queued_us([lambda: F.rms_norm(x.float(), (768,), norm, 1e-5).half()])
    print(
        f"routed norm: {t0:.1f} -> {queued_us([lambda: rms_norm_fp16(
                    x, norm, one, 1e-5
                )]):.1f} us"
    )


def check_router() -> None:
    gates = [torch.randn(512, 3072, device="cuda") * 0.02 for _ in range(11)]
    bias = torch.randn(512, device="cuda") * 0.05
    scale = torch.tensor([3.16], device="cuda")
    for tokens in (1, 2, 200):
        x = torch.randn(tokens, 3072, device="cuda").half()
        logits = x.float() @ gates[0].T
        if tokens <= 2:
            torch.testing.assert_close(
                fp32_mv(x, gates[0]), logits, rtol=1e-4, atol=1e-4
            )

        def route():
            return route_score_space(
                hidden_states=x,
                gating_output=logits,
                topk=10,
                renormalize=True,
                bias=bias,
                scale=scale,
            )

        dense = []
        for weights, ids in (separate(route), route()):
            dense.append(
                torch.zeros_like(logits).scatter_(1, ids.long(), weights.float())
            )
        assert torch.equal(dense[0] != 0, dense[1] != 0), "other experts chosen"
        torch.testing.assert_close(dense[0], dense[1], rtol=1e-5, atol=1e-6)
        if tokens == 1:
            print(
                f"router top-k: {separate(lambda: queued_us(
                        [route]
                    )):.1f} -> {queued_us([route]):.1f} us"
            )
            t0 = queued_us([lambda g=g: x.float() @ g.T for g in gates])
            print(
                f"router logits: {t0:.1f} -> {queued_us([lambda g=g: fp32_mv(
                            x, g
                        ) for g in gates]):.1f} us"
            )


def exact_experts(x, w1, w2, weights, ids, up_type, down_type, clamp):
    """FP64 products of the decoded weights, for a few tokens."""
    out = torch.zeros(x.shape, dtype=torch.float64, device="cuda")
    for token, route in (ids >= 0).nonzero().tolist():
        expert = ids[token, route]
        up, down = (
            _gguf_kernels.dequantize(w[expert], t, rows, cols, torch.float32).double()
            for w, t, rows, cols in (
                (w1, up_type, w1.shape[1], x.shape[1]),
                (w2, down_type, x.shape[1], w1.shape[1]),
            )
        )
        hidden = clamp * torch.tanh(up @ x[token].double() / clamp)
        out[token] += weights[token, route] * (down @ hidden.relu().square())
    return out


def check_experts() -> None:
    """512 experts of NemoChonk's per-card size, 10 routes a token.

    The separate kernel is the less exact one (1-3% here), so FP64 decides for few tokens.
    """
    for up_type, down_type in ((21, 18), (18, 22), (22, 17), (17, 16)):
        w1 = make_weight(up_type, 512 * 2048, 768).view(512, 2048, -1)
        w2 = make_weight(down_type, 512 * 768, 2048).view(512, 768, -1)
        for tokens in (1, 2, 30, 100, 256):
            # small enough that no output leaves FP16's range
            x = torch.randn(tokens, 768, device="cuda").half() * 0.02
            ids = [
                torch.rand(tokens, 512, device="cuda").topk(10).indices.int()
                for _ in range(8)
            ]
            ids[0][0, 3] = -1
            weights = torch.rand(tokens, 10, device="cuda")

            def run(i):
                return fused_moe_gguf(
                    x, w1, w2, weights, i, up_type, down_type, "relu2", False, 100.0
                )

            old, new = separate(lambda: run(ids[0])).float(), run(ids[0]).float()
            error = float((old - new).norm() / old.norm())
            assert new.isfinite().all() and error < 4e-2, (up_type, down_type, error)
            exact = "-"
            if tokens <= 2:
                want = exact_experts(
                    x, w1, w2, weights, ids[0], up_type, down_type, 100.0
                )
                off = [float((y - want).norm() / want.norm()) for y in (old, new)]
                assert off[1] < 2e-3, (up_type, down_type, off)
                exact = f"{off[0]:.1e} -> {off[1]:.1e}"
            t0 = separate(lambda: queued_us([lambda i=i: run(i) for i in ids], 5))
            t1 = queued_us([lambda i=i: run(i) for i in ids], 5)
            print(
                f"experts {up_type}/{down_type}, {tokens} tokens: {t0:.0f} -> {t1:.0f} us, "
                f"difference {error:.1e}, off from exact {exact}",
                flush=True,
            )


if __name__ == "__main__":
    torch.manual_seed(0)
    check_experts()
    check_group()
    check_streams()
    check_router()
    check_mat_vecs()
    print("merged steps ok")
