"""Merged decode kernels (pascal/merged_steps.py) against the separate operations, with times.

Usage: SGLANG_PASCAL=1 CUDA_VISIBLE_DEVICES=0 python test/manual/pascal_merged_steps_test.py
Times are of a step that walks over 64 MB of weights, so that none are in the 4 MB L2.
"""

import time

import torch
import torch.nn.functional as F

from sglang.kernels.ops.gemm import gguf_l8_multi_mv as mv
from sglang.kernels.ops.gemm.fp32_mv import fp32_mv
from sglang.kernels.ops.layernorm.layer_norm_fp16 import layer_norm_fp16
from sglang.kernels.ops.layernorm.stream_residual import (
    rms_norm_fp16,
    stream_residual,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.sdsa_triton_backend import (
    TokenSparseMQA,
    indexer_scores,
)
from sglang.srt.layers.quantization.gguf import fused_moe_gguf
from sglang.srt.models.nemochonk import route_score_space
from sglang.srt.models.nemotron_shortcut import clamped_relu2
from sglang.srt.pascal.sgl_kernel_shim import _gguf_kernels

COLD_BYTES = 64 << 20


def make_weight(qtype: int, rows: int, cols: int, scale: float = 0.01) -> torch.Tensor:
    if qtype == 1:
        return torch.randn(rows, cols, device="cuda", dtype=torch.float16)
    size = mv.ROW_BYTES[qtype]
    w = torch.randint(
        0, 256, (rows, cols // 256, size), dtype=torch.uint8, device="cuda"
    )
    scale = torch.tensor([scale], dtype=torch.float16, device="cuda").view(torch.uint8)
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
    print("type  cols  rows  M  off  separate us  ahead us")
    for qtype in (16, 17, 18, 20, 21, 22, 23, 12):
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
                error = float((old.float() - new.float()).norm() / old.float().norm())
                if qtype in (12, 20):  # their separate kernel is the less exact one
                    dense = _gguf_kernels.dequantize(
                        w, qtype, rows, cols, torch.float32
                    )
                    ref = x.double() @ dense.double().T
                    error = float((new - ref).norm() / ref.norm())
                assert new.isfinite().all() and error < 1e-3, (qtype, cols, rows, error)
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
                    f"{qtype:4} {cols:5} {rows:5} {tokens:2}  {error:.1e} {times}",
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
        error = float((old - new).norm() / old.norm())
        assert error < 1e-2, error  # Q4_K, as above
    before = separate(lambda: queued_us([lambda a=a: apart(a) for a in layers]))
    after = queued_us([lambda t=t: mv.gguf_l8_multi_mv(x, t, rows) for t in tables])
    print(
        f"GDP projections of one layer: {before:.1f} us apart, {after:.1f} us in one launch"
    )

    w = make_weight(23, 2048, 3072)
    table = mv.matrix_table([(w, 23, 2048)], 3072)
    # Up values of 0.65 clamps RMS. Far above the clamp, a rounding error of a row's largest products
    # flips rows near 0 between 0 and clamp^2, which says nothing about the kernel.
    for clamp, scale in ((4.0, 0.004), (100.0, 0.1)):
        up = separate(lambda: _gguf_kernels.matmul(w, x * scale, 23, 2048))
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
        f"routed norm: {t0:.1f} -> {
            queued_us([lambda: rms_norm_fp16(x, norm, one, 1e-5)]):.1f} us"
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
                f"router top-k: {separate(lambda: queued_us([route])):.1f} -> {
                    queued_us([route]):.1f} us"
            )
            t0 = queued_us([lambda g=g: x.float() @ g.T for g in gates])
            print(
                f"router logits: {t0:.1f} -> {
                    queued_us([lambda g=g: fp32_mv(x, g) for g in gates]):.1f} us"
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


def check_experts_prefill() -> None:
    """The grouped kernel against exact products, the per-route kernel and one matmul per expert."""
    from sglang.kernels.ops.moe.gguf_l8_relu2_moe import gguf_l8_relu2_moe
    from sglang.kernels.ops.moe.gguf_relu2_moe_prefill import gguf_relu2_moe_prefill

    timed = ((21, 18), (18, 22), (22, 17), (17, 16))
    others = ((18, 18), (22, 18), (18, 17), (21, 22), (21, 21))
    for up_type, down_type in timed + others:
        w1 = make_weight(up_type, 512 * 2048, 768).view(512, 2048, -1)
        w2 = make_weight(down_type, 512 * 768, 2048).view(512, 768, -1)
        liked = torch.randn(512, device="cuda")  # experts are not equally popular
        lengths = (3, 65, 128, 256, 512, 1024, 2500)
        for tokens in lengths if (up_type, down_type) in timed else (3, 1024):
            x = torch.randn(tokens, 768, device="cuda").half() * 0.02
            ids = (
                (torch.randn(tokens, 512, device="cuda") + liked).topk(10).indices.int()
            )
            ids[0, 3] = ids[2] = -1
            weights = torch.rand(tokens, 10, device="cuda")

            def run(fn):
                args = (up_type, down_type, 100.0, torch.empty_like(x))
                return fn(x, w1, w2, weights, ids, *args)

            def by_expert():
                return fused_moe_gguf(
                    x, w1, w2, weights, ids, up_type, down_type, "relu2", False, 100.0
                )

            new = run(gguf_relu2_moe_prefill)
            want = run(gguf_l8_relu2_moe).float()
            if tokens == 3:
                want = exact_experts(x, w1, w2, weights, ids, up_type, down_type, 100.0)
            assert new.isfinite().all() and not new[2].any()
            error = float((new - want).norm() / want.norm())
            assert error < 5e-3, (up_type, down_type, tokens, error)
            times = [
                queued_us([lambda: run(gguf_relu2_moe_prefill)], 5),
                queued_us([lambda: run(gguf_l8_relu2_moe)], 5),
            ]
            if tokens > 64:
                times.append(separate(lambda: queued_us([by_expert], 2)))
            print(
                f"experts {up_type}/{down_type}, {tokens} tokens: grouped, per route, per expert "
                f"{' '.join(f'{t:.0f}' for t in times)} us, off {error:.1e}",
                flush=True,
            )


def check_experts_prefill_range() -> None:
    """Activations as large as NemoChonk's on real text: up to 16.2, at most 3.5 RMS a chunk."""
    from sglang.kernels.ops.moe.gguf_l8_relu2_moe import gguf_l8_relu2_moe
    from sglang.kernels.ops.moe.gguf_relu2_moe_prefill import gguf_relu2_moe_prefill

    tokens = 1024
    w1 = make_weight(21, 512 * 2048, 768, 0.001).view(512, 2048, -1)
    w2 = make_weight(18, 512 * 768, 2048, 0.001).view(512, 768, -1)
    x = (torch.randn(tokens, 768, device="cuda") * 3.5).clamp(-16.2, 16.2).half()
    x[::7, 5] = 16.2
    ids = torch.rand(tokens, 512, device="cuda").topk(10).indices.int()
    weights = torch.rand(tokens, 10, device="cuda") / 10
    outs = [
        fn(x, w1, w2, weights, ids, 21, 18, 100.0, torch.empty_like(x)).float()
        for fn in (gguf_relu2_moe_prefill, gguf_l8_relu2_moe)
    ]
    error = float((outs[0] - outs[1]).norm() / outs[1].norm())
    top = float(outs[1].abs().max())
    assert outs[0].isfinite().all() and top > 100 and error < 5e-3, (error, top)
    print(
        f"grouped experts, inputs up to 16.2, outputs up to {top:.0f}: off {error:.1e}"
    )


def check_experts_in_ram() -> None:
    """Experts in pinned RAM: through 128 VRAM slots in pieces, and read in place."""
    from sglang.srt.pascal import host_experts

    up_type, down_type = 21, 18
    w1 = make_weight(up_type, 512 * 2048, 768).view(512, 2048, -1)
    w2 = make_weight(down_type, 512 * 768, 2048).view(512, 768, -1)
    mapped, pinned = [], []
    for w in (w1, w2):
        mapped.append(host_experts.to_host_mapped(w))
        pinned.append(host_experts._backings[-1])
    for tokens in (30, 100, 1024, 2048):
        for kind in ("few experts", "all experts"):
            x = torch.randn(tokens, 768, device="cuda").half() * 0.02
            liked = torch.randn(512, device="cuda") * (8 if kind[0] == "f" else 0.3)
            noise = torch.randn(tokens, 512, device="cuda")
            ids = (noise + liked).topk(10).indices.int()
            ids[2] = -1
            weights = torch.rand(tokens, 10, device="cuda")

            def run(w1, w2, ids, in_ram=False):
                return fused_moe_gguf(
                    x, w1, w2, weights, ids, up_type, down_type, "relu2", False, 100.0,
                    in_host_memory=in_ram,
                )  # fmt: skip

            want = run(w1, w2, ids).float()
            times = []
            for _ in range(3):
                slots = host_experts.ExpertSlots(mapped, 128, pinned)
                torch.cuda.synchronize()
                start = time.perf_counter()
                got = slots.run_in_pieces(run, ids)
                torch.cuda.synchronize()
                times.append((time.perf_counter() - start) * 1e3)
            error = float((got - want).norm() / want.norm())
            assert got.isfinite().all() and error < 3e-3, (tokens, kind, error)
            start = time.perf_counter()
            run(*mapped, ids, True)
            torch.cuda.synchronize()
            old = (time.perf_counter() - start) * 1e3
            print(
                f"experts in RAM, {tokens} tokens, {int(ids[ids >= 0].unique().numel())} experts: "
                f"in place {old:.0f} ms, in pieces {min(times):.0f} ms, off {error:.1e}",
                flush=True,
            )


def check_layer_norm() -> None:
    for dim in (128, 3072):
        x = torch.randn(3, dim, device="cuda").half() * 3 + 0.5
        w, b = (torch.randn(dim, device="cuda") for _ in "wb")
        want = F.layer_norm(x.float(), (dim,), w, b, 1e-5)
        got = layer_norm_fp16(x, w, b, 1e-5)
        error = float((got.float() - want).norm() / want.norm())
        assert error < 1e-3, (dim, error)
        one = x[:1]
        t0 = queued_us([lambda: F.layer_norm(one.float(), (dim,), w, b, 1e-5).half()])
        t1 = queued_us([lambda: layer_norm_fp16(one, w, b, 1e-5)])
        print(f"layer norm {dim}: {t0:.1f} -> {t1:.1f} us, off {error:.1e}", flush=True)


def check_sparse_mqa(slots: int = 20480, topk: int = 2048) -> None:
    """Contexts below, at and above topk, full ones, and scores with many ties."""
    keys, values = (
        torch.randn(slots, 1, 256, device="cuda", dtype=torch.float16) for _ in "kv"
    )
    index_keys = torch.randn(slots, 128, device="cuda", dtype=torch.float16)
    width = 8192
    r2t = torch.stack(
        [torch.randperm(slots, device="cuda")[:width].int() for _ in range(4)]
    )
    mqa = TokenSparseMQA(r2t, topk, width)
    scale = 256**-0.5
    for name, lens in (
        ("one row", [1]),
        ("one row", [126]),
        ("one row", [2048]),
        ("one row", [2049]),
        ("one row", [4100]),
        ("one row", [8192]),
        ("four rows", [8192, 5, 3000, 2048]),
        ("ties", [8192]),
        ("ties", [6001]),
    ):
        rows = len(lens)
        q = torch.randn(rows, 8, 256, device="cuda", dtype=torch.float16)
        index_q = torch.randn(rows, 4, 128, device="cuda", dtype=torch.float16)
        index_w = torch.randn(rows, 4, device="cuda")
        cache = index_keys
        if (
            name == "ties"
        ):  # 1 in 8 keys scores, the rest are zero: the boundary is a tie
            cache = index_keys * (torch.rand(slots, 1, device="cuda") < 0.125)
            index_w = index_w.abs()
        requests = torch.arange(rows, device="cuda").flip(0)
        seq_lens = torch.tensor(lens, device="cuda")
        caches = (keys, values, cache)

        def run():
            return mqa.decode(
                q, scale, index_q, index_w, caches, requests, seq_lens, width
            )

        new = run()
        assert int(mqa.tickets.abs().sum()) == 0
        # FP64 over the keys that a stable sort picks: ties go to the earlier positions.
        want = torch.empty(rows, 8, 256, device="cuda", dtype=torch.float64)
        for r, n in enumerate(lens):
            slot = r2t[requests[r], :n].long()
            score = indexer_scores(index_q[r : r + 1], index_w[r : r + 1], cache[slot])
            best = score[0].sort(descending=True, stable=True).indices[:topk]
            k, v = (c[slot[best], 0].double() for c in (keys, values))
            want[r] = (q[r].double() @ k.T * scale).softmax(-1) @ v
        error = float((new.double() - want).norm() / want.norm())
        assert error < 2e-3, (name, lens, error)
        off = "-"
        if name != "ties":  # the separate path may take other ones of equal keys
            old = separate(run)
            off = f"{float((old.double() - want).norm() / want.norm()):.1e}"
        assert torch.equal(new, run()), "not repeatable"
        t0, t1 = separate(lambda: queued_us([run])), queued_us([run])
        print(
            f"sparse mqa, {name} {lens}: {t0:.0f} -> {t1:.0f} us, off {off} -> {error:.1e}",
            flush=True,
        )


def check_sparse_mqa_prompt(slots: int = 20480, topk: int = 2048) -> None:
    """Prompt chunks past topk keys (TokenSparseMQA.extend): every 97th row against FP64."""
    keys, values = (
        torch.randn(slots, 1, 256, device="cuda", dtype=torch.float16) for _ in "kv"
    )
    index_keys = torch.randn(slots, 128, device="cuda", dtype=torch.float16)
    r2t = torch.randperm(slots, device="cuda")[None, :16384].int()
    mqa = TokenSparseMQA(r2t, topk, 16384)
    scale = 256**-0.5
    for total in (2500, 3072, 4096, 8192, 16384):
        rows = 1024
        q = torch.randn(rows, 8, 256, device="cuda", dtype=torch.float16)
        index_q = torch.randn(rows, 4, 128, device="cuda", dtype=torch.float16)
        index_w = torch.randn(rows, 4, device="cuda")
        caches = (keys, values, index_keys)

        def run():
            return mqa.extend(q, scale, index_q, index_w, caches, [0], [total], [rows])

        torch.cuda.empty_cache()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        new = run()
        peak = (torch.cuda.max_memory_allocated() - before) >> 20
        off, size = 0.0, 0.0
        for row in range(0, rows, 97):
            slot = r2t[0, : total - rows + row + 1].long()
            score = indexer_scores(
                index_q[row : row + 1], index_w[row : row + 1], index_keys[slot]
            )
            best = score[0].topk(min(topk, len(slot))).indices
            k, v = (c[slot[best], 0].double() for c in (keys, values))
            want = (q[row].double() @ k.T * scale).softmax(-1) @ v
            off += float((new[row].double() - want).square().sum())
            size += float(want.square().sum())
        error = (off / size) ** 0.5
        assert new.isfinite().all() and error < 2e-3, (total, error)
        print(
            f"sparse mqa, {rows} prompt tokens of {total}: {queued_us([run], 3) / 1e3:.1f} ms, "
            f"scratch {peak} MiB, off {error:.1e}",
            flush=True,
        )


if __name__ == "__main__":
    torch.manual_seed(0)
    check_experts()
    check_experts_prefill()
    check_experts_prefill_range()
    check_experts_in_ram()
    check_group()
    check_streams()
    check_router()
    check_layer_norm()
    check_sparse_mqa()
    check_sparse_mqa_prompt()
    check_mat_vecs()
    print("merged steps ok")
