"""The merged steps of an Inkling 2 layer (kernels/ops/attention/inkling2_step_pascal.py) against
the separate PyTorch operations, with times.

Usage: SGLANG_PASCAL=1 CUDA_VISIBLE_DEVICES=0 python test/manual/pascal_inkling2_step_test.py
"""

import torch

from sglang.kernels.ops.attention import inkling2_step_pascal as step
from sglang.srt.models.inkling2_gguf import depth_mix, l2_clip, rms_normalize

D, RANK, HEADS, KV_HEADS, HEAD_DIM, REL_DIM, EXTENT = 2304, 64, 12, 4, 128, 16, 1024
EXPERTS, EPS, MIX_EPS = 128, 1e-5, 1e-6


def randn(*shape, scale=1.0, dtype=torch.float32):
    return (torch.randn(*shape, device="cuda") * scale).to(dtype)


def half(*shape, scale=1.0):
    return randn(*shape, scale=scale, dtype=torch.half)


def check(name: str, got: torch.Tensor, want: torch.Tensor) -> None:
    error = ((got.float() - want.float()).norm() / want.float().norm()).item()
    assert error < 1e-3, f"{name}: {error}"


def timed(name: str, fn) -> None:
    """Microseconds a launch of a queued row of them, so mostly without the CPU's share."""
    block = torch.randn(4096, 4096, device="cuda")
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    for _ in range(3):
        block = block @ block * 1e-3
    start.record()
    for _ in range(100):
        fn()
    end.record()
    torch.cuda.synchronize()
    print(f"{name}: {start.elapsed_time(end) * 10:.1f} us")


def conv_state(tokens: int) -> step.ConvState:
    """The last row is padding when there are several."""
    slots = torch.arange(3, 3 + tokens, device="cuda")
    if tokens > 1:
        slots[-1] = 0
    track = torch.arange(tokens, device="cuda") % 2 == 0
    return step.ConvState(slots, slots >= 0, track, slots + 10)


def convolve(x, weight, cache, state: step.ConvState, taps=None):
    out, after = torch.empty_like(x).float(), cache.clone()
    for t, slot in enumerate(state.slots.tolist()):
        past = cache[slot] if slot > 0 else torch.zeros_like(cache[0])
        window = torch.cat([past, x[t : t + 1]])
        if taps is None:
            weights, scale = weight.t(), 5**-0.5
        else:
            dynamic = taps[t].float().view(-1, step.TAPS).t()
            weights = weight + dynamic.repeat_interleave(HEAD_DIM, 1)
            weights, scale = weights.flip(0), 1 / 3
        out[t] = ((window.float() * weights).sum(0) + x[t].float()) * scale
        if slot > 0:
            after[slot] = window[1:]
            if state.track_mask[t]:
                after[slot + 10] = window[1:]
    return out, after


def test_mix(tokens: int, finished: int, queries: int, controllers: int) -> None:
    name = f"mix, {tokens} tokens, {finished} blocks, {queries} queries, {controllers} controllers"
    x, states = randn(tokens, D, scale=5), randn(tokens, step.MAX_STATES, D)
    delta, cache = half(tokens, D, scale=3), half(24, step.TAPS - 1, D)
    weight, state = randn(D, step.TAPS), conv_state(tokens)
    query = randn(queries, D) if queries else None
    norm = randn(max(queries, 1), D)
    bank, message_queries = randn(tokens, 2, D), randn(4, D)
    kwargs = {} if controllers else dict(norm=norm)
    if controllers:
        kwargs = dict(
            controllers=controllers, bank=bank, message_queries=message_queries
        )
    want, windows = convolve(delta, weight, cache, state)
    want += x

    def run():
        return step.inkling2_mix(
            x,
            states,
            finished,
            query,
            rank=RANK,
            mix_eps=MIX_EPS,
            norm_eps=EPS,
            delta=delta,
            conv_weight=weight,
            conv_cache=cache,
            conv_state=state,
            **kwargs,
        )

    mixed = run()
    check(name, mixed.x, want)
    assert torch.equal(cache, windows), name
    check(name, states[:, finished], rms_normalize(want, MIX_EPS))
    mixes = want[:, None]
    if queries:
        mixes = depth_mix(states[:, : finished + 1], query)
    if not controllers:
        check(name, mixed.out, rms_normalize(mixes, EPS) * norm)
        timed(name, run)
        return
    messages = depth_mix(bank, message_queries)
    check(name, mixed.messages, messages)
    messages = messages[:, :3] if controllers == 3 else messages[:, 3:]
    mixes = mixes.expand(tokens, controllers, D)
    down = [half(RANK, 2 * D, scale=0.02) for _ in range(controllers)]
    gain, forget = (
        [half(D, RANK, scale=0.1) for _ in range(controllers)] for _ in range(2)
    )
    table = [[w.data_ptr() for w in weights] for weights in (down, gain, forget)]
    table = torch.tensor(table, device="cuda")
    got = step.inkling2_control(mixed, table, RANK)
    pairs = torch.cat([rms_normalize(mixes, MIX_EPS), rms_normalize(messages, MIX_EPS)], -1)  # fmt: skip
    for c in range(controllers):
        hidden = pairs[:, c] @ down[c].float().t()
        g, f = ((hidden @ w[c].float().t()).tanh() for w in (gain, forget))
        check(name, got[:, c], mixes[:, c] - f * mixes[:, c] + g * messages[:, c])
    timed(name, run)
    timed("  its controllers", lambda: step.inkling2_control(mixed, table, RANK))


def test_heads(tokens: int, dynamic: bool) -> None:
    name = f"heads, {tokens} tokens, {'dynamic' if dynamic else 'static'} taps"
    size, columns = HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM
    q, k, v = (half(tokens, n, scale=4) for n in (size, columns, columns))
    rel, state = half(tokens, HEADS * REL_DIM, scale=3), conv_state(tokens)
    caches = [half(24, step.TAPS - 1, columns) for _ in range(2)]
    shape = (step.TAPS, columns) if dynamic else (columns, step.TAPS)
    weights = [randn(*shape) for _ in range(2)]
    taps = [half(tokens, KV_HEADS * step.TAPS) if dynamic else None for _ in range(2)]
    q_scale, rel_scale = randn(HEADS, HEAD_DIM), randn(HEADS, REL_DIM)
    rel_table = randn(EXTENT, REL_DIM)
    tau = torch.linspace(1, 2, tokens, device="cuda") if dynamic else None
    k_out, k_windows = convolve(k, weights[0], caches[0], state, taps[0])
    v_out, v_windows = convolve(v, weights[1], caches[1], state, taps[1])

    def run():
        return step.inkling2_heads(
            D,
            RANK,
            q,
            rel,
            k,
            v,
            tuple(taps) if dynamic else None,
            tuple(weights),
            tuple(caches),
            state,
            q_scale,
            rel_scale,
            rel_table,
            tau,
            qk_clip=22.627,
            rel_clip=8.0,
            value_eps=EPS,
        )

    got = run()
    scale = tau.view(-1, 1, 1) if dynamic else 1
    by_head = (tokens, -1, HEAD_DIM)
    want_q = l2_clip(q.float().view(by_head) * q_scale, 22.627) * scale
    want_rel = l2_clip(rel.float().view(tokens, HEADS, -1) * rel_scale, 8.0) * scale
    check(name, got[0], want_q.flatten(1))
    check(name, got[1], l2_clip(k_out.view(by_head), 22.627).flatten(1))
    check(name, got[2], rms_normalize(v_out.view(by_head), EPS).flatten(1))
    check(name, got[3], want_rel @ rel_table.t())
    assert torch.equal(caches[0], k_windows) and torch.equal(caches[1], v_windows)
    timed(name, run)


def test_dense(
    tokens: int, inputs: int, columns: int, normalize: bool, rows: list[int]
) -> None:
    name = f"dense, {tokens} tokens, {inputs} inputs, {sum(rows)} x {columns}"
    matrices = [(half(n, columns, scale=0.02), i % inputs) for i, n in enumerate(rows)]
    table = step.inkling2_dense_table(matrices)
    norm = randn(inputs, columns) if normalize else None
    x = randn(tokens, inputs, columns, scale=3)
    want = rms_normalize(x, EPS) * norm if normalize else x.half().float()
    x = x if normalize else x.half()

    def run():
        return step.inkling2_dense(x, table, norm, EPS)

    parts = [want[:, i] @ weight.float().t() for weight, i in matrices]
    check(name, run(), torch.cat(parts, 1))
    timed(name, run)


def test_router(tokens: int, normalize: bool) -> None:
    name = f"router, {tokens} tokens, {'fp32' if normalize else 'fp16'}"
    gate, norm = randn(EXPERTS, D), randn(D) if normalize else None
    x = randn(tokens, D, scale=3)
    want = rms_normalize(x, EPS) * norm if normalize else x.half().float()
    x = x if normalize else x.half()

    def run():
        return step.inkling2_router(x, gate, RANK, norm, EPS)

    out, logits = run()
    check(name, out, want)
    check(name, logits, want @ gate.t())
    timed(name, run)


def main() -> None:
    torch.manual_seed(0)
    for tokens in (1, 4):
        for case in ((0, 0, 0), (2, 1, 0), (4, 3, 0), (2, 1, 3), (3, 3, 3), (3, 1, 1)):
            test_mix(tokens, *case)
        for flag in (False, True):
            test_heads(tokens, flag)
            test_router(tokens, flag)
        test_dense(tokens, 3, D, True, [1536, 1536, 192, 512, 512, 12])
        test_dense(tokens, 1, 1536, False, [D])
        test_dense(tokens, 1, D, False, [100_512])  # a card's half of the output layer


if __name__ == "__main__":
    main()
