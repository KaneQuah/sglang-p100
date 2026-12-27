"""qsa_select_blocks against a stable sort of the same scores, and its time beside the torch chain.

Usage: python test_qsa_select_blocks.py   (needs the GPU)
"""

import torch

from sglang.kernels.ops.attention.qsa_select_blocks import (
    _module,
    can_select_blocks,
    qsa_select_blocks,
)
from sglang.srt.layers.attention.qsa.kernel import deterministic_qsa_topk
from sglang.srt.layers.attention.qsa.mqa import torch_qsa_mqa_prefill

HEADS, DIM, TOPK = 4, 128, 512
DEVICE = "cuda"


def _windows(*, rows, blocks, requests):
    """Row windows of a prompt chunk's tail: growing by one block every 4 rows."""
    per = blocks // requests
    row = torch.arange(rows, device=DEVICE)
    request = row * requests // rows
    back = (rows - 1 - row) // 4 % per
    starts = request * per
    return starts.int(), (starts + per - back).int()


def _reference(total, starts, ends):
    """[rows, TOPK] by stable descending sort: ties go to the lowest index."""
    out = torch.full((total.shape[0], TOPK), -1, dtype=torch.int32, device=DEVICE)
    for r in range(total.shape[0]):
        window = total[r, starts[r] : ends[r]]
        best = window.sort(descending=True, stable=True).indices[:TOPK].sort().values
        out[r, : best.numel()] = best.int()
    return out


def check_select(*, rows, blocks, requests, kind):
    scores = torch.randn(rows * HEADS, blocks, device=DEVICE)
    if kind == "mostly zero":
        scores -= 2.8
    elif kind == "few values":
        scores = (scores * 2).round()
    elif kind == "one value":
        scores = torch.ones_like(scores)
    elif kind == "outliers":
        scores[:, ::97] *= 1e6
    starts, ends = _windows(rows=rows, blocks=blocks, requests=requests)
    parts = scores.view(rows, HEADS, blocks).clamp_min(0)
    total = parts[:, 0] + parts[:, 1] + parts[:, 2] + parts[:, 3]
    want = _reference(total, starts, ends)
    got = torch.full_like(want, -7)
    _module().select(scores, starts, ends, got, HEADS, blocks)
    assert torch.equal(got, want), (rows, blocks, requests, kind)


def _us(fn, repeats):
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    fn()
    torch.cuda.synchronize()
    begin.record()
    for _ in range(repeats):
        fn()
    end.record()
    torch.cuda.synchronize()
    return begin.elapsed_time(end) * 1e3 / repeats


def check_chain(*, rows, blocks):
    q = torch.randn(rows, HEADS, DIM, device=DEVICE).half() * 0.1
    keys = torch.randn(blocks, 1, DIM, device=DEVICE).half() * 0.1
    starts, ends = _windows(rows=rows, blocks=blocks, requests=1)
    assert can_select_blocks(q, keys)

    def fused():
        return qsa_select_blocks(
            q, keys, row_starts=starts, row_ends=ends, topk=TOPK
        )

    def chain():
        scores = torch_qsa_mqa_prefill(q, keys, starts, ends)
        return deterministic_qsa_topk(scores, starts, ends - starts, TOPK)

    new, old = fused(), chain()
    picked = torch.zeros((2, rows, blocks + 1), dtype=torch.bool, device=DEVICE)
    for i, t in enumerate((new, old)):
        picked[i].scatter_(1, torch.where(t < 0, blocks, t).long(), True)
    differ = int((picked[0] ^ picked[1])[:, :blocks].sum()) // 2
    print(
        f"{rows} rows x {blocks} blocks: {differ} of {rows * TOPK} picks differ, "
        f"{_us(chain, 3):.0f} -> {_us(fused, 10):.0f} us",
        flush=True,
    )
    # Scores a rounding apart may swap at the cut.
    assert differ <= rows * TOPK * 1e-4


if __name__ == "__main__":
    torch.manual_seed(0)
    for blocks in (100, 513, 1024, 4096, 6144, 9000):
        for kind in ("normal", "mostly zero", "few values", "one value", "outliers"):
            check_select(rows=48, blocks=blocks, requests=1, kind=kind)
    check_select(rows=64, blocks=6000, requests=4, kind="normal")
    print("select ok", flush=True)
    for blocks in (1024, 3584, 6144, 15000, 30000):
        check_chain(rows=2048, blocks=blocks)
    print("chain ok")
