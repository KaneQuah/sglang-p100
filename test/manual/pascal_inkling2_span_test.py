"""Spans of a prompt's rows on a card: a short convolution made in spans gives what the whole one gives.

    python test/manual/pascal_inkling2_span_test.py
"""

import torch

from sglang.kernels.ops.mamba.inkling2_sconv import short_convolution

D, TAPS = 2304, 4


def main() -> None:
    torch.manual_seed(0)
    cuda = torch.device("cuda")
    for rows, half, first in ((1024, 512, 700), (1000, 512, 511), (2048, 1024, 1025)):
        # Two prompts in one chunk: the first goes on from a state, the second starts.
        x = torch.randn(rows, D, device=cuda).half()
        cache = torch.randn(4, TAPS - 1, D, device=cuda).half()
        metadata = dict(
            safe_idx=torch.tensor([2, 3], device=cuda),
            cache_mask=torch.tensor([True, False], device=cuda).view(-1, 1, 1),
            cu=torch.tensor([0, first, rows], device=cuda),
            si=(torch.arange(rows, device=cuda) >= first).int(),
        )
        weight = torch.randn(D, TAPS, device=cuda)
        whole = short_convolution(x, weight, cache, metadata)
        unfinished = x.clone()
        unfinished[half:] = float("nan")
        parts = []
        for span in (slice(0, half), slice(half, rows)):
            shifted = dict(
                metadata, cu=metadata["cu"] - span.start, si=metadata["si"][span]
            )
            parts.append(short_convolution(unfinished[span], weight, cache, shifted))
            unfinished[half:] = x[half:]
        assert torch.equal(torch.cat(parts), whole), (rows, half, first)
        print(f"convolution of {rows} rows in spans from {half}: the same", flush=True)


if __name__ == "__main__":
    main()
