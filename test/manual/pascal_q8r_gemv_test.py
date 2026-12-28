"""Q8_0R mat-vec launches for 1-16 rows of x against exact products, one to four weights sharing x.

Usage: CUDA_VISIBLE_DEVICES=0 python test/manual/pascal_q8r_gemv_test.py
"""

import torch

from sglang.srt.pascal.sgl_kernel_shim import _q8r_cuda

MAX_ERROR = 7e-4  # rms over a row of x, all weights; fp16 output alone rounds to 2e-4
MAX_WORST = 5e-3  # one value, in units of the outputs' rms; an outlier's row counts by its own rms


def make_weight(rows: int, K: int) -> torch.Tensor:
    row_bytes = (K + K // 16 + 15) // 16 * 16
    w = torch.zeros((rows, row_bytes), dtype=torch.uint8, device="cuda")
    w[:, :K].random_(0, 256)
    scale = torch.rand(rows, K // 32, device="cuda") * 4e-3 + 1e-3
    w[:, K : K + K // 16] = scale.half().view(torch.uint8)
    return w


def exact(w: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    K = x.shape[1]
    scale = w[:, K : K + K // 16].contiguous().view(torch.float16).double()
    dense = w[:, :K].view(torch.int8).double() * scale.repeat_interleave(32, 1)
    return x.double() @ dense.T


def us(fn, n: int = 200) -> float:
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    fn()
    torch.cuda.synchronize()
    start.record()
    for _ in range(n):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1e3 / n


def check(rows: tuple[int, ...], M: int, spike: float, K: int = 2048) -> None:
    weights = [make_weight(r, K) for r in rows]
    x = torch.randn(M, K, device="cuda")
    x[:, 7] *= spike
    x = x.half()
    # x and the outputs as slices: every stride differs from the row length
    wide = torch.zeros((M, K + 64), dtype=torch.float16, device="cuda")
    wide[:, :K] = x
    got = (
        [_q8r_cuda.gemv(weights[0], wide[:, :K], rows[0])]
        if len(rows) == 1
        else _q8r_cuda.gemv_multi(wide[:, :K], weights, rows)
    )
    # over all weights together: a relative error over a weight of 7 rows is mostly chance
    ref = torch.cat([exact(w, x) for w in weights], dim=1)
    diff = torch.cat(got, dim=1).double() - ref
    rms = ref.pow(2).mean(dim=1, keepdim=True).sqrt()
    error = float((diff / rms).pow(2).mean(dim=1).sqrt().max())
    worst = float((diff / rms).abs().max())
    t = us(
        (lambda: _q8r_cuda.gemv(weights[0], x, rows[0]))
        if len(rows) == 1
        else (lambda: _q8r_cuda.gemv_multi(x, weights, rows))
    )
    print(f"{K} columns, {rows} rows, {M} x, spike {spike:g}: error {error:.1e}, worst value {worst:.1e}, {t:.1f} us", flush=True)
    assert error < MAX_ERROR and worst < MAX_WORST


if __name__ == "__main__":
    torch.manual_seed(0)
    for rows in ((4608, 1568), (4608,), (2048,), (6144,), (1024,), (300, 7, 1111, 640)):
        for M in (1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 16):
            check(rows, M, 1.0)
        check(rows, 4, 500.0)
    # Gemma 4: 26B down_proj on one of two cards, E4B, 26B; 5120 takes the general kernels
    for K, rows in (
        (1056, (2816,)),
        (2560, (65536,)),
        (2816, (65536,)),
        (2816, (4096, 512, 512)),
        (2816, (1056, 1056)),
        (5120, (2560,)),
    ):
        for M in (1, 2, 3, 4, 8, 13, 16):
            check(rows, M, 1.0, K)
    print("q8r gemv ok")
