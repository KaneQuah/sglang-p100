"""Two cards: values and speed of the host exchange, alone and beside matrix work, against NCCL.

torchrun --nproc-per-node 2 test_pascal_host_exchange.py
"""

import os
import time

import torch
import torch.distributed as dist

from sglang.srt.pascal.host_exchange import HostExchange


def _pattern(rank, step, rows):
    x = torch.arange(rows * 2048, dtype=torch.int32, device="cuda")
    return ((x * 7 + step * 131 + rank * 977) % 2039).to(torch.float16).view(rows, 2048)


def _receive(ex, rows):
    return ex.receive(ex.reserve(rows=[rows], width=2048, dtype=torch.float16))[0]


def _timed(fn, n=20):
    dist.barrier()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1e3


def main():
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    torch.cuda.set_device(rank)
    group = dist.new_group([0, 1], backend="gloo")
    ex = HostExchange(group=group, rank=rank, device=torch.device("cuda", rank))
    bad = 0
    for step in range(300):
        rows = [1024, 2048, 96, 1, 8192, 512][step % 6]
        ex.send(_pattern(rank, step, rows))
        got = _receive(ex, rows).get()
        bad += int((got != _pattern(1 - rank, step, rows)).sum())
    say = lambda *a: print(*a, flush=True) if rank == 0 else None
    print(f"rank {rank}: wrong values {bad}", flush=True)
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    b = torch.empty_like(a)

    def work():
        torch.mm(a, a, out=b)

    alone = _timed(work)
    for rows in (512, 1024, 2048):
        x, whole = _pattern(rank, 1, rows), _pattern(rank, 1, 2 * rows)

        def swap():
            ex.send(x)
            _receive(ex, rows).get()

        def both():
            ex.send(x)
            coming = _receive(ex, rows)
            work()
            coming.get()

        def nccl_both():
            w = dist.all_reduce(whole, async_op=True)
            work()
            w.wait()

        say(
            f"{rows} rows each way: swap {_timed(swap):.2f} ms; all-reduce of {2 * rows} rows"
            f" {_timed(lambda: dist.all_reduce(whole)):.2f}; work {alone:.2f}, with swap {_timed(both):.2f},"
            f" with all-reduce {_timed(nccl_both):.2f}"
        ) if rank == 0 else [_timed(swap), _timed(lambda: dist.all_reduce(whole)), _timed(both), _timed(nccl_both)]
    assert bad == 0
    os._exit(0)


if __name__ == "__main__":
    main()
