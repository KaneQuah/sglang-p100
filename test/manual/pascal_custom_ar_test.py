"""CustomAllReduceV2 over PCIe P2P on Pascal: correctness per message size,
eager and CUDA-graph, plus latency.

    torchrun --nproc-per-node 2 test/manual/pascal_custom_ar_test.py
"""

import os
import sys
import time

import sglang.srt.pascal  # noqa: F401
import torch
import torch.distributed as dist

import sglang.srt.distributed.parallel_state as ps
from sglang.srt.runtime_context import get_parallel


def main():
    rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="gloo")
    ps._WORLD = coord = ps.init_world_group(
        ranks=list(range(world)), local_rank=rank, backend="nccl"
    )
    get_parallel().override_permanently(world_group=coord)
    torch.cuda.set_stream(torch.cuda.Stream())
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    dev = torch.device(f"cuda:{rank}")
    comm = CustomAllReduceV2(coord.cpu_group, dev, max_size=16 << 20)
    assert not comm.disabled, "CustomAllReduceV2 disabled"
    sizes = [int(x) for x in sys.argv[1:]] or [
        2048, 4096, 2048 * 2, 2048 * 4, 2048 * 8, 2048 * 16, 2048 * 64,
        2048 * 256,  # > 64 KB is NCCL on Pascal unless SGLANG_PASCAL_CUSTOM_AR_MAX_KB
    ]
    ok = True
    for n in sizes:
        g = torch.Generator(device=dev).manual_seed(1234 + rank)
        x = torch.randn(n, device=dev, generator=g).half()
        ref = x.float().clone()
        dist.all_reduce(ref, group=coord.device_group)
        if not comm.should_custom_ar(x):
            if rank == 0:
                print(f"n={n:8d} ({n * 2 // 1024} KB): not custom", flush=True)
            continue
        out = comm.custom_all_reduce(x)
        torch.cuda.synchronize()
        err = (out.float() - ref).abs().max().item()
        # eager timing
        for _ in range(5):
            comm.custom_all_reduce(x)
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(100):
            comm.custom_all_reduce(x)
        torch.cuda.synchronize()
        eager_us = (time.time() - t) / 100 * 1e6
        # graph
        xg = x.clone()
        graph = torch.cuda.CUDAGraph()
        with comm.capture():
            with torch.cuda.graph(graph):
                outs = [comm.custom_all_reduce(xg) for _ in range(10)]
        graph.replay()
        torch.cuda.synchronize()
        gerr = max((o.float() - ref).abs().max().item() for o in outs)
        t = time.time()
        for _ in range(20):
            graph.replay()
        torch.cuda.synchronize()
        graph_us = (time.time() - t) / 200 * 1e6
        good = err < 0.05 and gerr < 0.05
        ok &= good
        if rank == 0:
            print(
                f"n={n:8d} ({n * 2 // 1024:5d} KB) eager err {err:.3g} {eager_us:7.1f} us"
                f" | graph err {gerr:.3g} {graph_us:7.1f} us {'OK' if good else 'BAD'}",
                flush=True,
            )
    dist.barrier()
    if rank == 0:
        print("ALL OK" if ok else "FAILURES")


if __name__ == "__main__":
    main()
