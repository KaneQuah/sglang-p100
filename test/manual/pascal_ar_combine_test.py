"""Pascal: custom all-reduce v2 1shot_push with the gated HC combine epilogue
(all_reduce_combine) vs the all-reduce then hc_combine_inj: bit-exactness and
latency in CUDA graphs.

    torchrun --nproc-per-node 2 test/manual/pascal_ar_combine_test.py
"""

import os
import time

import sglang.srt.pascal  # noqa: F401
import torch
import torch.distributed as dist

import sglang.srt.distributed.parallel_state as ps
from sglang.srt.runtime_context import get_parallel


def gtime(fn, n=20, reps=20):
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(n):
            fn()
    g.replay()
    torch.cuda.synchronize()
    dist.barrier()
    t = time.time()
    for _ in range(reps):
        g.replay()
    torch.cuda.synchronize()
    return (time.time() - t) / (n * reps) * 1e6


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
    from sglang.srt.pascal.hc_mix import hc_combine_inj

    dev = torch.device(f"cuda:{rank}")
    comm = CustomAllReduceV2(coord.cpu_group, dev, max_size=16 << 20)
    assert comm.pascal_combine
    H, hc = 2048, 4
    ok = True
    for M in (1, 2, 3, 4, 8, 16):
        g = torch.Generator(device=dev).manual_seed(1234 + rank)
        x = (torch.randn(M, H, device=dev, generator=g) * 3).half()
        g0 = torch.Generator(device=dev).manual_seed(99)  # same on both ranks
        res = torch.randn(M, hc * H, device=dev, generator=g0).half()
        inj = torch.randn(M, hc, device=dev, generator=g0) * 4
        ref = hc_combine_inj(comm.custom_all_reduce(x), res, inj, hc)
        f32 = x.float().clone()
        dist.all_reduce(f32, group=coord.device_group)
        a = 2 * torch.sigmoid(inj / hc)
        f32c = res.float().view(M, hc, H) + a[:, :, None] * f32[:, None, :]
        out = comm.all_reduce_combine(x, res, inj, hc)
        torch.cuda.synchronize()
        exact = torch.equal(out, ref)
        err = ((out.float().view(M, hc, H) - f32c).abs().max() / f32c.abs().max()).item()
        xg = x.clone()
        with comm.capture():
            t_ar = gtime(lambda: comm.custom_all_reduce(xg))
            t_sep = gtime(lambda: hc_combine_inj(comm.custom_all_reduce(xg), res, inj, hc))
            t_fused = gtime(lambda: comm.all_reduce_combine(xg, res, inj, hc))
        ok &= exact
        if rank == 0:
            print(
                f"M={M:3d} exact={exact} rel_err_vs_fp32={err:.2e} | us/call: ar {t_ar:5.1f}"
                f"  ar+combine {t_sep:5.1f}  fused {t_fused:5.1f}",
                flush=True,
            )
    # interleaved plain / fused calls of mixed sizes in one graph, many replays
    sizes = [1, 3, 2, 16, 1, 1, 7, 2, 5] * 4
    xs = [torch.full((m, H), (rank + 1) * (i % 7 + 1) / 8, device=dev).half() for i, m in enumerate(sizes)]
    rs = [torch.full((m, hc * H), 0.5, device=dev).half() for m in sizes]
    ij = [torch.zeros(m, hc, device=dev) for m in sizes]
    outs = []
    g = torch.cuda.CUDAGraph()
    with comm.capture():
        with torch.cuda.graph(g):
            for i, xx in enumerate(xs):
                outs.append(comm.all_reduce_combine(xx, rs[i], ij[i], hc) if i % 2 else comm.custom_all_reduce(xx))
    for _ in range(200):
        g.replay()
    torch.cuda.synchronize()
    good = True
    for i, (o, xx) in enumerate(zip(outs, xs)):
        s = (xx.float() * 3 / (rank + 1)).half()
        exp = (0.5 + s.float()).half().repeat(1, hc) if i % 2 else s  # a = 2 sigmoid(0) = 1
        good &= torch.equal(o, exp)
    ok &= good
    dist.barrier()
    if rank == 0:
        print(f"stress 200 x {len(sizes)} interleaved: {'OK' if good else 'BAD'}")
        print("ALL OK" if ok else "FAILURES")


if __name__ == "__main__":
    main()
