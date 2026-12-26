"""Two cards: the draft head's token and probability against torch over the same ids, and the
int64 exchange.

torchrun --nproc-per-node 2 test_pascal_draft_head.py  (SGLANG_PASCAL_HOST_AR=1 for the host path)
"""

import os
import types

import torch
import torch.distributed as dist

from sglang.srt.distributed.device_communicators.pascal_host_ar import (
    create_pascal_host_all_reduce,
)
from sglang.srt.pascal import draft_head as dh

WIDTH, SHARD = 256, 124160


class _Group:
    def __init__(self, rank):
        self.world_size, self.rank_in_group, self.ranks = 2, rank, [0, 1]
        self.cpu_group = dist.new_group([0, 1], backend="gloo")
        self.host = create_pascal_host_all_reduce(
            group=self.cpu_group, device=torch.device("cuda", rank), group_name="test"
        )

    def all_gather_into_tensor(self, out, inp):
        if self.host is not None and self.host.should_gather(inp):
            self.host.all_gather_into(out, inp)
        else:
            dist.all_gather_into_tensor(out, inp)


class _Dense:
    def apply(self, layer, x, bias=None):
        return x @ layer._parameters["qweight"].T


def _head(rank):
    w = torch.randn(2 * SHARD, WIDTH, generator=torch.Generator().manual_seed(1)).half()
    w[60000:60100] = w[100:200]  # equal scores on both cards: the lower id wins
    head = torch.nn.Module()
    mine = w[rank * SHARD : (rank + 1) * SHARD].cuda()
    head.register_parameter("qweight", torch.nn.Parameter(mine, requires_grad=False))
    head.quant_method, head.num_embeddings = _Dense(), 2 * SHARD
    return head, w


def main():
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    torch.cuda.set_device(rank)
    group = _Group(rank)
    head, w = _head(rank)
    cut = dh.draft_head(head, tp_group=group, greedy=True)
    n = cut.quant_method.vocab
    # In two halves, as the cards multiply: equal rows then give equal scores.
    halves = [half.cuda().T for half in w[:n].chunk(2)]
    bad, off = 0, 0.0
    for step in range(400):
        rows = 1 + step % 8
        x = torch.randn(rows, WIDTH, generator=torch.Generator().manual_seed(step))
        x[0] = w[100 + step % 100] * (2 if step % 2 else 0.1)  # best score 512 or 26
        x = x.half().cuda()
        got = cut.quant_method.apply(cut, x).argmax(-1)
        want = torch.cat([x @ half for half in halves], -1).float()
        probs = want.softmax(-1).amax(-1)
        in_range = want.amax(-1) < 80
        error = (cut.quant_method.probs[:rows] - probs).abs() * in_range
        off = max(off, float(error.max()))
        want = torch.where(want == want.amax(-1, keepdim=True), 1, 0).argmax(-1)
        bad += int((got != want).sum())
    keys = torch.randint(-(2**62), 2**62, (3, 24), device="cuda") + rank
    out = torch.empty(2 * keys.numel(), dtype=torch.int64, device="cuda")
    ref = torch.empty_like(out)
    for _ in range(200):
        group.all_gather_into_tensor(out, keys.view(-1))
        dist.all_gather_into_tensor(ref, keys.view(-1))
        bad += int((out != ref).sum())
        keys = keys * 3 + rank
    print(f"rank {rank}: scored ids {n}, host path {group.host is not None}, wrong: {bad}, "
          f"largest probability error {off:.1e}", flush=True)
    assert bad == 0 and off < 1e-3
    os._exit(0)


if __name__ == "__main__":
    main()
