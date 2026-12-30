"""NemoChonk's attention over keys and values in system RAM (layers/attention/sdsa_host_mqa.py) on a P100: writing
steps and prompt chunks against FP64 over the stored rows, with times and VRAM.

Usage: SGLANG_PASCAL=1 CUDA_VISIBLE_DEVICES=0 python test/manual/pascal_sdsa_host_test.py [--tokens 1048576]
One layer: 0.57 GB of RAM and 0.4 GB of VRAM for a million tokens; under a minute once the kernels are compiled.
"""

import argparse
import time
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention import sdsa_host_pascal as kernels
from sglang.srt.environ import envs
from sglang.srt.layers.attention.sdsa_host_mqa import HostSparseMQA
from sglang.srt.layers.attention.sdsa_triton_backend import indexer_scores
from sglang.srt.mem_cache.sdsa_kv_pool import HostSdsaTokenToKVPool

LAYER, TOPK = 0, 2048


def make_pool(tokens: int) -> HostSdsaTokenToKVPool:
    parallel = SimpleNamespace(tp_size=1)
    with patch("sglang.srt.runtime_context.get_parallel", return_value=parallel):
        return HostSdsaTokenToKVPool(
            size=tokens,
            dtype=torch.float16,
            page_size=1,
            head_num=1,
            head_dim=256,
            full_attention_layer_ids=[LAYER],
            device="cuda",
            mamba_pool=None,
            sdsa_index_head_dim=128,
        )


def stored(rows: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    """The values of 8- or 4-bit rows, FP64."""
    row = rows[slots, 0]
    scale = row[:, -16:].contiguous().view(torch.float16).double()
    if row.shape[1] == 272:
        values = row[:, :256].contiguous().view(torch.int8).double()
    else:
        packed = row[:, :128]
        values = torch.stack((packed & 15, packed >> 4), -1).flatten(1).double() - 8
    return (values.view(-1, 8, 32) * scale[..., None]).flatten(1)


def reference(mqa, q, index_q, index_w, n: int) -> torch.Tensor:
    slots = mqa.req_to_token[0, :n].long()
    index, scales = (x[slots] for x in mqa.pool.index(LAYER))
    score = torch.cat(
        [
            indexer_scores(index_q[None], index_w[None], a.float() * b.float()[:, None])
            for a, b in zip(index.split(65536), scales.split(65536))
        ],
        dim=-1,
    )[0]
    slots = slots[score.topk(min(TOPK, n)).indices]
    k, v = (stored(rows, slots) for rows in mqa.pool.rows(LAYER))
    return (q.double() @ k.T / 16).softmax(-1) @ v


def queries(rows: int):
    return (
        torch.randn(rows, 8, 256, device="cuda").half(),
        torch.randn(rows, 4, 128, device="cuda").half(),
        # Mostly positive weights, as real scores: all-negative rows would tie at zero.
        torch.randn(rows, 4, device="cuda").abs(),
    )


def timed_ms(fn, laps: int):
    out = fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(laps):
        fn()
    torch.cuda.synchronize()
    return out, (time.perf_counter() - start) / laps * 1e3


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=1 << 20)
    tokens = parser.parse_args().tokens
    torch.manual_seed(0)
    started = time.perf_counter()
    pool = make_pool(tokens)
    print(f"pool of {tokens} tokens in {time.perf_counter() - started:.1f} s")
    r2t = (torch.randperm(tokens, device="cuda") + 1).int()[None]
    mqa = HostSparseMQA(pool, r2t, TOPK, tokens)
    worst = 0.0
    for slots in r2t[0].split(65536):
        k, v = (torch.randn(len(slots), 256, device="cuda").half() for _ in "kv")
        index_k = torch.randn(len(slots), 128, device="cuda").half()
        mqa.put(LAYER, slots, k, v, index_k)
        some = slice(0, 2000)
        for want, rows in zip((k, v), pool.rows(LAYER)):
            error = stored(rows, slots[some].long()) - want[some].double()
            worst = max(worst, float(error.norm() / want[some].double().norm()))
    bits = envs.SGLANG_PASCAL_KV_HOST_BITS.get()
    print(f"stored rows of {bits} bits: off {worst:.4f}")
    assert worst < (0.01 if bits == 8 else 0.12)

    lengths = [n for n in (1, 2048, 2049, 50_000, 250_000, 1 << 20) if n <= tokens]
    for n in lengths:
        q, index_q, index_w = queries(1)
        requests = torch.zeros(1, dtype=torch.long, device="cuda")
        lens = torch.tensor([n], device="cuda")
        args = (LAYER, q, 1 / 16, index_q, index_w, requests, lens, n)
        out, ms = timed_ms(lambda: mqa.decode(*args), 20)
        _, select_ms = timed_ms(
            lambda: kernels.select(
                index_q, index_w, pool.index(LAYER), r2t, requests, lens, TOPK, n
            ),
            20,
        )
        want = reference(mqa, q[0], index_q[0], index_w[0], n)
        off = float((out[0].double() - want).norm() / want.norm())
        print(
            f"write at {n}: {ms:.2f} ms a layer ({select_ms:.2f} to select), off {off:.1e}",
            flush=True,
        )
        assert off < 2e-3 and int(mqa.tickets.abs().sum()) == 0

    for n in lengths[2:]:
        rows = min(1024, n)
        q, index_q, index_w = queries(rows)
        args = (LAYER, q, 1 / 16, index_q, index_w, [0], [n], [rows])
        torch.cuda.empty_cache()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        out, ms = timed_ms(lambda: mqa.extend(*args), 1)
        peak = (torch.cuda.max_memory_allocated() - before) >> 20
        _, select_ms = timed_ms(
            lambda: mqa._select_prompt(LAYER, index_q, index_w, 0, n), 1
        )
        off = 0.0
        for row in range(0, rows, 101):
            want = reference(
                mqa, q[row], index_q[row], index_w[row], n - rows + row + 1
            )
            off = max(off, float((out[row].double() - want).norm() / want.norm()))
        print(
            f"read {rows} at {n}: {ms:.0f} ms a layer ({select_ms:.0f} to select), scratch {peak} MiB, off {off:.1e}",
            flush=True,
        )
        assert off < 2e-3
    print("sdsa host ok")


if __name__ == "__main__":
    main()
