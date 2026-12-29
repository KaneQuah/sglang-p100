"""HiCache copies between a P100 and pinned RAM: every byte checked, then GB/s by number of blocks.

Usage: CUDA_VISIBLE_DEVICES=0 PAGE=64 python test/manual/pascal_hicache_copy_test.py (PAGE: tokens a page)
"""

import os
import time

import torch
from sglang.kernels.ops.kvcache.hicache import (
    can_use_hicache_jit_kernel,
    can_use_write_back_jit_kernel,
    transfer_hicache_all_layer_staged_lf_pf,
    transfer_hicache_one_layer,
)

LAYERS = 16
PAGE = int(os.environ.get("PAGE", "64"))
PAGES = 2048 // PAGE
TOKENS = PAGE * PAGES
QUOTAS = (1, 2, 4, 8, 16, 32)


def token_indices(pages: torch.Tensor) -> torch.Tensor:
    return (pages[:, None] * PAGE + torch.arange(PAGE)).flatten()


def seconds(fn, n: int = 5) -> float:
    fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / n


def check(dim: int) -> None:
    row_bytes = dim * 2
    assert can_use_hicache_jit_kernel(element_size=row_bytes, page_size=PAGE)
    assert can_use_write_back_jit_kernel(element_size=row_bytes)

    def device_layers(filled: bool) -> list[torch.Tensor]:
        shape = (2 * TOKENS, dim)
        if not filled:
            return [
                torch.zeros(shape, dtype=torch.float16, device="cuda")
                for _ in range(LAYERS)
            ]
        return [
            torch.randint(
                -(2**15), 2**15, shape, dtype=torch.int16, device="cuda"
            ).view(torch.float16)
            for _ in range(LAYERS)
        ]

    def host() -> torch.Tensor:
        return torch.zeros((2 * TOKENS, LAYERS, dim), dtype=torch.float16).pin_memory()

    def staging() -> torch.Tensor:
        return torch.empty((TOKENS, LAYERS, dim), dtype=torch.float16, device="cuda")

    def pointers(layers: list[torch.Tensor]) -> torch.Tensor:
        return torch.tensor(
            [t.data_ptr() for t in layers], dtype=torch.uint64, device="cuda"
        )

    k, v = device_layers(True), device_layers(True)
    host_k, host_v = host(), host()
    k_ptrs, v_ptrs, staging_k, staging_v = (
        pointers(k),
        pointers(v),
        staging(),
        staging(),
    )
    source = token_indices(torch.randperm(2 * PAGES)[:PAGES])
    middle = token_indices(torch.randperm(2 * PAGES)[:PAGES])
    target = token_indices(torch.randperm(2 * PAGES)[:PAGES])
    source_gpu, middle_gpu, target_gpu = source.cuda(), middle.cuda(), target.cuda()

    def save() -> None:
        transfer_hicache_all_layer_staged_lf_pf(
            k_ptrs,
            v_ptrs,
            source_gpu,
            middle,
            staging_k,
            staging_v,
            host_k,
            host_v,
            page_size=PAGE,
        )

    gigabytes = 2 * TOKENS * LAYERS * row_bytes / 1e9
    print(
        f"{row_bytes} B rows, card to RAM: {gigabytes / seconds(save):.1f} GB/s",
        flush=True,
    )
    for layer in range(LAYERS):
        for card, ram in ((k, host_k), (v, host_v)):
            saved = ram[middle, layer].view(torch.int16)
            assert torch.equal(saved, card[layer][source_gpu].cpu().view(torch.int16))

    for quota in QUOTAS:
        new_k, new_v = device_layers(False), device_layers(False)

        def load(new_k=new_k, new_v=new_v, quota=quota) -> None:
            for layer in range(LAYERS):
                transfer_hicache_one_layer(
                    new_k[layer], new_v[layer], target_gpu,
                    host_k[:, layer], host_v[:, layer], middle_gpu,
                    block_quota=quota, page_size=PAGE,
                )  # fmt: skip

        speed = gigabytes / seconds(load)
        untouched = torch.ones(2 * TOKENS, dtype=torch.bool, device="cuda")
        untouched[target_gpu] = False
        for old, new in ((k, new_k), (v, new_v)):
            for a, b in zip(old, new):
                assert torch.equal(
                    a[source_gpu].view(torch.int16), b[target_gpu].view(torch.int16)
                )
                assert not b[untouched].any()
        print(
            f"{row_bytes} B rows, RAM to card, {quota} blocks: {speed:.1f} GB/s",
            flush=True,
        )


if __name__ == "__main__":
    torch.manual_seed(0)
    for dim in (256, 512, 1024):
        check(dim)
    print("hicache copies ok")
