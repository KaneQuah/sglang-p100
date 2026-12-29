"""Inkling 2's experts (kernels/ops/moe/situ_moe_pascal.py) against PyTorch, with times.

Usage: SGLANG_PASCAL=1 CUDA_VISIBLE_DEVICES=0 python test/manual/pascal_situ_moe_test.py
Times are of the experts of one tensor parallel rank of two, at random routes, so the
weights are not in the L2.
"""

import torch

from sglang.kernels.ops.moe.situ_moe_pascal import (
    F16,
    NVFP4,
    _situ_moe_torch,
    pack_nvfp4,
    situ_moe,
)

HIDDEN, INTER, TOP_K, EXPERTS = 2304, 576, 8, 128


def make_matrix(kind: int, rows: int, columns: int):
    if kind == F16:
        weight = torch.randn(EXPERTS, rows, columns, device="cuda", dtype=torch.half)
        return weight.mul_(0.03), torch.ones(EXPERTS, device="cuda")
    shape = (EXPERTS, rows, columns // 64, 36)
    weight = torch.randint(0, 256, shape, dtype=torch.uint8, device="cuda")
    # E4M3 block scales, from subnormal to large
    weight[..., :4] = weight[..., :4] % 0x7C
    return pack_nvfp4(weight.flatten(-2)), torch.rand(
        EXPERTS, device="cuda"
    ) * 1e-4 + 1e-4


def routes(tokens: int):
    ids = torch.rand(tokens, EXPERTS, device="cuda").topk(TOP_K).indices.int()
    return torch.rand(tokens, TOP_K, device="cuda"), ids


def milliseconds(fn, laps: int) -> float:
    fn(0)
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for lap in range(laps):
        fn(lap)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / laps


def main() -> None:
    torch.manual_seed(0)
    for kind, name in ((NVFP4, "NVFP4"), (F16, "FP16")):
        matrices = (
            *make_matrix(kind, 2 * INTER, HIDDEN),
            *make_matrix(kind, HIDDEN, INTER),
        )
        row = 2 * INTER * matrices[0][0, 0].nbytes + HIDDEN * matrices[2][0, 0].nbytes
        for tokens in (1, 2, 4, 40, 41, 256, 1024):
            x = (torch.randn(tokens, HIDDEN, device="cuda") * 2).half()
            weights, ids = routes(tokens)
            ids[-1, 1] = -1
            got = situ_moe(x, *matrices, weights, ids, 4.0, 25.0).float()
            want = _situ_moe_torch(x.float(), *matrices, weights, ids, 4.0, 25.0)
            error = ((got - want).norm() / want.norm()).item()
            assert error < 3e-3, f"{name}, {tokens} tokens: {error}"
            laps = 50 if tokens <= 16 else 5
            many = [routes(tokens) for _ in range(laps)]
            time = milliseconds(
                lambda lap: situ_moe(x, *matrices, *many[lap], 4.0, 25.0), laps
            )
            rate = f", {row * TOP_K / time / 1e6:.0f} GB/s" if tokens == 1 else ""
            print(f"{name} {tokens:5d} tokens: error {error:.1e}, {time:.3f} ms{rate}")


if __name__ == "__main__":
    main()
