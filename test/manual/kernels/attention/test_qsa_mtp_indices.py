"""The draft layer's index kernels against the torch code they replace (needs a CUDA card)."""

import types

import torch

from sglang.srt.layers.attention import qwen_sparse_attn_backend as qb

SLOTS, TOPK, TAIL = 9, 2048, 7


def _state():
    s = qb.QSAMTPSharedSparseIndices(
        layer_ids=[3, 40], num_requests=SLOTS, token_topk=TOPK, tail_width=TAIL, device="cuda"
    )
    s.indices.random_(0, 1000)
    return s


def _picked(rows, width):
    p = torch.randint(0, 100000, (rows, width), dtype=torch.int32, device="cuda")
    n = torch.randint(0, width + 1, (rows, 1), device="cuda")
    return torch.where(torch.arange(width, device="cuda") < n, p, -1)


def _capture(kernels, state, picked, lens, accept, req, seq_lens, front):
    qb._use_mtp_index_kernels = lambda _: kernels
    spec = types.SimpleNamespace(num_accept_tokens=accept, num_front_tokens=front, extend_seq_lens_tensor=lens)
    batch = types.SimpleNamespace(batch_size=len(lens), req_pool_indices=req, spec_info=spec)
    owner = types.SimpleNamespace(
        _mtp_shared_sparse_indices=state,
        _capture_extend_seq_lens=qb.QwenSparseAttnBackend._capture_extend_seq_lens,
    )
    meta = types.SimpleNamespace(get_seqlens_expanded=lambda: seq_lens)
    qb.QwenSparseAttnBackend._capture_mtp_sparse_indices_from_extend_lens(owner, picked, batch, meta, 40)


def test_same_as_torch():
    torch.manual_seed(0)
    for case in range(200):
        bs, window, front = int(torch.randint(1, 9, ())), int(torch.randint(1, 9, ())), case % 2
        dt = torch.int32 if case % 3 else torch.int64
        lens = torch.full((bs,), window + front, dtype=dt, device="cuda")
        if case % 5 == 0:
            lens[torch.randint(0, bs, ())] = 0
        accept = torch.randint(1, window + 1, (bs,), dtype=dt, device="cuda") if case % 4 else None
        req = (torch.randperm(SLOTS, device="cuda")[:bs]).to(dt)
        picked = _picked(max(int(lens.sum()), 1), TOPK + 3)
        seq = torch.randint(1, 100000, (picked.shape[0],), dtype=torch.int32, device="cuda")
        a, b = _state(), _state()
        b.indices.copy_(a.indices)
        _capture(False, a, picked, lens, accept, req, seq, front)
        _capture(True, b, picked, lens, accept, req, seq, front)
        # several requests may go to the trash row, in any order
        assert torch.equal(a.indices[:, :-1], b.indices[:, :-1])
        assert torch.equal(a.captured_len[:, :-1], b.captured_len[:, :-1])
        pos = b.captured_len[1, req.long()] + torch.randint(-2, TAIL + 2, (bs,), device="cuda")
        out = []
        for kernels in (False, True):
            qb._use_mtp_index_kernels = lambda _, k=kernels: k
            out.append(a.lookup(req, pos.to(dt), 40))
        assert torch.equal(out[0], out[1])


if __name__ == "__main__":
    test_same_as_torch()
    print("ok")
