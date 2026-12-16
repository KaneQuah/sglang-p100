"""Mixed chunked prefill on QSA: a decode tail that completes a block pools the keys
left in the pending ring by earlier forwards with its own, so mixed and decode steps in
any order must build the same compressed-key cache as one full extend per request."""

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer
from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

RATIO, DIM, PAGE, REQS, LEN = 4, 8, 16, 4, 128


class _Pool:
    qsa_compress_ratio = RATIO
    qsa_block_topk = 512
    qsa_compressed_page_size = PAGE // RATIO
    index_state_dtype = torch.float32

    def __init__(self, ring_size=RATIO):
        self.qsa_ring_size = ring_size
        self.ring = torch.full((REQS * ring_size, 1, DIM), torch.nan)
        self.qsa_rope_position_buffer = torch.zeros(
            REQS * ring_size, 3, dtype=torch.long
        )
        self.compressed = torch.zeros(REQS * LEN // RATIO, 1, DIM)

    def get_qsa_key_state_buffer(self, layer_id):
        return self.ring

    def set_qsa_key_state_buffer(self, layer_id, loc, token_k):
        self.ring[loc.long()] = token_k

    def set_qsa_rope_position_buffer(self, loc, positions):
        self.qsa_rope_position_buffer[loc.long()] = positions[:, None].expand(-1, 3)

    def set_qsa_compressed_k_buffer(self, layer_id, loc, keys):
        self.compressed[loc.long()] = keys


class _Harness:
    """The backend's metadata plus the indexer's key-state update, on CPU."""

    def __init__(self, keys, ring_size=RATIO):
        self.keys, self.pool = keys, _Pool(ring_size)
        backend = object.__new__(QwenSparseAttnBackend)
        backend.device = torch.device("cpu")
        backend.token_to_kv_pool = self.pool
        backend.compress_ratio = RATIO
        backend.req_to_token = torch.arange(REQS * LEN).view(REQS, LEN)
        backend.qsa_profile = None
        backend._fused_kv_pool_eligible = False
        backend._mtp_shared_sparse_indices = None
        self.backend = backend
        indexer = object.__new__(QSAIndexer)
        torch.nn.Module.__init__(indexer)
        indexer.layer_id, indexer.compress_ratio = 0, RATIO
        indexer.rotary_emb = SimpleNamespace(mrope_section=None)
        indexer._use_fused_compress = lambda pool: False
        # Keep the group's RoPE coordinate visible in the stored key.
        indexer.normalize_compressed_keys = lambda k, pos: k + pos[:, None, None]
        self.indexer = indexer

    def step(self, rows, mode, mixed=False, spec_info=None):
        """rows: (request, prefix, extend) in batch order."""
        ext = torch.tensor([e for _, _, e in rows])
        lens = torch.tensor([p + e for _, p, e in rows])
        positions = torch.cat([torch.arange(p, p + e) for _, p, e in rows])
        batch = SimpleNamespace(
            forward_mode=mode,
            eager_mixed_as_extend=mixed,
            seq_lens=lens,
            seq_lens_cpu=lens,
            extend_seq_lens=ext,
            extend_seq_lens_cpu=ext.tolist(),
            req_pool_indices=torch.tensor([r for r, _, _ in rows]),
            positions=positions,
            mrope_positions=None,
            input_ids=positions,
            out_cache_loc=positions,
            spec_info=spec_info,
            attn_cp_metadata=None,
        )
        meta = self.backend._metadata_from_forward_batch(batch).indexer_metadata
        token_k = torch.cat([self.keys[r, p : p + e] for r, p, e in rows])
        self.indexer.update_key_state_and_compress(
            token_k, positions, positions, meta, state_slots=meta.pending_ring_slots
        )


@pytest.mark.parametrize("ring_size", [RATIO, 2 * RATIO])  # plain, MTP
@pytest.mark.parametrize("schedule", ["mixed", "alternate", "decode"])
def test_mixed_tails_match_full_extend(schedule, ring_size):
    torch.manual_seed(0)
    keys = torch.randn(REQS, LEN, 1, DIM)
    ref, got = _Harness(keys, ring_size), _Harness(keys, ring_size)
    prompts = {1: 5, 2: 10}  # tails start on different phases of a block
    steps, chunk = 13, 8
    for r, p in prompts.items():
        ref.step([(r, 0, p + steps)], ForwardMode.EXTEND)
        got.step([(r, 0, p)], ForwardMode.EXTEND)
    ref.step([(3, 0, steps * chunk)], ForwardMode.EXTEND)
    for i in range(steps):
        doc = (3, i * chunk, chunk)
        tails = [(r, p + i, 1) for r, p in prompts.items()]
        if schedule == "mixed" or (schedule == "alternate" and i % 2):
            got.step([doc, *tails], ForwardMode.EXTEND, mixed=True)
        else:
            got.step([doc], ForwardMode.EXTEND)
            got.step(tails, ForwardMode.DECODE)
    # Slot 0 is the reserved padding entry.
    assert not torch.isnan(got.pool.compressed[1:]).any()
    torch.testing.assert_close(got.pool.compressed[1:], ref.pool.compressed[1:])


def test_unaligned_prefix_still_fails_outside_mixed():
    h = _Harness(torch.randn(REQS, LEN, 1, DIM))
    with pytest.raises(RuntimeError):
        h.step([(1, 5, 1)], ForwardMode.EXTEND)
    with pytest.raises(RuntimeError):
        h.step([(1, 5, 2)], ForwardMode.EXTEND, mixed=True)


def _verify_rows_match_full_extend(ring_size):
    """Two-token verify steps (MTP, one draft) from every phase of a block."""
    torch.manual_seed(0)
    keys = torch.randn(REQS, LEN, 1, DIM)
    ref, got = _Harness(keys, ring_size), _Harness(keys, ring_size)
    prompts, steps = {1: 5, 2: 10}, 13
    for r, p in prompts.items():
        ref.step([(r, 0, p + 2 * steps)], ForwardMode.EXTEND)
        got.step([(r, 0, p)], ForwardMode.EXTEND)
    spec = SimpleNamespace(num_tokens_per_req=2, spec_input_tokens_per_req=None)
    for i in range(steps):
        rows = [(r, p + 2 * i, 2) for r, p in prompts.items()]
        got.step(rows, ForwardMode.TARGET_VERIFY, spec_info=spec)
    return torch.allclose(got.pool.compressed[1:], ref.pool.compressed[1:])


def test_verify_rows_need_a_ring_past_the_block():
    assert _verify_rows_match_full_extend(2 * RATIO)
    # With one block of slots, a step that starts on a block's last member
    # overwrites the block's first key before the block is compressed.
    assert not _verify_rows_match_full_extend(RATIO)
