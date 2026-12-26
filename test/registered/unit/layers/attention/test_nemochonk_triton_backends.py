"""NemoChonk's P100 mixers on CPU: a GDP token expressed as delta-rule steps, and
the token-sparse MQA's key selection, each against a per-token reference."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.attention.linear.gdp_triton_backend import (  # noqa: E402
    gdp_decode_triton,
    gdp_prefill_triton,
)
from sglang.srt.layers.attention.sdsa_triton_backend import (  # noqa: E402
    TritonSdsaAttnBackend,
)
from sglang.srt.model_executor.forward_batch_info import ForwardMode  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_PREFILL = "sglang.kernels.ops.attention.fla.chunk.chunk_gated_delta_rule"
_DECODE = (
    "sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent"
    ".fused_sigmoid_gating_delta_rule_update"
)
N, HEADS, KEY, VALUE = 3, 2, 8, 4


def _delta_rule(q, k, v, g, beta, states, indices, starts):
    """The GDN kernels' contract: per step decay, one update, one read."""
    out = torch.zeros(q.shape[0], q.shape[1], v.shape[-1])
    q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
    for row, (begin, end) in enumerate(zip(starts[:-1], starts[1:])):
        state = states[indices[row]].clone()
        for t in range(begin, end):
            state *= g[t].exp()[:, None, None]
            delta = v[t] - torch.einsum("hvk,hk->hv", state, k[t])
            state += torch.einsum("h,hv,hk->hvk", beta[t], delta, k[t])
            out[t] = torch.einsum("hvk,hk->hv", state, q[t]) / q.shape[-1] ** 0.5
        states[indices[row]] = state
    return out


def _prefill_kernel(**kw):
    out = _delta_rule(
        kw["q"][0],
        kw["k"][0],
        kw["v"][0],
        kw["g"][0],
        kw["beta"][0],
        kw["initial_state"],
        kw["initial_state_indices"],
        kw["cu_seqlens"].tolist(),
    )
    return out[None], None


def _decode_kernel(**kw):
    g = -kw["A_log"].exp() * F.softplus(kw["a"] + kw["dt_bias"])
    return _delta_rule(
        kw["q"][0],
        kw["k"][0],
        kw["v"][0],
        g,
        kw["b"].sigmoid(),
        kw["initial_state_source"],
        kw["initial_state_indices"],
        kw["cu_seqlens"].tolist(),
    )[None]


def _gdp_reference(q, k, v, log_alpha, beta, state):
    """One decay, N Householder updates, one read per token."""
    q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
    out = []
    for t in range(q.shape[0]):
        state = state * log_alpha[t].exp()[:, None, None]
        for n in range(N):
            delta = v[t, n] - torch.einsum("hvk,hk->hv", state, k[t, n])
            state = state + torch.einsum("h,hv,hk->hvk", beta[t, n], delta, k[t, n])
        out.append(torch.einsum("hvk,hk->hv", state, q[t]) / KEY**0.5)
    return torch.stack(out), state


class TestGDPOnDeltaRule(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.tokens = 7
        self.q = torch.randn(self.tokens, HEADS, KEY)
        self.k = torch.randn(self.tokens, N, HEADS, KEY)
        self.v = torch.randn(self.tokens, N, HEADS, VALUE)
        self.a = torch.randn(self.tokens, HEADS)
        self.b = torch.randn(self.tokens, N * HEADS)
        self.layer = SimpleNamespace(
            A_log=torch.randn(HEADS), dt_bias=torch.randn(HEADS)
        )
        self.log_alpha = -self.layer.A_log.exp() * F.softplus(
            self.a + self.layer.dt_bias
        )
        self.beta = self.b.sigmoid()
        self.states = torch.randn(4, HEADS, VALUE, KEY) * 0.1

    def _reference(self, rows, state):
        return _gdp_reference(
            self.q[rows],
            self.k[rows],
            self.v[rows],
            self.log_alpha[rows],
            self.beta[rows].reshape(-1, N, HEADS),
            state,
        )

    def test_prefill_keeps_sequences_and_final_states_apart(self):
        states = self.states.clone()
        with patch(_PREFILL, _prefill_kernel):
            out = gdp_prefill_triton(
                query=self.q,
                key=self.k,
                value=self.v,
                log_alpha=self.log_alpha,
                beta=self.beta.reshape(-1, HEADS),
                ssm_states=states,
                cache_indices=torch.tensor([2, 0]),
                query_start_loc=torch.tensor([0, 5, 7]),
            )
        for rows, slot in ((slice(0, 5), 2), (slice(5, 7), 0)):
            expected, state = self._reference(rows, self.states[slot])
            torch.testing.assert_close(out[rows], expected)
            torch.testing.assert_close(states[slot], state)

    def test_decode_decays_once_per_token(self):
        states = self.states.clone()
        slots = [3, 1]
        with patch(_DECODE, _decode_kernel):
            out = gdp_decode_triton(
                layer=self.layer,
                query=self.q[:2],
                key=self.k[:2],
                value=self.v[:2],
                a=self.a[:2],
                b=self.b[:2],
                ssm_states=states,
                cache_indices=torch.tensor(slots),
            )
        for row, slot in enumerate(slots):
            expected, state = self._reference(slice(row, row + 1), self.states[slot])
            torch.testing.assert_close(out[row : row + 1], expected)
            torch.testing.assert_close(states[slot], state)


HEAD_DIM, INDEX_HEADS, INDEX_DIM, TOPK = 8, 3, 6, 4


class _Pool:
    """KV and index keys by slot, as the backend reads and writes them."""

    def __init__(self, slots):
        self.k = torch.zeros(slots, 1, HEAD_DIM)
        self.v = torch.zeros(slots, 1, HEAD_DIM)
        self.index = torch.zeros(slots, INDEX_DIM)

    def get_index_k_buffer(self, layer_id):
        return self.index

    def set_index_k_buffer(self, layer_id, loc, index_k):
        self.index[loc] = index_k

    def read(self, layer_id):
        return SimpleNamespace(kv=lambda: (self.k, self.v))


class TestTokenSparseAttention(CustomTestCase):
    """Two requests of 21 and 9 tokens scattered over the KV slots; the first 5
    and 2 tokens are cached, and the last token of each is a decode step."""

    lengths, cached = (21, 9), (5, 2)

    def setUp(self):
        torch.manual_seed(1)
        total = sum(self.lengths)
        self.inputs = dict(
            q=torch.randn(total, 2, HEAD_DIM),
            k=torch.randn(total, 1, HEAD_DIM),
            v=torch.randn(total, 1, HEAD_DIM),
            index_q=torch.randn(total, INDEX_HEADS, INDEX_DIM),
            index_w=torch.randn(total, INDEX_HEADS),
            index_k=torch.randn(total, INDEX_DIM),
        )
        self.slots = torch.randperm(40)[:total]
        self.offsets = (0, self.lengths[0])
        self.pool = _Pool(40)
        req_to_token = torch.zeros(3, 32, dtype=torch.int32)
        self.requests = (2, 0)
        for request, offset, length in zip(self.requests, self.offsets, self.lengths):
            req_to_token[request, :length] = self.slots[offset : offset + length]
        backend = object.__new__(TritonSdsaAttnBackend)
        backend.req_to_token = req_to_token
        backend.index_pool = self.pool
        backend.token_to_kv_pool = SimpleNamespace(layer_router=self.pool)
        backend.index_topk = TOPK
        backend.max_context = 32
        backend._set_kv_buffer = self._set_kv_buffer
        self.backend = backend
        self.layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=2,
            tp_k_head_num=1,
            head_dim=HEAD_DIM,
            scaling=HEAD_DIM**-0.5,
        )

    def _set_kv_buffer(self, forward_batch, layer, loc, k, v):
        self.pool.k[forward_batch.out_cache_loc] = k
        self.pool.v[forward_batch.out_cache_loc] = v

    def _rows(self, starts, ends):
        return torch.cat(
            [
                torch.arange(offset + start, offset + end)
                for offset, start, end in zip(self.offsets, starts, ends)
            ]
        )

    def _batch(self, rows, seq_lens, new):
        return SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            req_pool_indices=torch.tensor(self.requests),
            seq_lens=torch.tensor(seq_lens),
            seq_lens_cpu=torch.tensor(seq_lens),
            extend_seq_lens_cpu=new,
            out_cache_loc=self.slots[rows],
            out_cache_loc_is_physical=False,
        )

    def _expected(self, row):
        offset = self.offsets[int(row >= self.offsets[1])]
        x = self.inputs
        scores = torch.stack(
            [
                sum(
                    x["index_w"][row, h]
                    * max(torch.dot(x["index_q"][row, h], x["index_k"][key]), 0)
                    for h in range(INDEX_HEADS)
                )
                for key in range(offset, row + 1)
            ]
        )
        keys = offset + scores.topk(min(TOPK, len(scores))).indices
        probs = (x["q"][row] @ x["k"][keys, 0].T * self.layer.scaling).softmax(-1)
        return (probs @ x["v"][keys, 0]).flatten()

    def _run(self, forward, rows, batch):
        x = {name: value[rows] for name, value in self.inputs.items()}
        out = forward(
            x["q"].flatten(1),
            x["k"],
            x["v"],
            self.layer,
            batch,
            sdsa_index_q=x["index_q"],
            sdsa_index_w=x["index_w"],
            sdsa_index_k=x["index_k"],
        )
        expected = torch.stack([self._expected(int(row)) for row in rows])
        torch.testing.assert_close(out, expected)

    def _cache(self, rows):
        slots = self.slots[rows]
        self.pool.k[slots] = self.inputs["k"][rows]
        self.pool.v[slots] = self.inputs["v"][rows]
        self.pool.index[slots] = self.inputs["index_k"][rows]

    def test_extend_then_decode(self):
        self._cache(self._rows((0, 0), self.cached))
        ends = [length - 1 for length in self.lengths]
        rows = self._rows(self.cached, ends)
        new = [end - start for start, end in zip(self.cached, ends)]
        # Small chunks: a chunk must still see the keys of the ones before it.
        with patch("sglang.srt.layers.attention.sdsa_triton_backend._EXTEND_ROWS", 4):
            self._run(self.backend.forward_extend, rows, self._batch(rows, ends, new))

        rows = self._rows(ends, self.lengths)
        batch = self._batch(rows, list(self.lengths), None)
        # A decode chunk of one row: rows are attended in memory-bounded groups.
        with patch(
            "sglang.srt.layers.attention.sdsa_triton_backend._DECODE_KEY_BYTES", 1
        ):
            self._run(self.backend.forward_decode, rows, batch)

    def test_captured_decode_masks_past_each_context(self):
        # A captured graph reads the full width, where other slots' keys lie.
        self.pool.index.fill_(100.0)
        ends = [length - 1 for length in self.lengths]
        self._cache(self._rows((0, 0), ends))
        rows = self._rows(ends, self.lengths)
        with patch(
            "sglang.srt.layers.attention.sdsa_triton_backend.get_is_capture_mode",
            return_value=True,
        ):
            self._run(
                self.backend.forward_decode,
                rows,
                self._batch(rows, list(self.lengths), None),
            )


if __name__ == "__main__":
    unittest.main()
