"""NemoChonk's keys and values in system RAM: pool sizing, buffers and the attention's
steps, with torch versions of the P100 kernels (test/manual/pascal_sdsa_host_test.py runs those)."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.kernels.ops.attention import sdsa_host_pascal as kernels  # noqa: E402
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.layers.attention import sdsa_host_mqa  # noqa: E402
from sglang.srt.layers.attention.sdsa_triton_backend import (  # noqa: E402
    indexer_scores,
)
from sglang.srt.mem_cache import sdsa_kv_pool  # noqa: E402
from sglang.srt.pascal import kv_rows  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

GIB = 1 << 30
LAYERS = 8


def quantized(x, bits):
    """[.., 32 n] as q8_0 / q4_0 values, their scales and what they stand for."""
    groups = x.float().unflatten(-1, (-1, 32))
    if bits == 8:
        scale = groups.abs().amax(-1, keepdim=True) / 127
    else:
        top = groups.gather(-1, groups.abs().argmax(-1, keepdim=True))
        scale = top / -8
    scale = scale.half().float()
    values = (groups / scale.where(scale != 0, torch.ones(()))).round()
    values = values.clamp(-127 if bits == 8 else -8, 127 if bits == 8 else 7)
    return values, scale, (values * scale).flatten(-2)


class TorchKernels:
    """The contracts of sdsa_host_pascal.py for 8-bit rows."""

    @staticmethod
    def put(locs, k, v, index_k, rows, index):
        for x, row in zip((k, v), rows):
            values, scale, _ = quantized(x, 8)
            row[locs, 0, :256] = values.flatten(1).to(torch.int8).view(torch.uint8)
            row[locs, 0, 256:] = scale[..., 0].half().contiguous().view(torch.uint8)
        scale = index_k.float().abs().amax(-1) / 127
        index[0][locs] = (index_k.float() / scale[:, None]).round().to(torch.int8)
        index[1][locs] = scale.half()

    @staticmethod
    def select(q, w, index, r2t, requests, lens, topk, width, one_request=False):
        if one_request:
            assert len(set(requests.tolist())) == 1 and (lens.diff() >= 0).all()
        assert lens.max() <= width <= r2t.shape[1]
        picks = torch.full((len(q), topk), -1, dtype=torch.int32)
        for row, (request, n) in enumerate(zip(requests.tolist(), lens.tolist())):
            slots = r2t[request, :n].long()
            keys = index[0][slots].float() * index[1][slots].float()[:, None]
            score = indexer_scores(q[row : row + 1], w[row : row + 1], keys)[0]
            best = score.sort(descending=True, stable=True).indices[:topk]
            picks[row, : len(best)] = best.sort().values.int()
        return picks, lens.clamp(max=topk).int()

    @staticmethod
    def fetch(rows, r2t, requests, picks):
        slots = r2t[requests[:, None], picks.clamp(min=0).long()].flatten().long()
        assert slots.numel() * kernels.FETCHED_BYTES <= 64 << 20
        values = [row[slots, 0, :256].flatten() for row in rows]
        scales = [row[slots, 0, 256:].flatten() for row in rows]
        return torch.cat(values + scales)

    @staticmethod
    def union(picks, width):
        marks = torch.zeros(width, dtype=torch.uint8)
        marks[picks[picks >= 0].long()] = 1
        return marks.nonzero()[:, 0].int(), marks.cumsum(0, dtype=torch.int32)

    @staticmethod
    def renumber(picks, ranks):
        picks[picks >= 0] = ranks[picks[picks >= 0].long()] - 1

    @staticmethod
    def _unpack(fetched, n):
        values = fetched[: n * 512].view(torch.int8).view(2, n, 8, 32).float()
        scales = fetched[n * 512 :].view(torch.float16).view(2, n, 8, 1).float()
        return (values * scales).flatten(2)

    @classmethod
    def attend(cls, q, scale, fetched, counts, topk, tickets):
        out = torch.empty_like(q)
        k, v = cls._unpack(fetched, len(q) * topk)
        for row, n in enumerate(counts.tolist()):
            at = slice(row * topk, row * topk + n)
            weights = (q[row].float() @ k[at].T * scale).softmax(-1)
            out[row] = weights @ v[at]
        return out

    @classmethod
    def sparse_prefill_q8(cls, q, pack, total, idx, cu_q, cu_k, lens, scale, out):
        assert cu_q.tolist() == [0, len(q)] and cu_k.tolist() == [0]
        k, v = cls._unpack(pack, total)
        for row in range(len(q)):
            n = min(idx.shape[1], int(lens[0]) - len(q) + row + 1)
            at = idx[row, :n].long()
            assert (at >= 0).all() and (idx[row, n:] < 0).all()
            out[row] = (q[row].float() @ k[at].T * scale).softmax(-1) @ v[at]


def _pool(size, layers=(1, 3)):
    parallel = SimpleNamespace(tp_size=1)
    with patch("sglang.srt.runtime_context.get_parallel", return_value=parallel):
        return sdsa_kv_pool.HostSdsaTokenToKVPool(
            size=size,
            dtype=torch.float16,
            page_size=1,
            head_num=1,
            head_dim=256,
            full_attention_layer_ids=list(layers),
            device="cpu",
            mamba_pool=None,
            sdsa_index_head_dim=128,
        )


class TestSizing(CustomTestCase):
    def _tokens(self, mode="auto", **changes):
        sizes = dict(
            vram_bytes=2 * GIB,
            vram_tokens=200_000,
            ram_bytes=5 * GIB,
            layers=LAYERS,
            context_len=1 << 20,
            max_total_tokens=None,
        )
        with patch.dict("os.environ", SGLANG_PASCAL_KV_HOST=mode):
            return kv_rows.pool_tokens(**{**sizes, **changes})

    def test_a_million_tokens_fit_in_five_gib_of_ram(self):
        self.assertGreaterEqual(self._tokens(), 1 << 20)
        self.assertEqual(kv_rows.ram_bytes_per_token(LAYERS), 4352)

    def test_ram_and_index_keys_bound_the_pool(self):
        self.assertEqual(self._tokens(ram_bytes=2 * GIB), 2 * GIB // 4352)
        self.assertEqual(self._tokens(vram_bytes=GIB // 2), GIB // 2 // (LAYERS * 130))
        with envs.SGLANG_PASCAL_KV_HOST_BITS.override(4):
            self.assertEqual(self._tokens(ram_bytes=2 * GIB), 2 * GIB // 2304)

    def test_auto_only_when_the_context_does_not_fit_in_vram(self):
        self.assertEqual(self._tokens(context_len=200_000), 0)
        self.assertEqual(self._tokens(ram_bytes=GIB // 4), 0)  # would be smaller
        self.assertEqual(self._tokens(mode="0"), 0)
        self.assertEqual(
            self._tokens(mode="1", context_len=8192, max_total_tokens=20_000), 20_000
        )

    def test_other_shapes_are_not_covered(self):
        config = dict(
            model_type="nemochonk",
            num_attention_heads=16,
            head_dim=256,
            index_num_heads=4,
            index_head_dim=128,
            index_topk=2048,
        )
        self.assertTrue(kv_rows.covers(SimpleNamespace(**config), 2))
        self.assertFalse(kv_rows.covers(SimpleNamespace(**config), 1))
        config["model_type"] = "qwen4"
        self.assertFalse(kv_rows.covers(SimpleNamespace(**config), 2))


class TestAttention(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)
        for target, fake in (
            (sdsa_host_mqa.kernels, ("put", "select", "fetch", "union")),
            (sdsa_host_mqa.kernels, ("renumber", "attend")),
            (sdsa_host_mqa.sparse_prefill, ("sparse_prefill_q8",)),
        ):
            for name in fake:
                patcher = patch.object(target, name, getattr(self.kernels, name))
                patcher.start()
                self.addCleanup(patcher.stop)

    kernels = TorchKernels

    def _filled(self, contexts, topk):
        """A pool with every request's tokens in random slots, and the exact caches."""
        slots, width = sum(contexts) + 8, max(contexts)
        pool = _pool(slots)
        order = (torch.randperm(slots) + 1).int()
        r2t = torch.zeros((len(contexts), width), dtype=torch.int32)
        for row, part in enumerate(order[: sum(contexts)].split(contexts)):
            r2t[row, : len(part)] = part
        k, v = (torch.randn(slots + 1, 256).half() for _ in "kv")
        index_k = torch.randn(slots + 1, 128).half()
        mqa = sdsa_host_mqa.HostSparseMQA(pool, r2t, topk, width)
        locs = r2t[r2t > 0].long()
        mqa.put(3, locs, k[locs], v[locs], index_k[locs])
        return mqa, (k, v)

    def _queries(self, rows):
        return (
            torch.randn(rows, 8, 256).half(),
            torch.randn(rows, 4, 128).half(),
            torch.randn(rows, 4),
        )

    def _reference(self, mqa, exact, q, index_q, index_w, request, n):
        slots = mqa.req_to_token[request, :n].long()
        # The stored index keys pick, so that near ties do not hide other errors.
        index, scale = (x[slots].float() for x in mqa.pool.index(3))
        score = indexer_scores(index_q[None], index_w[None], index * scale[:, None])
        best = score[0].sort(descending=True, stable=True).indices[: mqa.index_topk]
        k, v = (x[slots][best].float() for x in exact)
        return (q.float() @ k.T / 16).softmax(-1) @ v

    def _assert_close(self, got, want):
        error = float((got.float() - want).norm() / want.norm())
        self.assertLess(error, 0.02)  # of the 8-bit rows

    def test_decode_steps_of_two_requests(self):
        mqa, exact = self._filled([300, 90], topk=128)
        q, index_q, index_w = self._queries(2)
        requests = torch.tensor([1, 0])
        out = mqa.decode(
            3, q, 1 / 16, index_q, index_w, requests, torch.tensor([90, 300])
        )
        for row, (request, n) in enumerate(((1, 90), (0, 300))):
            want = self._reference(
                mqa, exact, q[row], index_q[row], index_w[row], request, n
            )
            self._assert_close(out[row], want)

    def test_prompts_in_small_pieces_match_whole_ones(self):
        mqa, exact = self._filled([500, 60], topk=64)
        q, index_q, index_w = self._queries(100 + 60)
        args = (3, q, 1 / 16, index_q, index_w, [0, 1], [500, 60], [100, 60])
        whole = mqa.extend(*args)
        with (
            patch.object(sdsa_host_mqa, "_SCORE_BYTES", 4 * 500 * 24),
            patch.object(sdsa_host_mqa, "_FETCH_BYTES", 150 * 544),
        ):
            pieces = mqa.extend(*args)
        self.assertLess(float((whole.float() - pieces.float()).abs().max()), 1e-3)
        for row in (0, 57, 99, 100, 159):
            request, n = (0, 401 + row) if row < 100 else (1, row - 99)
            want = self._reference(
                mqa, exact, q[row], index_q[row], index_w[row], request, n
            )
            self._assert_close(whole[row], want)

    def test_stored_index_keys(self):
        pool = _pool(9)
        mqa = sdsa_host_mqa.HostSparseMQA(pool, torch.zeros(1, 9).int(), 4, 9)
        index_k = torch.randn(4, 128).half()
        locs = torch.tensor([7, 2, 9, 4])
        mqa.put(1, locs, torch.ones(4, 256), torch.ones(4, 256), index_k)
        index, scale = pool.index(1)
        stored = index[locs].float() * scale[locs].float()[:, None]
        self.assertLess(float((stored - index_k.float()).abs().max()), 0.02)
        self.assertEqual(int(pool.index(3)[0].abs().sum()), 0)

    def test_layers_keep_their_own_rows(self):
        pool = _pool(16)
        self.assertEqual(tuple(pool.rows(1)[0].shape), (17, 1, 272))
        starts = {row.data_ptr() for layer in (1, 3) for row in pool.rows(layer)}
        self.assertEqual(len(starts), 4)
        self.assertEqual(pool.index(3)[0].dtype, torch.int8)
        k_size, v_size = pool.get_kv_size_bytes()
        self.assertEqual(k_size + v_size, 2 * 17 * (2 * 272 + 130))
        with self.assertRaises(NotImplementedError):
            pool.get_device_pool_infos()


if __name__ == "__main__":
    unittest.main()
