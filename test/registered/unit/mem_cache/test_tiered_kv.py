"""8-bit keys and values in VRAM and system RAM: sizing, pools and the attention's steps, with
torch versions of the P100 kernels (tiered_attn_pascal.cuh)."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.kernels.ops.attention import tiered_attn_pascal as kernels  # noqa: E402
from sglang.srt.layers.attention.tiered_mha import TieredMHA  # noqa: E402
from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool  # noqa: E402
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool  # noqa: E402
from sglang.srt.mem_cache.tiered_kv_pool import (  # noqa: E402
    TieredKVPool,
    tiered_layer,
)
from sglang.srt.pascal import kv_host, kv_tiers  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


class TorchModule:
    """The contracts of the kernels in tiered_attn_pascal.cuh."""

    fetched_slots = 0

    @staticmethod
    def put(locs, k, v, *tiers):
        cut, dim = tiers[0].shape[0], k.shape[-1]
        for x, vram, ram in zip((k, v), tiers[:2], tiers[2:]):
            groups = x.float().unflatten(-1, (-1, 32))
            scale = (groups.abs().amax(-1, keepdim=True) / 127).half()
            values = (groups / scale.float()).round().clamp(-127, 127).to(torch.int8)
            row = torch.zeros((*x.shape[:2], kernels.row_bytes(dim)), dtype=torch.uint8)
            row[..., :dim] = values.flatten(2).view(torch.uint8)
            scales = scale.squeeze(-1).contiguous().view(torch.uint8)
            row[..., dim : dim + dim // 16] = scales
            vram[locs[locs < cut]] = row[locs < cut]
            ram[locs[locs >= cut] - cut] = row[locs >= cut]

    @classmethod
    def fetch(cls, slots, vk, vv, rk, rv, out):
        out.fill_(255)  # rows in VRAM must not be read from here
        ram = slots >= vk.shape[0]
        cls.fetched_slots += int(ram.sum())
        for part, rows in zip(out, (rk, rv)):
            part[ram] = rows[slots[ram].long() - vk.shape[0]]

    @staticmethod
    def attend(q, vk, vv, rk, rv, r2t, req, lens, first, last, fetched, a_block, top, sums, scale):  # fmt: skip
        cut, dim, kv_heads = vk.shape[0], q.shape[-1], vk.shape[1]
        assert q.shape[1] % (kv_heads * a_block) == 0 and last <= r2t.shape[1]
        for r in range(len(q)):
            slots = r2t[int(req[r]), first : min(last, int(lens[r]))].long()
            kv = []
            for i, (vram, ram) in enumerate(((vk, rk), (vv, rv))):
                rows = torch.empty((len(slots), *vk.shape[1:]), dtype=torch.uint8)
                low = slots < cut
                rows[low] = vram[slots[low]]
                rows[~low] = (
                    fetched[i][: len(slots)][~low]
                    if fetched.numel()
                    else ram[slots[~low] - cut]
                )
                scales = rows[..., dim : dim + dim // 16].contiguous()
                values = rows[..., :dim].contiguous().view(torch.int8).float()
                scales = scales.view(torch.float16).float().repeat_interleave(32, -1)
                kv.append(
                    (values * scales).repeat_interleave(q.shape[1] // kv_heads, 1)
                )
            score = torch.einsum("hd,thd->ht", q[r].float(), kv[0]) * scale
            # The sum of weights and the weighted values, all in the first block.
            if first == 0:
                top[r], sums[r] = 0, 0
            weight = score.double().exp()
            top[r, :, 0, 1] += weight.sum(1)
            sums[r, :, 0] += torch.einsum("ht,thd->hd", weight, kv[1].double())

    @staticmethod
    def finish(top, sums, a_block, out):
        out.copy_(sums[:, :, 0] / top[:, :, 0, 1:])


def config(model_type, heads, kv_heads, head_dim):
    return SimpleNamespace(
        model_type=model_type,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        head_dim=head_dim,
    )


class TestTieredKV(CustomTestCase):
    def setUp(self):
        TorchModule.fetched_slots = 0
        for target, value in (
            ("_cut", None),
            ("kv_host", kv_host),
        ):
            patcher = patch.object(kv_tiers, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        for patcher in (
            patch.object(kernels, "_module", lambda: TorchModule),
            patch.object(kv_host, "_ACTIVE", None),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        torch.manual_seed(0)

    def test_models(self):
        self.assertTrue(kv_tiers.covers(config("qwen3_5_text", 24, 4, 256)))
        self.assertTrue(kv_tiers.covers(config("qwen3_5_moe_text", 16, 2, 256)))
        self.assertTrue(kv_tiers.covers(config("muse_glimmer", 32, 2, 128)))
        self.assertFalse(kv_tiers.covers(config("llama", 32, 2, 128)))
        self.assertFalse(kv_tiers.covers(config("qwen3_5_text", 20, 4, 256)))
        self.assertEqual(kv_tiers.layer_bytes(2, 256), 1088)
        self.assertEqual(kv_tiers.layer_bytes(1, 128), 288)

    def test_split(self):
        def split(wanted, vram, ram, other=lambda tokens: 0):
            return kv_tiers.split(
                wanted=wanted, vram_bytes=vram, ram_bytes=ram, token_bytes=10, other_bytes=other
            )  # fmt: skip

        self.assertEqual(split(100, 5000, 5000), (100, 100))
        self.assertEqual(split(100, 600, 5000), (100, 60))
        self.assertEqual(split(100, 600, 200), (80, 60))
        self.assertEqual(split(100, 0, 200), (20, 0))
        # Window layers that grow with the pool take VRAM from these rows.
        self.assertEqual(split(100, 600, 5000, lambda tokens: 2 * tokens), (100, 40))
        tokens, in_vram = split(100, 600, 200, lambda tokens: 2 * tokens)
        self.assertLessEqual(in_vram * 10 + 2 * tokens, 600)
        self.assertLessEqual((tokens - in_vram) * 10, 200)

    def test_only_when_asked_for(self):
        kwargs = dict(
            vram_bytes=1000, token_bytes=10, other_bytes=lambda tokens: 0, context_len=200,
            max_total_tokens=None, ranks=2, group=None,
        )  # fmt: skip
        for mode, active in (("auto", False), ("0", False), ("1", True)):
            with patch.dict("os.environ", SGLANG_PASCAL_KV_HOST=mode):
                self.assertEqual(kv_tiers.decide(**kwargs), 1224 if active else 0)
                self.assertEqual(kv_tiers.active(), active)
        self.assertEqual(kv_tiers.cut(), 100)
        with patch.dict("os.environ", SGLANG_PASCAL_KV_HOST="1"):
            self.assertFalse(kv_host.enabled())  # the other pools stay in VRAM

    def _pools(self, kv_heads, dim):
        kwargs = dict(
            size=60, page_size=1, dtype=torch.float16, head_num=kv_heads, head_dim=dim,
            full_attention_layer_ids=[1, 3], device="cpu", full_kv_pool_class=TieredKVPool,
        )  # fmt: skip
        yield HybridLinearKVPool(
            mamba_pool=None, enable_memory_saver=False, enable_kv_cache_copy=False, **kwargs
        )  # fmt: skip
        yield SWAKVPool(size_swa=20, swa_attention_layer_ids=[0, 2], **kwargs)

    def test_steps(self):
        for heads, kv_heads, dim in ((8, 1, 256), (12, 2, 256), (16, 1, 128)):
            for cut in (0, 25, 60):
                kv_tiers._cut = cut
                for pool in self._pools(kv_heads, dim):
                    with self.subTest(heads=heads, cut=cut, pool=type(pool).__name__):
                        self._check(pool, heads, kv_heads, dim, cut)

    def _check(self, pool, heads, kv_heads, dim, cut):
        self.assertIsNotNone(tiered_layer(pool, 3))
        if isinstance(pool, SWAKVPool):
            self.assertIsNone(tiered_layer(pool, 2))
        layer = SimpleNamespace(
            layer_id=3, tp_q_head_num=heads, qk_head_dim=dim, scaling=dim**-0.5
        )
        lens, r2t = [33, 20], torch.zeros((4, 64), dtype=torch.int32)
        slots = torch.randperm(60) + 1
        r2t[2, : lens[0]], r2t[0, : lens[1]] = slots[:33].int(), slots[33:53].int()
        requests = torch.tensor([2, 0])
        mha = TieredMHA.for_pool(pool, r2t, 64)
        history = [
            [torch.randn(n, kv_heads, dim).half() for _ in range(2)] for n in lens
        ]

        def step(begin, end, mode):
            """Tokens begin[i] .. end[i] - 1 of both requests, and what attention should give."""
            q = torch.randn(sum(end) - sum(begin), heads, dim).half()
            k, v = (
                torch.cat([h[i][a:b] for h, a, b in zip(history, begin, end)])
                for i in range(2)
            )
            batch = SimpleNamespace(
                out_cache_loc=torch.cat(
                    [r2t[r, a:b] for r, a, b in zip(requests.tolist(), begin, end)]
                ),
                req_pool_indices=requests,
                seq_lens=torch.tensor(end),
                seq_lens_cpu=torch.tensor(end),
                extend_seq_lens_cpu=[b - a for a, b in zip(begin, end)],
            )
            out = getattr(mha, mode)(
                q.flatten(1), k.flatten(1), v.flatten(1), layer, batch
            )
            row, want = 0, []
            for (hk, hv), a, b in zip(history, begin, end):
                for n in range(a + 1, b + 1):
                    kk, vv = (
                        x[:n].float().repeat_interleave(heads // kv_heads, 1)
                        for x in (hk, hv)
                    )
                    score = torch.einsum("hd,thd->ht", q[row].float(), kk) * dim**-0.5
                    want.append(torch.einsum("ht,thd->hd", score.softmax(-1), vv))
                    row += 1
            want = torch.stack(want).flatten(1)
            self.assertEqual(out.shape, want.shape)
            self.assertLess(float((out - want).norm() / want.norm()), 0.02)

        step([0, 0], [20, 11], "extend")
        before = TorchModule.fetched_slots
        with patch("sglang.srt.layers.attention.tiered_mha._FETCH_BYTES", 1):
            step([20, 11], [31, 18], "extend")
        self.assertEqual(TorchModule.fetched_slots > before, cut < 60)
        step([31, 18], [32, 19], "decode")
        step([32, 19], [33, 20], "decode")


if __name__ == "__main__":
    unittest.main()
