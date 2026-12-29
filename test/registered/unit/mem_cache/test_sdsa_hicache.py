"""HiCache host pool of the SDSA index keys (NemoChonk); no GPU kernels."""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.hybrid_cache import hybrid_pool_assembler as assembler
from sglang.srt.mem_cache.hybrid_cache.host_pool_config import (
    prepare_host_pool_config,
)
from sglang.srt.mem_cache.pool_host import base
from sglang.srt.mem_cache.pool_host.mha import (
    MHATokenToKOnlyPoolHost,
    MHATokenToKVPoolHost,
)
from sglang.srt.mem_cache.sdsa_kv_pool import TokenSdsaTokenToKVPool
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PAGE = 4
INDEX_DIM = 8


def _device_pool():
    # Layers 5 and 7 of a stage that starts at layer 4.
    return TokenSdsaTokenToKVPool(
        size=PAGE * 6,
        dtype=torch.float16,
        page_size=PAGE,
        head_num=1,
        head_dim=16,
        full_attention_layer_ids=[5, 7],
        start_layer=4,
        device="cpu",
        mamba_pool=None,
        sdsa_index_head_dim=INDEX_DIM,
    )


class TestSdsaHiCache(CustomTestCase):
    def test_index_keys_follow_the_kv_through_host_pages(self):
        device = _device_pool()
        config = prepare_host_pool_config(
            root=device,
            full_layer_mapping={1: 0, 3: 1},
            transfer_layer_id_max=4,
            transfer_page_size=PAGE,
        )
        (sidecar,) = config.sidecars
        self.assertEqual(sidecar.pool_name, PoolName.INDEXER)
        self.assertEqual(sidecar.sidecar_spec().indices_from_pool, PoolName.KV)
        self.assertEqual(sidecar.layer_mapping, {1: 0, 3: 1})
        # The index keys come out of the KV budget, not on top of it.
        self.assertEqual(
            assembler._kv_budget_index_bytes(config), device.sdsa_index_k_flat.nbytes
        )
        for layout in ("layer_first", "page_first"):
            with (
                self.subTest(layout=layout),
                patch.object(assembler, "_get_allocator_type", return_value="default"),
                patch.object(
                    base, "available_host_memory_bytes", return_value=64 * 1024**3
                ),
                patch.object(base, "ranks_per_host", return_value=1),
            ):
                full = device.full_kv_pool
                anchor = MHATokenToKVPoolHost(
                    full.get_device_pool_infos()[0].buffer_info,
                    2,
                    0,
                    PAGE,
                    layout,
                    pin_memory=False,
                    device="cpu",
                    device_capacity_tokens=full.size,
                    start_layer=full.start_layer,
                    end_layer=full.end_layer,
                    write_back_staging=full.hicache_write_back_staging,
                )
                self.addCleanup(anchor.destroy)
                host = assembler._build_sidecar_host_pool(
                    config=sidecar, root=config.root, root_host_pool=anchor
                )
                self.addCleanup(host.destroy)
                self.assertIsInstance(host, MHATokenToKOnlyPoolHost)
                self.assertEqual(
                    (host.size, host.page_num), (anchor.size, anchor.page_num)
                )
                self.assertEqual(host.size_per_token, 2 * INDEX_DIM * 2)
                # The transfer kernels write the device pool's own memory.
                self.assertEqual(
                    [b.data_ptr() for b in host.device_k_buffers],
                    [b.data_ptr() for b in device.sdsa_index_k_buffer_pool],
                )
                page = torch.randn(host.get_dummy_flat_data_page().shape).half()
                host.set_from_flat_data_page(PAGE, page)
                torch.testing.assert_close(
                    host.get_data_page(PAGE), page, rtol=0, atol=0
                )


if __name__ == "__main__":
    unittest.main()
