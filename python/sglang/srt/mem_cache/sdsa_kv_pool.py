# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""KV pool carrying the index keys that SDSA's indexer scores.

Every full-attention layer keeps one BF16 index key per KV slot, so a key's
cache row is its KV slot and its lifecycle rides the KV allocator and radix
tree. With a KV page of 64 tokens the cache reads as FlashInfer SDSA's
``[pages, 64, index_head_dim]`` key layout. HiCache moves the keys as a sidecar
of the KV; PD transfer does not carry them. create_sdsa_backend rejects both,
create_triton_sdsa_backend only PD.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import List, Optional

import torch

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.environ import envs
from sglang.srt.mem_cache.device_pool_info import (
    DevicePoolInfo,
    IndexKeyBufferInfo,
    IndexKeyLayout,
)
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.memory_pool import (
    GB,
    HybridLinearKVPool,
    MambaPool,
    MHATokenToKVPool,
)

SDSA_INDEX_DTYPE = torch.bfloat16
# FlashInfer's SDSA indexer reads keys in pages of 64.
SDSA_INDEX_PAGE = 64


class SdsaTokenToKVPool(HybridLinearKVPool):
    """Hybrid full/linear KV pool plus a per-slot SDSA index-key cache."""

    index_dtype: torch.dtype = SDSA_INDEX_DTYPE
    # KV page sizes must be a multiple of the indexer's key page.
    index_page: int = SDSA_INDEX_PAGE

    @staticmethod
    def sdsa_bytes_per_token(*, index_head_dim: int, num_layers: int) -> int:
        return index_head_dim * SDSA_INDEX_DTYPE.itemsize * num_layers

    def __init__(
        self,
        *,
        size: int,
        dtype: torch.dtype,
        page_size: int,
        head_num: int,
        head_dim: int,
        full_attention_layer_ids: List[int],
        device: str,
        mamba_pool: MambaPool,
        sdsa_index_head_dim: int,
        enable_memory_saver: bool = False,
        enable_kv_cache_copy: bool = False,
        start_layer: Optional[int] = None,
        full_kv_pool_class: Optional[type] = None,
        quant_method=None,
        post_capture_active: bool = False,
    ):
        if page_size % self.index_page != 0:
            raise ValueError(
                f"SDSA needs a KV page size that is a multiple of {self.index_page} "
                f"(FlashInfer's SDSA key pages), got {page_size}."
            )
        # super().__init__ sizes mem_usage through the overridden
        # get_kv_size_bytes, so the index buffers need a placeholder first.
        self.sdsa_index_k_buffer_pool: list[torch.Tensor] = []
        super().__init__(
            size=size,
            dtype=dtype,
            page_size=page_size,
            head_num=head_num,
            head_dim=head_dim,
            full_attention_layer_ids=full_attention_layer_ids,
            device=device,
            mamba_pool=mamba_pool,
            enable_memory_saver=enable_memory_saver,
            enable_kv_cache_copy=enable_kv_cache_copy,
            use_mla=False,
            start_layer=start_layer,
            full_kv_pool_class=full_kv_pool_class,
            quant_method=quant_method,
            post_capture_active=post_capture_active,
        )
        self.sdsa_index_head_dim = sdsa_index_head_dim
        # Same slot space as the KV buffers (slot 0 is the padding slot).
        self._create_index_buffers(len(full_attention_layer_ids), size + page_size)
        self.sdsa_index_k_buffer_pool = list(self.sdsa_index_k_flat.unbind(0))
        k_size, v_size = self.get_kv_size_bytes()
        self.mem_usage = (k_size + v_size) / GB

    def _create_index_buffers(self, num_layers: int, num_slots: int) -> None:
        self.sdsa_index_k_flat = self._index_zeros(
            (num_layers, num_slots, self.sdsa_index_head_dim), self.index_dtype
        )

    def _index_zeros(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        allocation_pool = self.full_kv_pool
        with (
            allocation_pool.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE),
            (
                torch.cuda.use_mem_pool(allocation_pool.custom_mem_pool)
                if allocation_pool.enable_custom_mem_pool
                else nullcontext()
            ),
        ):
            return torch.zeros(shape, dtype=dtype, device=self.device)

    def get_device_pool_infos(self) -> tuple[DevicePoolInfo, ...]:
        # Full KV is supplied by full_kv_pool.
        return (
            DevicePoolInfo(
                pool_name=PoolName.INDEXER,
                indices_from_pool=PoolName.KV,
                layer_ids=tuple(self.full_attention_layer_id_mapping),
                buffer_info=IndexKeyBufferInfo(
                    page_size=self.page_size,
                    compress_ratio=1,
                    key_layout=IndexKeyLayout.KEY_ROWS,
                    # One index key a token: [num_slots, 1, index_head_dim].
                    buffers=tuple(
                        buffer.unsqueeze(1) for buffer in self.sdsa_index_k_buffer_pool
                    ),
                ),
            ),
        )

    def get_index_k_buffer(self, layer_id: int) -> torch.Tensor:
        """``[num_slots, index_head_dim]``, indexed by KV slot."""
        self._wait_for_layer(layer_id)
        return self.sdsa_index_k_buffer_pool[self._transfer_full_attention_id(layer_id)]

    def set_index_k_buffer(
        self, layer_id: int, loc: torch.Tensor, index_k: torch.Tensor
    ) -> None:
        buffer = self.sdsa_index_k_buffer_pool[
            self._transfer_full_attention_id(layer_id)
        ]
        buffer[loc.long()] = index_k.to(buffer.dtype)

    def get_kv_size_bytes(self):
        k_size, v_size = super().get_kv_size_bytes()
        index_size = sum(
            t.numel() * t.element_size() for t in self.sdsa_index_k_buffer_pool
        )
        return k_size + index_size, v_size


class TokenSdsaTokenToKVPool(SdsaTokenToKVPool):
    """Index keys looked up slot by slot (``TritonSdsaAttnBackend``): any KV page
    size, and FP16 keys, which GPUs without BF16 arithmetic read directly."""

    index_dtype = torch.float16
    index_page = 1


class HostRowKVPool(MHATokenToKVPool):
    """Keys and values as q8_0 or q4_0 rows in system RAM, one copy for the
    tensor-parallel ranks (srt/pascal/kv_rows.py): uint8 ``[slots, 1, row_bytes]``."""

    def _create_buffers(self):
        from sglang.kernels.ops.attention.sdsa_host_pascal import row_bytes
        from sglang.srt.pascal import kv_rows
        from sglang.srt.runtime_context import get_parallel

        if self.post_capture_active or self.is_quantized_kv_cache:
            raise NotImplementedError(
                "Keys and values in system RAM need plain KV sizing before capture."
            )
        self.store_dtype = torch.uint8
        slots = self.size + self.page_size
        shape = (slots, 1, row_bytes(envs.SGLANG_PASCAL_KV_HOST_BITS.get()))
        buffers = 2 * self.layer_num
        # Room to start every buffer at a multiple of 4 KiB.
        stride = -(-(slots * shape[-1]) // 4096) * 4096
        parallel = get_parallel()
        shared = parallel.tp_size > 1
        memory = kv_rows.allocate(
            buffers * stride,
            device=torch.device(self.device, torch.cuda.current_device())
            if self.device == "cuda"
            else torch.device(self.device),
            group=parallel.tp_group.cpu_group if shared else None,
            rank=parallel.tp_rank if shared else 0,
        )
        rows = [
            memory[i * stride : i * stride + slots * shape[-1]].view(shape)
            for i in range(buffers)
        ]
        self.k_buffer, self.v_buffer = rows[: self.layer_num], rows[self.layer_num :]
        self._kv_buffer_descs = self._build_kv_buffer_descs()
        self._init_data_ptrs_and_strides()

    def _get_key_buffer(self, layer_id: int):
        return self.k_buffer[layer_id - self.start_layer]

    def _get_value_buffer(self, layer_id: int):
        return self.v_buffer[layer_id - self.start_layer]

    def set_kv_buffer(self, *args, **kwargs):
        raise NotImplementedError(
            "Keys, values and index keys are stored together (HostSparseMQA.put)."
        )


class HostSdsaTokenToKVPool(TokenSdsaTokenToKVPool):
    """Keys and values in system RAM (``HostRowKVPool``); in VRAM only the index
    keys, as INT8 with an FP16 scale a key."""

    index_dtype = torch.int8

    def __init__(self, *, full_kv_pool_class: Optional[type] = None, **kwargs):
        if full_kv_pool_class not in (None, MHATokenToKVPool):
            raise ValueError(
                f"Keys and values in system RAM do not work with {full_kv_pool_class}."
            )
        super().__init__(full_kv_pool_class=HostRowKVPool, **kwargs)

    def _create_index_buffers(self, num_layers: int, num_slots: int) -> None:
        super()._create_index_buffers(num_layers, num_slots)
        self.index_scales = self._index_zeros((num_layers, num_slots), torch.float16)

    def get_device_pool_infos(self):
        raise NotImplementedError(
            "HiCache does not work with NemoChonk's keys and values in system RAM "
            "(SGLANG_PASCAL_KV_HOST=0 keeps them in VRAM)."
        )

    def rows(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The layer's key and value rows in system RAM."""
        i = self._transfer_full_attention_id(layer_id)
        return self.full_kv_pool.k_buffer[i], self.full_kv_pool.v_buffer[i]

    def index(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The layer's index keys and their scales."""
        i = self._transfer_full_attention_id(layer_id)
        return self.sdsa_index_k_buffer_pool[i], self.index_scales[i]

    def get_kv_size_bytes(self):
        k_size, v_size = super().get_kv_size_bytes()
        scales = getattr(self, "index_scales", None)
        return k_size + (0 if scales is None else scales.nbytes), v_size


def sdsa_kv_pool_class(hf_config) -> type[SdsaTokenToKVPool]:
    if hf_config.get_text_config().model_type == "nemochonk":
        from sglang.srt.pascal import kv_rows

        return HostSdsaTokenToKVPool if kv_rows.active() else TokenSdsaTokenToKVPool
    return SdsaTokenToKVPool
