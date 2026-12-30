"""KV pool with 8-bit rows in VRAM and, from slot ``kv_tiers.cut()`` on, in pinned system RAM (srt/pascal/kv_tiers.py)."""

from __future__ import annotations

from typing import Optional

import torch

from sglang.kernels.ops.attention import tiered_attn_pascal as kernels
from sglang.srt.mem_cache.memory_pool import (
    HybridLinearKVPool,
    KVCache,
    MHATokenToKVPool,
    unwrap_write_loc,
)
from sglang.srt.pascal import kv_rows, kv_tiers


class TieredKVPool(MHATokenToKVPool):
    """``k_buffer`` and ``v_buffer`` hold the slots in VRAM, uint8 ``[cut, heads, row_bytes]``;
    ``ram_k`` and ``ram_v`` the others."""

    def _create_buffers(self):
        if self.post_capture_active or self.is_quantized_kv_cache:
            raise NotImplementedError(
                "Keys and values in system RAM need plain KV sizing before capture."
            )
        if self.v_head_dim != self.head_dim:
            raise NotImplementedError("Keys and values must be equally wide.")
        self.store_dtype = torch.uint8
        slots = self.size + self.page_size
        # The padding page is part of the pool: with everything in VRAM it is there too.
        in_vram = slots if kv_tiers.cut() >= self.size else kv_tiers.cut()
        row = (self.head_num, kernels.row_bytes(self.head_dim))
        count = 2 * self.layer_num
        vram = [
            torch.zeros((in_vram, *row), dtype=torch.uint8, device=self.device)
            for _ in range(count)
        ]
        # Room to start every buffer at a multiple of 4 KiB.
        nbytes = (slots - in_vram) * row[0] * row[1]
        stride = -(-nbytes // 4096) * 4096
        if nbytes:
            device = torch.device(self.device)
            if device.type == "cuda" and device.index is None:
                device = torch.device("cuda", torch.cuda.current_device())
            memory = kv_rows.allocate(count * stride, device=device, group=None, rank=0)
        else:
            memory = torch.empty(0, dtype=torch.uint8, device=self.device)
        ram = [
            memory[i * stride : i * stride + nbytes].view(slots - in_vram, *row)
            for i in range(count)
        ]
        self.k_buffer, self.v_buffer = vram[: self.layer_num], vram[self.layer_num :]
        self.ram_k, self.ram_v = ram[: self.layer_num], ram[self.layer_num :]
        self._kv_buffer_descs = []  # for PD transfers, which need whole buffers in VRAM
        self._init_data_ptrs_and_strides()

    def tiers(self, index: int) -> kernels.Tiers:
        """The rows of this pool's ``index``-th layer."""
        return (
            self.k_buffer[index],
            self.v_buffer[index],
            self.ram_k[index],
            self.ram_v[index],
        )

    def _get_key_buffer(self, layer_id: int):
        return self.k_buffer[layer_id - self.start_layer]

    def _get_value_buffer(self, layer_id: int):
        return self.v_buffer[layer_id - self.start_layer]

    def set_kv_buffer(
        self,
        layer,
        loc_info,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        k_scale: Optional[float] = None,
        v_scale: Optional[float] = None,
        layer_id_override: Optional[int] = None,
        dcp_kv_mask: Optional[torch.Tensor] = None,
    ):
        if (
            dcp_kv_mask is not None
            or (k_scale or 1.0) != 1.0
            or (v_scale or 1.0) != 1.0
        ):
            raise NotImplementedError("8-bit rows take neither KV scales nor DCP.")
        loc, _, _ = unwrap_write_loc(loc_info)
        layer_id = layer.layer_id if layer_id_override is None else layer_id_override
        shape = (loc.numel(), self.head_num, self.head_dim)
        kernels.put(
            loc.long().contiguous(),
            cache_k.reshape(shape).to(torch.float16).contiguous(),
            cache_v.reshape(shape).to(torch.float16).contiguous(),
            self.tiers(layer_id - self.start_layer),
        )

    def _whole_rows_only(self, *args, **kwargs):
        raise NotImplementedError(
            "This does not work with keys and values partly in system RAM "
            "(SGLANG_PASCAL_KV_HOST=0 keeps them in VRAM)."
        )

    move_kv_cache = get_cpu_copy = load_cpu_copy = _whole_rows_only
    set_kv_buffer_prefix_valid = get_device_pool_infos = _whole_rows_only


def tiered_layer(
    pool: Optional[KVCache], layer_id: int
) -> Optional[tuple[TieredKVPool, int]]:
    """The 8-bit pool that holds a model layer and the layer's index in it, or None."""
    full = getattr(pool, "full_kv_pool", None)
    if not isinstance(full, TieredKVPool):
        return None
    if isinstance(pool, HybridLinearKVPool):
        return full, pool._transfer_full_attention_id(layer_id)
    index, sliding = pool.layers_mapping[layer_id]
    return None if sliding else (full, index)
