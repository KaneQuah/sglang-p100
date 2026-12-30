"""Full attention over 8-bit keys and values in VRAM and system RAM (srt/pascal/kv_tiers.py), for the Triton backend."""

from __future__ import annotations

from typing import Optional

import torch

from sglang.kernels.ops.attention import tiered_attn_pascal as kernels
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.mem_cache.tiered_kv_pool import TieredKVPool, tiered_layer
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode

_FETCH_BYTES = 48 << 20  # rows from RAM that a prompt holds in VRAM at once


class TieredMHA:
    def __init__(self, pool, req_to_token: torch.Tensor, max_context: int):
        self.pool = pool
        self.req_to_token = req_to_token
        # The longest context a captured decode graph has to cover.
        self.max_context = min(max_context, req_to_token.shape[1])

    @staticmethod
    def for_pool(
        pool, req_to_token: torch.Tensor, max_context: int
    ) -> Optional[TieredMHA]:
        full = getattr(pool, "full_kv_pool", None)
        if not isinstance(full, TieredKVPool):
            return None
        return TieredMHA(pool, req_to_token, max_context)

    def covers(self, layer) -> bool:
        return tiered_layer(self.pool, layer.layer_id) is not None

    def _store(self, layer, forward_batch, k: torch.Tensor, v: torch.Tensor) -> None:
        full, index = tiered_layer(self.pool, layer.layer_id)
        full.set_kv_buffer(
            layer,
            KVWriteLoc(forward_batch.out_cache_loc, physical=True),
            k,
            v,
            layer_id_override=index,
        )

    def _tiers(self, layer) -> kernels.Tiers:
        full, index = tiered_layer(self.pool, layer.layer_id)
        return full.tiers(index)

    def decode(
        self, q, k, v, layer, forward_batch, save_kv_cache: bool = True
    ) -> torch.Tensor:
        """One token a request; safe to capture in a CUDA graph."""
        if save_kv_cache:
            self._store(layer, forward_batch, k, v)
        width = self.max_context
        if not get_is_capture_mode() and forward_batch.seq_lens_cpu is not None:
            width = min(width, int(forward_batch.seq_lens_cpu.max()))
        q3 = q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim)
        out = kernels.attend(
            q3.to(torch.float16).contiguous(),
            layer.scaling,
            self._tiers(layer),
            self.req_to_token,
            forward_batch.req_pool_indices.long().contiguous(),
            forward_batch.seq_lens.long().contiguous(),
            width,
        )
        return out.to(q.dtype).flatten(1)

    def extend(
        self, q, k, v, layer, forward_batch, save_kv_cache: bool = True
    ) -> torch.Tensor:
        """Each request's new tokens, one request after the other."""
        if not save_kv_cache:
            raise NotImplementedError(
                "Attention over 8-bit rows reads the new tokens back from the pool."
            )
        if get_is_capture_mode():
            raise NotImplementedError(
                "Prompts over 8-bit rows are not captured: use --disable-prefill-cuda-graph."
            )
        self._store(layer, forward_batch, k, v)
        tiers = self._tiers(layer)
        q3 = (
            q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim)
            .to(torch.float16)
            .contiguous()
        )
        out = torch.zeros_like(q3)
        run = max(1024, _FETCH_BYTES // (2 * tiers[0].shape[1] * tiers[0].shape[2]))
        start = 0
        lens = forward_batch.seq_lens_cpu.tolist()
        requests = forward_batch.req_pool_indices.tolist()
        for request, length, new in zip(
            requests, lens, forward_batch.extend_seq_lens_cpu
        ):
            new = int(new)
            if new == 0:
                continue
            seen = torch.arange(
                length - new + 1, length + 1, dtype=torch.int64, device=q.device
            )
            out[start : start + new] = kernels.attend(
                q3[start : start + new],
                layer.scaling,
                tiers,
                self.req_to_token,
                torch.full_like(seen, request),
                seen,
                length,
                run=run,
            )
            start += new
        return out.to(q.dtype).flatten(1)
