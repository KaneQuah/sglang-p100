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
"""Token-sparse MQA in torch and Triton (NemoChonk), for GPUs without the
FlashInfer kernels of ``sdsa_backend``.

The indexer has ``H`` weighted query heads and one cached key per token. A key's
score is ``sum_h w_h * relu(q_h . k)``; each query token attends to its
``index_topk`` best causal keys. With at most ``index_topk`` causal keys every
key is kept, so short prompts run the dense Triton path, which is exact.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.mem_cache.sdsa_kv_pool import TokenSdsaTokenToKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
from sglang.srt.runtime_context import get_disagg, get_memory, get_parallel

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.model_runner import ModelRunner

# Query rows attended at once: each gathers its own index_topk keys and values.
_EXTEND_ROWS = 64
# Bound on the index keys one decode step gathers at once.
_DECODE_KEY_BYTES = 128 << 20


def indexer_scores(
    index_q: torch.Tensor, index_w: torch.Tensor, index_k: torch.Tensor
) -> torch.Tensor:
    """FP32 scores of keys ``[..., L, D]`` for queries ``[..., R, H, D]`` with head
    weights ``[..., R, H]``: ``[..., R, L]``."""
    rows, heads, dim = index_q.shape[-3:]
    dots = torch.matmul(
        index_q.float().flatten(-3, -2), index_k.float().transpose(-1, -2)
    )
    dots = dots.relu_().unflatten(-2, (rows, heads))
    return torch.matmul(index_w.float().unsqueeze(-2), dots).squeeze(-2)


def attend_selected(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    valid: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """MQA of queries ``[R, H, D]`` over each row's own keys ``[R, S, D]``;
    ``valid [R, S]`` masks the unused selections. Returns ``[R, H, D]``."""
    logits = torch.matmul(q.float() * scale, k.float().transpose(-1, -2))
    logits.masked_fill_(~valid.unsqueeze(1), float("-inf"))
    return torch.matmul(logits.softmax(dim=-1), v.float()).to(q.dtype)


def create_triton_sdsa_backend(runner: ModelRunner, full_attn_backend):
    if not isinstance(full_attn_backend, TritonAttnBackend):
        raise ValueError(
            "NemoChonk's sparse attention needs --attention-backend triton "
            f"(got {type(full_attn_backend).__name__})."
        )
    # The index-key cache is not part of PD transfer or HiCache offload.
    if get_disagg().disaggregation_mode != "null":
        raise NotImplementedError("SDSA does not support PD disaggregation yet.")
    if get_memory().enable_hierarchical_cache:
        raise NotImplementedError("SDSA does not support --enable-hierarchical-cache.")
    return TritonSdsaAttnBackend(runner)


class TritonSdsaAttnBackend(TritonAttnBackend):
    def __init__(self, model_runner: ModelRunner):
        super().__init__(model_runner)
        config = model_runner.model_config
        num_kv_heads = config.get_num_kv_heads(get_parallel().attn_tp_size)
        if num_kv_heads != 1:
            raise NotImplementedError(
                f"SDSA needs one KV head per rank, got {num_kv_heads}."
            )
        pool = model_runner.token_to_kv_pool
        if not isinstance(pool, TokenSdsaTokenToKVPool):
            raise TypeError(
                f"SDSA needs a TokenSdsaTokenToKVPool, got {type(pool).__name__}"
            )
        self.index_pool = pool
        self.index_topk = config.hf_text_config.index_topk
        # The longest context a captured decode graph has to cover.
        self.max_context = min(self.req_to_token.shape[1], config.context_len)

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        *,
        sdsa_index_q: torch.Tensor,
        sdsa_index_w: torch.Tensor,
        sdsa_index_k: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        if save_kv_cache:
            self._store(layer, forward_batch, k, v, sdsa_index_k)
        # A captured graph replays at every length, so it covers the longest one.
        width = self.max_context
        if not get_is_capture_mode() and forward_batch.seq_lens_cpu is not None:
            width = min(width, int(forward_batch.seq_lens_cpu.max()))
        index_keys = self.index_pool.get_index_k_buffer(layer.layer_id)
        rows = q.shape[0]
        q = q.view(rows, layer.tp_q_head_num, layer.head_dim)
        key_bytes = width * index_keys.shape[-1] * index_keys.element_size()
        step = max(1, _DECODE_KEY_BYTES // key_bytes)
        positions = torch.arange(width, device=q.device)
        out = []
        for start in range(0, rows, step):
            chunk = slice(start, start + step)
            slots = self.req_to_token[forward_batch.req_pool_indices[chunk], :width]
            scores = indexer_scores(
                sdsa_index_q[chunk].unsqueeze(1),
                sdsa_index_w[chunk].unsqueeze(1),
                index_keys[slots.long()],
            ).squeeze(1)
            causal = positions < forward_batch.seq_lens[chunk].unsqueeze(1)
            out.append(self._attend(q[chunk], layer, scores, causal, slots))
        return torch.cat(out).flatten(1)

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        *,
        sdsa_index_q: torch.Tensor,
        sdsa_index_w: torch.Tensor,
        sdsa_index_k: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        if forward_batch.forward_mode.is_target_verify():
            raise NotImplementedError("Triton SDSA does not support verify.")
        if int(forward_batch.seq_lens_cpu.max()) <= self.index_topk:
            if save_kv_cache:
                self._store_index(layer, forward_batch, sdsa_index_k)
            return super().forward_extend(
                q, k, v, layer, forward_batch, save_kv_cache, **kwargs
            )
        if save_kv_cache:
            self._store(layer, forward_batch, k, v, sdsa_index_k)

        index_keys = self.index_pool.get_index_k_buffer(layer.layer_id)
        q = q.view(q.shape[0], layer.tp_q_head_num, layer.head_dim)
        out = torch.empty_like(q)
        requests = forward_batch.req_pool_indices.tolist()
        end = 0
        for request, seq_len, num_new in zip(
            requests,
            forward_batch.seq_lens_cpu.tolist(),
            forward_batch.extend_seq_lens_cpu,
        ):
            begin, end = end, end + num_new
            all_slots = self.req_to_token[request, :seq_len]
            keys = index_keys[all_slots.long()].float()
            prefix = seq_len - num_new
            for start in range(begin, end, _EXTEND_ROWS):
                stop = min(start + _EXTEND_ROWS, end)
                chunk = slice(start, stop)
                # Keys past the chunk's last token are causal for none of its rows.
                width = prefix + stop - begin
                scores = indexer_scores(
                    sdsa_index_q[chunk], sdsa_index_w[chunk], keys[:width]
                )
                context = torch.arange(
                    prefix + start - begin + 1, width + 1, device=q.device
                )
                causal = torch.arange(width, device=q.device) < context.unsqueeze(1)
                slots = all_slots[:width].expand(stop - start, -1)
                out[chunk] = self._attend(q[chunk], layer, scores, causal, slots)
        return out.flatten(1)

    def _attend(
        self,
        q: torch.Tensor,
        layer: RadixAttention,
        scores: torch.Tensor,
        causal: torch.Tensor,
        slots: torch.Tensor,
    ) -> torch.Tensor:
        """``q [R, H, D]`` over each row's best causal keys among ``slots [R, L]``."""
        scores = scores.masked_fill(~causal, float("-inf"))
        topk = min(self.index_topk, scores.shape[-1])
        best = scores.topk(topk, dim=-1, sorted=False).indices
        picked = slots.gather(1, best).long()
        k_cache, v_cache = self.kv_layers.read(layer.layer_id).kv()
        return attend_selected(
            q,
            k_cache[picked].flatten(2),
            v_cache[picked].flatten(2),
            causal.gather(1, best),
            layer.scaling,
        )

    def _store(self, layer, forward_batch, k, v, index_k) -> None:
        # A token is a causal key of its own row, so it is written before the read.
        self._set_kv_buffer(
            forward_batch, layer, KVWriteLoc.for_batch(forward_batch), k, v
        )
        self._store_index(layer, forward_batch, index_k)

    def _store_index(
        self, layer, forward_batch, index_k: Optional[torch.Tensor]
    ) -> None:
        self.index_pool.set_index_k_buffer(
            layer.layer_id, forward_batch.out_cache_loc, index_k
        )
