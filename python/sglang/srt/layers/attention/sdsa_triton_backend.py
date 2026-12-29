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

from typing import TYPE_CHECKING, List, Optional

import torch

from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.mem_cache.sdsa_kv_pool import TokenSdsaTokenToKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
from sglang.srt.pascal import merged_steps
from sglang.srt.runtime_context import get_disagg, get_parallel, get_spec

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.model_runner import ModelRunner

# Bound on the logits of a prompt that are held at once: 32 rows of 8 heads at 8,192 keys.
_EXTEND_LOGIT_BYTES = 8 << 20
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


class TokenSparseMQA:
    """Top-k attention over one KV head and one index key per token, both looked up
    slot by slot through ``req_to_token``. The caller stores a batch's own keys and
    values first: a token is a causal key of its own row."""

    def __init__(
        self,
        req_to_token: torch.Tensor,
        index_topk: int,
        max_context: int,
        tokens_per_request: int = 1,
    ):
        self.req_to_token = req_to_token
        self.index_topk = index_topk
        # The longest context a captured decode graph has to cover.
        self.max_context = max_context
        # Counters of the merged decode kernels, zero between steps.
        self.tickets = torch.zeros(
            req_to_token.shape[0] * tokens_per_request,
            dtype=torch.int32,
            device=req_to_token.device,
        )

    def decode(
        self,
        q: torch.Tensor,
        scale: float,
        index_q: torch.Tensor,
        index_w: torch.Tensor,
        caches: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        requests: torch.Tensor,
        seq_lens: torch.Tensor,
        width: Optional[int] = None,
    ) -> torch.Tensor:
        """One token ``q [R, H, D]`` per request over ``caches`` (keys, values, index
        keys), looking at the first ``width`` positions (default: ``max_context``)."""
        width = self.max_context if width is None else min(width, self.max_context)
        merged = merged_steps.sparse_mqa(
            q,
            scale,
            index_q,
            index_w,
            caches,
            self.req_to_token,
            requests,
            seq_lens,
            self.index_topk,
            width,
            self.tickets,
        )
        if merged is not None:
            return merged
        index_keys = caches[2]
        key_bytes = width * index_keys.shape[-1] * index_keys.element_size()
        step = max(1, _DECODE_KEY_BYTES // key_bytes)
        positions = torch.arange(width, device=q.device)
        out = []
        for start in range(0, q.shape[0], step):
            chunk = slice(start, start + step)
            slots = self.req_to_token[requests[chunk], :width]
            scores = indexer_scores(
                index_q[chunk].unsqueeze(1),
                index_w[chunk].unsqueeze(1),
                index_keys[slots.long()],
            ).squeeze(1)
            causal = positions < seq_lens[chunk].unsqueeze(1)
            out.append(self._attend(q[chunk], scale, scores, causal, slots, caches))
        return torch.cat(out)

    def extend(
        self,
        q: torch.Tensor,
        scale: float,
        index_q: torch.Tensor,
        index_w: torch.Tensor,
        caches: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        requests: List[int],
        seq_lens: List[int],
        new_lens: List[int],
    ) -> torch.Tensor:
        """Each request's last ``new_lens`` tokens, concatenated in ``q [T, H, D]``.

        A row multiplies all of its request's keys and masks the ones it did not select.
        That is more products than over its own ``index_topk`` keys, but they are two
        large matmuls over keys and values that the rows share, not a gather per row."""
        out = torch.empty_like(q)
        heads = q.shape[1]
        end = 0
        for request, seq_len, num_new in zip(requests, seq_lens, new_lens):
            begin, end = end, end + num_new
            slots = self.req_to_token[request, :seq_len].long()
            keys, values, index_keys = (c[slots].flatten(1).float() for c in caches)
            prefix = seq_len - num_new
            step = max(1, _EXTEND_LOGIT_BYTES // (4 * heads * seq_len))
            for start in range(begin, end, step):
                stop = min(start + step, end)
                chunk = slice(start, stop)
                # Keys past the chunk's last token are causal for none of its rows.
                width = prefix + stop - begin
                context = torch.arange(
                    prefix + start - begin + 1, width + 1, device=q.device
                )
                causal = torch.arange(width, device=q.device) < context.unsqueeze(1)
                selected = self._select(
                    indexer_scores(index_q[chunk], index_w[chunk], index_keys[:width]),
                    causal,
                )
                logits = (q[chunk].float() * scale).flatten(0, 1) @ keys[:width].T
                logits = logits.view(stop - start, heads, width)
                logits.masked_fill_(~selected.unsqueeze(1), float("-inf"))
                weights = logits.softmax(dim=-1).flatten(0, 1)
                out[chunk] = (weights @ values[:width]).view_as(q[chunk]).to(q.dtype)
        return out

    def _select(self, scores: torch.Tensor, causal: torch.Tensor) -> torch.Tensor:
        """Mask ``[R, L]`` of each row's ``index_topk`` best causal keys."""
        width = scores.shape[-1]
        if width <= self.index_topk:
            return causal
        best = (
            scores.masked_fill(~causal, float("-inf"))
            .topk(self.index_topk, dim=-1, sorted=False)
            .indices
        )
        # A row with fewer causal keys also gets others here: they stay masked.
        return torch.zeros_like(causal).scatter_(1, best, True) & causal

    def _attend(self, q, scale, scores, causal, slots, caches) -> torch.Tensor:
        """``q [R, H, D]`` over each row's best causal keys among ``slots [R, L]``."""
        scores = scores.masked_fill(~causal, float("-inf"))
        topk = min(self.index_topk, scores.shape[-1])
        best = scores.topk(topk, dim=-1, sorted=False).indices
        picked = slots.gather(1, best).long()
        keys, values, _ = caches
        return attend_selected(
            q,
            keys[picked].flatten(2),
            values[picked].flatten(2),
            causal.gather(1, best),
            scale,
        )


def create_triton_sdsa_backend(runner: ModelRunner, full_attn_backend):
    from sglang.srt.configs.nemotron_shortcut import sdsa_index_head_dim

    if sdsa_index_head_dim(runner.model_config.hf_config) is None:
        return full_attn_backend  # the MTP draft's attention is dense
    if not isinstance(full_attn_backend, TritonAttnBackend):
        raise ValueError(
            "NemoChonk's sparse attention needs --attention-backend triton "
            f"(got {type(full_attn_backend).__name__})."
        )
    # The index-key cache is not part of PD transfer.
    if get_disagg().disaggregation_mode != "null":
        raise NotImplementedError("SDSA does not support PD disaggregation yet.")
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
        self.sparse = TokenSparseMQA(
            self.req_to_token,
            index_topk=config.hf_text_config.index_topk,
            max_context=min(self.req_to_token.shape[1], config.context_len),
            tokens_per_request=get_spec().speculative_num_draft_tokens or 1,
        )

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
        width = None
        if not get_is_capture_mode() and forward_batch.seq_lens_cpu is not None:
            width = int(forward_batch.seq_lens_cpu.max())
        out = self.sparse.decode(
            q.view(q.shape[0], layer.tp_q_head_num, layer.head_dim),
            layer.scaling,
            sdsa_index_q,
            sdsa_index_w,
            self._caches(layer),
            forward_batch.req_pool_indices,
            forward_batch.seq_lens,
            width,
        )
        return out.flatten(1)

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
            return self._verify(
                q,
                k,
                v,
                layer,
                forward_batch,
                save_kv_cache,
                sdsa_index_q,
                sdsa_index_w,
                sdsa_index_k,
            )
        if int(forward_batch.seq_lens_cpu.max()) <= self.sparse.index_topk:
            if save_kv_cache:
                self._store_index(layer, forward_batch, sdsa_index_k)
            return super().forward_extend(
                q, k, v, layer, forward_batch, save_kv_cache, **kwargs
            )
        if save_kv_cache:
            self._store(layer, forward_batch, k, v, sdsa_index_k)
        out = self.sparse.extend(
            q.view(q.shape[0], layer.tp_q_head_num, layer.head_dim),
            layer.scaling,
            sdsa_index_q,
            sdsa_index_w,
            self._caches(layer),
            forward_batch.req_pool_indices.tolist(),
            forward_batch.seq_lens_cpu.tolist(),
            forward_batch.extend_seq_lens_cpu,
        )
        return out.flatten(1)

    def _verify(
        self, q, k, v, layer, forward_batch, save_kv_cache, index_q, index_w, index_k
    ) -> torch.Tensor:
        """Chained draft tokens, each a decode row over the keys up to its own."""
        rows = q.shape[0]
        if save_kv_cache:
            self._store(layer, forward_batch, k, v, index_k)
        # Positions are token indices (NoPE), so a token sees position + 1 keys.
        seq_lens = forward_batch.positions[:rows] + 1
        requests = forward_batch.req_pool_indices.repeat_interleave(
            forward_batch.spec_info.draft_token_num, output_size=rows
        )
        out = self.sparse.decode(
            q.view(rows, layer.tp_q_head_num, layer.head_dim),
            layer.scaling,
            index_q,
            index_w,
            self._caches(layer),
            requests,
            seq_lens,
        )
        return out.flatten(1)

    def _caches(self, layer: RadixAttention):
        keys, values = self.kv_layers.read(layer.layer_id).kv()
        return keys, values, self.index_pool.get_index_k_buffer(layer.layer_id)

    def _store(self, layer, forward_batch, k, v, index_k) -> None:
        self._set_kv_buffer(
            forward_batch, layer, KVWriteLoc.for_batch(forward_batch), k, v
        )
        self._store_index(layer, forward_batch, index_k)

    def _store_index(self, layer, forward_batch, index_k: torch.Tensor) -> None:
        self.index_pool.set_index_k_buffer(
            layer.layer_id, forward_batch.out_cache_loc, index_k
        )
