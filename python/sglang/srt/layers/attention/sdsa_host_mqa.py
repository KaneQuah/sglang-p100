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
"""Token-sparse MQA (NemoChonk) over keys and values in system RAM (srt/pascal/kv_rows.py).

What ``TokenSparseMQA`` of sdsa_triton_backend.py does over fp16 caches in VRAM, with memory that hardly grows with
the context: only the selected keys and values come to the card, and a prompt's scores are kept for a few rows at a
time.
"""

from __future__ import annotations

from typing import List, Optional

import torch

from sglang.kernels.ops.attention import sdsa_host_pascal as kernels
from sglang.srt.mem_cache.sdsa_kv_pool import HostSdsaTokenToKVPool
from sglang.srt.pascal import sparse_prefill

# Bounds on what a prompt holds in VRAM at once: scores, and keys and values from RAM.
_SCORE_BYTES = 32 << 20
_FETCH_BYTES = 48 << 20


class HostSparseMQA:
    def __init__(
        self,
        pool: HostSdsaTokenToKVPool,
        req_to_token: torch.Tensor,
        index_topk: int,
        max_context: int,
    ):
        self.pool = pool
        self.req_to_token = req_to_token
        self.index_topk = index_topk
        # The longest context a captured decode graph has to cover.
        self.max_context = max_context
        # Counters of the attention kernel, zero between steps.
        self.tickets = torch.zeros(
            req_to_token.shape[0], dtype=torch.int32, device=req_to_token.device
        )

    def put(
        self,
        layer_id: int,
        locs: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        index_k: torch.Tensor,
    ) -> None:
        """Store a step's keys and values ``[T, 256]`` and index keys ``[T, 128]``."""
        tokens = locs.numel()
        k, v, index_k = (
            x.reshape(tokens, -1).to(torch.float16).contiguous()
            for x in (k, v, index_k)
        )
        kernels.put(
            locs.long(),
            k,
            v,
            index_k,
            self.pool.rows(layer_id),
            self.pool.index(layer_id),
        )

    def decode(
        self,
        layer_id: int,
        q: torch.Tensor,
        scale: float,
        index_q: torch.Tensor,
        index_w: torch.Tensor,
        requests: torch.Tensor,
        seq_lens: torch.Tensor,
        width: Optional[int] = None,
    ) -> torch.Tensor:
        """One token ``q [R, H, D]`` per request, looking at the first ``width``
        positions (default: ``max_context``)."""
        width = self.max_context if width is None else min(width, self.max_context)
        requests = requests.long()
        picks, counts = kernels.select(
            index_q.to(torch.float16).contiguous(),
            index_w.float().contiguous(),
            self.pool.index(layer_id),
            self.req_to_token,
            requests,
            seq_lens.long(),
            self.index_topk,
            width,
        )
        fetched = kernels.fetch(
            self.pool.rows(layer_id), self.req_to_token, requests, picks
        )
        return kernels.attend(
            q.contiguous(), scale, fetched, counts, self.index_topk, self.tickets
        )

    def extend(
        self,
        layer_id: int,
        q: torch.Tensor,
        scale: float,
        index_q: torch.Tensor,
        index_w: torch.Tensor,
        requests: List[int],
        seq_lens: List[int],
        new_lens: List[int],
    ) -> torch.Tensor:
        """Each request's last ``new_lens`` tokens, concatenated in ``q [T, H, D]``."""
        q = q.contiguous()
        index_q = index_q.to(torch.float16).contiguous()
        index_w = index_w.float().contiguous()
        out = torch.empty_like(q)
        end = 0
        for request, seq_len, num_new in zip(requests, seq_lens, new_lens):
            begin, end = end, end + num_new
            rows = slice(begin, end)
            picks = self._select_prompt(
                layer_id, index_q[rows], index_w[rows], request, seq_len
            )
            self._attend_prompt(
                layer_id, q[rows], scale, picks, request, seq_len, out[rows]
            )
        return out

    def _select_prompt(
        self,
        layer_id: int,
        index_q: torch.Tensor,
        index_w: torch.Tensor,
        request: int,
        seq_len: int,
    ) -> torch.Tensor:
        """``[T, index_topk]``: the positions that a request's last T tokens attend to."""
        tokens, device = index_q.shape[0], index_q.device
        group = kernels.SCORE_ROWS
        step = max(1, _SCORE_BYTES // (4 * seq_len * group)) * group
        seq_lens = torch.arange(seq_len - tokens + 1, seq_len + 1, device=device)
        requests = torch.full_like(seq_lens, request)
        picks = []
        for start in range(0, tokens, step):
            chunk = slice(start, start + step)
            picks.append(
                kernels.select(
                    index_q[chunk],
                    index_w[chunk],
                    self.pool.index(layer_id),
                    self.req_to_token,
                    requests[chunk],
                    seq_lens[chunk],
                    self.index_topk,
                    min(seq_len - tokens + start + step, seq_len),
                    one_request=True,
                )[0]
            )
        return torch.cat(picks) if len(picks) > 1 else picks[0]

    def _attend_prompt(
        self,
        layer_id: int,
        q: torch.Tensor,
        scale: float,
        picks: torch.Tensor,
        request: int,
        seq_len: int,
        out: torch.Tensor,
    ) -> None:
        """As many rows at a time as have at most ``_FETCH_BYTES`` of distinct keys and values."""
        tokens, device = q.shape[0], q.device
        most = _FETCH_BYTES // kernels.FETCHED_BYTES
        requests = torch.tensor([request], device=device)
        start, step = 0, tokens
        while start < tokens:
            step = min(step, tokens - start)
            chunk = slice(start, start + step)
            positions, ranks = kernels.union(picks[chunk], seq_len)
            distinct = positions.numel()
            if distinct > most and step > 1:
                step = max(1, min(step // 2, step * most // distinct))
                continue
            kernels.renumber(picks[chunk], ranks)
            fetched = kernels.fetch(
                self.pool.rows(layer_id),
                self.req_to_token,
                requests,
                positions[None],
            )
            bounds = torch.tensor([0, step], dtype=torch.int32, device=device)
            sparse_prefill.sparse_prefill_q8(
                q[chunk],
                fetched,
                distinct,
                picks[chunk],
                bounds,
                bounds[:1],
                torch.tensor([seq_len - tokens + start + step], device=device),
                scale,
                out[chunk],
            )
            start += step
