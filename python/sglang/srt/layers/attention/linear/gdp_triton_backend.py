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
"""Gated DeltaProduct on the Triton delta-rule kernels, for GPUs below SM90.

A GDP token is one decay, ``n`` Householder updates and one read. Written as
``n`` delta-rule steps, that is a decay on the first step only and a read on the
last step only, so GDN's kernels run it on ``n`` virtual tokens per token.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from sglang.srt.layers.attention.linear.gdp_backend import GDPAttnBackend
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention


def last_step_only(x: torch.Tensor, num_householder: int) -> torch.Tensor:
    """``[T, H, D]`` -> ``[T * n, H, D]``, zero except on each token's last step."""
    out = x.new_zeros(x.shape[0], num_householder, *x.shape[1:])
    out[:, -1] = x
    return out.flatten(0, 1)


def first_step_only(x: torch.Tensor, num_householder: int, fill: float) -> torch.Tensor:
    """``[T, H]`` -> ``[T * n, H]``, ``fill`` except on each token's first step."""
    out = x.new_full((x.shape[0], num_householder, *x.shape[1:]), fill)
    out[:, 0] = x
    return out.flatten(0, 1)


def gdp_prefill_triton(
    *,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
) -> torch.Tensor:
    from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule

    n = key.shape[1]
    out = chunk_gated_delta_rule(
        q=last_step_only(query, n).unsqueeze(0),
        k=key.flatten(0, 1).unsqueeze(0),
        v=value.flatten(0, 1).unsqueeze(0),
        g=first_step_only(log_alpha, n, 0.0).unsqueeze(0),
        beta=beta.unsqueeze(0),
        initial_state=ssm_states,
        initial_state_indices=cache_indices,
        cu_seqlens=query_start_loc * n,
        use_qk_l2norm_in_kernel=True,
    )[0]
    return out[0, n - 1 :: n].contiguous()


def gdp_decode_triton(
    *,
    layer: RadixLinearAttention,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
) -> torch.Tensor:
    """One token per row. The kernel forms ``g = -exp(A_log) softplus(a + dt)``
    itself; ``a = -inf`` gives the steps without decay ``g = 0``."""
    from sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent import (
        fused_sigmoid_gating_delta_rule_update,
    )

    batch, n, num_heads, _ = key.shape
    out = fused_sigmoid_gating_delta_rule_update(
        A_log=layer.A_log,
        a=first_step_only(a.view(batch, num_heads), n, float("-inf")),
        dt_bias=layer.dt_bias,
        softplus_beta=1.0,
        softplus_threshold=20.0,
        q=last_step_only(query, n).unsqueeze(0),
        k=key.flatten(0, 1).unsqueeze(0),
        v=value.flatten(0, 1).unsqueeze(0),
        b=b.reshape(batch * n, num_heads),
        initial_state_source=ssm_states,
        initial_state_indices=cache_indices,
        cu_seqlens=torch.arange(
            0, batch * n + 1, n, dtype=torch.int32, device=key.device
        ),
        use_qk_l2norm_in_kernel=True,
    )
    return out[0, n - 1 :: n].contiguous()


def gdp_verify_triton(
    *,
    layer: RadixLinearAttention,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    scratch: torch.Tensor,
    scratch_rows: torch.Tensor,
    num_draft_tokens: int,
) -> torch.Tensor:
    """``num_draft_tokens`` chained tokens per row, one decode step after another on
    ``scratch``. The state after token ``t`` lands in ``scratch[scratch_rows[b], t]``;
    the live pool slot is left for the post-verify commit of the accepted step."""
    batch = query.shape[0] // num_draft_tokens
    slots = cache_indices[:batch]
    rows = scratch_rows[:batch].long()
    flat = scratch.view(-1, *scratch.shape[2:])
    before = ssm_states[slots.clamp(min=0).long()]
    outs = []
    for step in range(num_draft_tokens):
        at = rows * num_draft_tokens + step
        flat[at] = before
        tokens = slice(step, None, num_draft_tokens)
        outs.append(
            gdp_decode_triton(
                layer=layer,
                query=query[tokens].contiguous(),
                key=key[tokens].contiguous(),
                value=value[tokens].contiguous(),
                a=a[tokens].contiguous(),
                b=b[tokens].contiguous(),
                ssm_states=flat,
                cache_indices=torch.where(slots >= 0, at, -1).to(torch.int32),
            )
        )
        before = flat[at]
    return torch.stack(outs, dim=1).flatten(0, 1)


class TritonGDPAttnBackend(GDPAttnBackend):
    def _init_kernels(self) -> None:
        pass

    def _gates(
        self, layer: RadixLinearAttention, a: torch.Tensor, b: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The decay stays in log space, as the chunk kernel takes it."""
        log_alpha = -layer.A_log.float().exp() * F.softplus(
            a.float() + layer.dt_bias.float()
        )
        beta = b.float().sigmoid().reshape(-1, layer.num_v_heads)
        return log_alpha, beta

    def _decode(self, **kwargs) -> torch.Tensor:
        return gdp_decode_triton(**kwargs)

    def _prefill(
        self, query, key, value, alpha, beta, ssm_states, cache_indices, cu_seqlens
    ) -> torch.Tensor:
        return gdp_prefill_triton(
            query=query,
            key=key,
            value=value,
            log_alpha=alpha,
            beta=beta,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=cu_seqlens,
        )

    def _verify(self, **kwargs) -> torch.Tensor:
        return gdp_verify_triton(**kwargs)
