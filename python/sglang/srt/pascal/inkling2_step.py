"""A decode step of Inkling 2 with the small operations of a layer merged into a few launches.

A token makes 48 layer visits. With one launch an operation, a visit takes about 60 of them at some 10 us each,
more than the weights take to read. Here it takes 13, or 17 with loop controllers. ``run`` computes what
``Inkling2GGUFModel.forward`` does; prompts and larger batches stay on the separate operations.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.ops.attention import inkling2_step_pascal as step
from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.pascal import merged_steps
from sglang.srt.runtime_context import get_parallel

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.models.inkling2_gguf import (
        Inkling2GGUFModel,
        Inkling2Layer,
        LayerLoop,
        ShortConv,
    )

_MIX_EPS = 1e-6  # as in models/inkling2_gguf.py


def applies(model: Inkling2GGUFModel, x: torch.Tensor, forward_batch) -> bool:
    if not merged_steps.enabled(x) or not 0 < x.shape[0] <= step.MAX_TOKENS:
        return False
    if not forward_batch.forward_mode.is_decode():
        return False
    if model.merges_steps is None:
        model.merges_steps = _supported(model)
    return model.merges_steps


def _supported(model: Inkling2GGUFModel) -> bool:
    config = model.config
    core = config.loop_core_layers
    first = core.start if core else 0
    size = config.n_layers_per_attn_res_block
    blocks = -(-len(model.layers) // size)
    return (
        step.supports(
            config.hidden_size,
            config.loop_config["gate_rank"] if core else 64,
            config.head_dim,
            config.d_rel,
            config.sconv_kernel_size,
        )
        and blocks < step.MAX_STATES
        and model.layers[0].is_local
        # The kernels take messages from one block of the last pass and its output.
        and (not core or (first % size == 0 and len(core) == 2 * size))
        and all(
            weight.dtype == torch.float16
            for layer in model.layers
            for weight, _ in _projections(layer)
        )
    )


def _projections(layer: Inkling2Layer) -> list[tuple[torch.Tensor, int]]:
    """The matrices of a layer's projections and the input (q, k, v) of each."""
    attn = layer.attn
    linears = [(attn.q_proj, 0), (attn.gate_proj, 0), (attn.rel_proj, 0)]
    linears += [(attn.k_proj, 1), (attn.v_proj, 2)]
    if not attn.is_local:
        linears += [(attn.k_tap_proj, 1), (attn.v_tap_proj, 2)]
    # Last, because its rows are no multiple of 8.
    linears.append((attn.sink_proj, 0))
    return [(linear.qweight.data, row) for linear, row in linears]


def _controller_table(loop: LayerLoop, names: tuple[str, ...]) -> torch.Tensor:
    rows = []
    for matrix in ("down", "gain", "forget"):
        weights = [getattr(getattr(loop, name), matrix).qweight for name in names]
        if any(w.dtype != torch.float16 or not w.is_contiguous() for w in weights):
            raise ValueError(f"unexpected layout of a loop controller's {matrix}")
        rows.append([w.data_ptr() for w in weights])
    return torch.tensor(rows, dtype=torch.int64, device=loop.message_query.device)


def logits(hidden_states: torch.Tensor, weight: torch.Tensor) -> Optional[torch.Tensor]:
    """[T, vocabulary] fp16 of a decode step, reading ``weight`` as fast as the memory allows; None where that does not apply."""
    if not merged_steps.enabled(hidden_states):
        return None
    if (
        not 0 < hidden_states.shape[0] <= step.MAX_TOKENS
        or hidden_states.dtype != torch.float16
        or weight.dtype != torch.float16
        or weight.shape[1] % 768
    ):
        return None
    table = step.inkling2_dense_table([(weight.data, 0)])
    out = step.inkling2_dense(hidden_states.contiguous()[:, None], table)
    return out.contiguous()


class _LayerTables:
    """The kernels' lists of a layer's matrices. They hold addresses: made again if the weights moved."""

    def __init__(self, layer: Inkling2Layer):
        matrices = _projections(layer)
        self.key = matrices[0][0].data_ptr()
        self.sizes = [weight.shape[0] for weight, _ in matrices]
        self.separate = step.inkling2_dense_table(matrices)
        self.shared = step.inkling2_dense_table([(weight, 0) for weight, _ in matrices])
        self.output = step.inkling2_dense_table([(layer.attn.o_proj.qweight.data, 0)])
        self.norms = None
        if layer.is_local:
            self.norms = layer.attn_norm.weight[None]
        else:
            norms = (layer.attn_q_norm, layer.attn_k_norm, layer.attn_v_norm)
            self.norms = torch.stack([norm.weight for norm in norms])
        self.controllers = self.expert_controller = None
        if layer.loop is not None:
            self.controllers = _controller_table(layer.loop, ("q", "k", "v"))
            self.expert_controller = _controller_table(layer.loop, ("ffn",))

    @classmethod
    def of(cls, layer: Inkling2Layer) -> _LayerTables:
        tables = layer.merged_tables
        if tables is None or tables.key != layer.attn.q_proj.qweight.data_ptr():
            tables = layer.merged_tables = cls(layer)
        return tables


class _Step:
    def __init__(self, model, tau: torch.Tensor, forward_batch: ForwardBatch):
        self.model = model
        self.config = model.config
        self.rank = model.config.loop_config["gate_rank"] if model.config.loop_core_layers else 64  # fmt: skip
        self.tau = tau
        self.forward_batch = forward_batch
        self.conv_state: Optional[step.ConvState] = None
        # An output that has not been through its convolution yet
        self.pending: dict = {}

    def _window(self, conv: ShortConv, state_layer: int) -> torch.Tensor:
        """The windows of a convolution for a layer visit."""
        conv.layer_id = state_layer
        if self.conv_state is None:
            # The same slots for every layer
            meta = conv._conv_state(self.forward_batch)
            mask, slots = self.forward_batch.mamba_track_mask, meta.track_cache_indices
            if mask is None or slots is None:
                mask = slots = None
            self.conv_state = step.ConvState(
                meta.precomputed["safe_idx"],
                meta.precomputed["cache_mask"].view(-1),
                mask,
                slots,
            )
        return conv._sconv_cache()

    def _leave_pending(self, out: torch.Tensor, conv: ShortConv, state_layer: int):
        window = self._window(conv, state_layer)
        self.pending = dict(
            delta=out,
            conv_weight=conv._weight_2d(),
            conv_cache=window,
            conv_state=self.conv_state,
        )

    def mix(self, x, states, finished, queries, **kwargs) -> step.Mixed:
        pending, self.pending = self.pending, {}
        return step.inkling2_mix(
            x,
            states,
            finished,
            queries,
            rank=self.rank,
            mix_eps=_MIX_EPS,
            norm_eps=self.config.rms_norm_eps,
            **pending,
            **kwargs,
        )

    def _attention(self, layer, tables, inputs, normalize: bool, pass_idx: int):
        """inputs [T, 1 or 3, D]: fp16, or fp32 before their norms."""
        attn, eps = layer.attn, self.config.rms_norm_eps
        radix = attn.attn[pass_idx]
        table = tables.separate if inputs.shape[1] == 3 else tables.shared
        projected = step.inkling2_dense(
            inputs, table, tables.norms if normalize else None, eps
        ).split(tables.sizes, dim=1)
        q, gate, rel, k, v, *taps, sinks = projected
        caches = [self._window(c, radix.layer_id) for c in (attn.k_conv, attn.v_conv)]
        weights = [
            conv.static_w if conv.dynamic else conv._weight_2d()
            for conv in (attn.k_conv, attn.v_conv)
        ]
        q, k, v, bias = step.inkling2_heads(
            self.config.hidden_size,
            self.rank,
            q,
            rel,
            k,
            v,
            tuple(taps) or None,
            tuple(weights),
            tuple(caches),
            self.conv_state,
            attn.q_clip,
            attn.rel_clip,
            attn.rel_bias,
            None if attn.is_local else self.tau,
            qk_clip=attn.qk_clip,
            rel_clip=attn.rel_threshold,
            value_eps=attn.value_eps,
        )
        out = radix(q, k, v, self.forward_batch, rel_bias=bias, gate_sink=(gate, sinks))
        out = step.inkling2_dense(out[:, None], tables.output)
        if get_parallel().attn_tp_size > 1:
            out = tensor_model_parallel_all_reduce(out)
        self._leave_pending(out, layer.attn_conv, radix.layer_id)

    def visit(self, layer, x, states, finished: int, pass_idx: int, bank):
        """One visit of a layer. Returns x (still without the experts' output, which is pending) and the
        number of finished blocks."""
        tables = _LayerTables.of(layer)
        queries, loop = layer.attn_res_query, layer.loop
        if queries is not None:
            queries = queries.view(-1, x.shape[1])
        if bank is None:
            mixed = self.mix(x, states, finished, queries, norm=tables.norms)
            inputs = mixed.out
        else:
            mixed = self.mix(
                x,
                states,
                finished,
                queries,
                controllers=3,
                bank=bank,
                message_queries=loop.message_query,
            )
            inputs = step.inkling2_control(mixed, tables.controllers, self.rank)
        before = mixed.x
        self._attention(layer, tables, inputs, bank is not None, pass_idx)

        finished += layer.starts_block
        kwargs = dict(add=not layer.starts_block)
        queries, norm = layer.mlp_res_query[None], layer.mlp_norm
        if bank is None:
            mixed = self.mix(
                before, states, finished, queries, norm=norm.weight[None], **kwargs
            )
            expert_in, logits = step.inkling2_router(
                mixed.out[:, 0], layer.mlp.gate, self.rank
            )
        else:
            mixed = self.mix(
                before,
                states,
                finished,
                queries,
                controllers=1,
                messages=mixed.messages,
                **kwargs,
            )
            expert_in = step.inkling2_control(
                mixed, tables.expert_controller, self.rank
            )
            expert_in, logits = step.inkling2_router(
                expert_in[:, 0], layer.mlp.gate, self.rank, norm.weight, norm.eps
            )
        out = layer.mlp.experts_of(expert_in, logits)
        self._leave_pending(out, layer.mlp_conv, layer.cache_layers[pass_idx])
        return before, mixed.x, finished


def run(
    model: Inkling2GGUFModel,
    x: torch.Tensor,
    tau: torch.Tensor,
    forward_batch: ForwardBatch,
) -> torch.Tensor:
    """x [T, D] fp32: the normalized embeddings. Returns the normalized output, fp16."""
    config = model.config
    this = _Step(model, tau, forward_batch)
    states = x.new_empty(x.shape[0], step.MAX_STATES, x.shape[1])
    core = config.loop_core_layers
    finished = 0

    def visit(i, pass_idx=0, bank=None):
        nonlocal x, finished
        before, x, finished = this.visit(
            model.layers[i], x, states, finished, pass_idx, bank
        )
        return before

    for i in range(core.start if core else 0):
        visit(i)
    if core:
        prelude, prelude_blocks, bank = x, finished, None
        for pass_idx in range(config.loop_config["num_passes"]):
            if pass_idx > 0:
                # The last pass ends with its normalized output behind its blocks.
                x = this.mix(x, states, finished, None).x
                bank = states[:, prelude_blocks + 1 : finished + 1].clone()
                x, finished = prelude, prelude_blocks
            for i in core:
                before = visit(i, pass_idx, bank)
                if pass_idx == 0 and i == core.start:
                    prelude = before
    for i in range(core.stop if core else 0, len(model.layers)):
        visit(i)
    mixed = this.mix(
        x, states, finished, model.res_query[None], norm=model.norm.weight[None]
    )
    return mixed.out[:, 0]
