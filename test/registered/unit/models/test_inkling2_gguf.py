"""Inkling 2 from a GGUF on CPU: a tiny random looped file runs through the config,
name map, weight rewrites and model classes, and is compared with an independent
transcription of llama.cpp's graph over the file's own tensors."""

import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import gguf
import numpy as np
import torch
import torch.nn.functional as F

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.kernels.ops.moe.situ_moe_pascal import unpack_nvfp4  # noqa: E402
from sglang.srt.configs.inkling2_gguf import Inkling2GGUFConfig  # noqa: E402
from sglang.srt.layers.quantization.gguf import GGUFConfig  # noqa: E402
from sglang.srt.layers.radix_attention import RadixAttention  # noqa: E402
from sglang.srt.model_executor.forward_batch_info import ForwardMode  # noqa: E402
from sglang.srt.model_loader.gguf_name_maps import (  # noqa: E402
    GGUF_HF_NAME_MAP_BUILDERS,
    GGUF_WEIGHT_TRANSFORMS,
)
from sglang.srt.model_loader.weight_utils import (  # noqa: E402
    gguf_quant_weights_iterator,
)
from sglang.srt.models import inkling2_gguf  # noqa: E402
from sglang.srt.models.inkling2_gguf import Inkling2GGUFForCausalLM  # noqa: E402
from sglang.srt.pascal import host_exchange, inkling2_step  # noqa: E402
from sglang.srt.runtime_context import get_parallel  # noqa: E402

register_cpu_ci(est_time=25, suite="base-a-test-cpu")

VOCAB, PADDED, HIDDEN, INTER = 120, 128, 64, 128
HEADS, KV_HEADS, HEAD_DIM, D_REL, EXTENT, WINDOW = 4, 2, 32, 4, 6, 6
EXPERTS, TOP_K, SCALE, TAPS = 6, 2, 8.0, 4
QK_CLIP, REL_CLIP, BETA, LINEAR_BETA, CAP = 5.0, 1.5, 4.0, 25.0, 30.0
FLOOR, ALPHA = 4, 0.1
LAYERS, BLOCK = 8, 2
LOCAL = [True, False] * (LAYERS // 2)
# Two blocks in the looped core, so that a pass hands on a block and its output
START, END, PASSES, RANK = 2, 6, 3, 8
# The last layer's experts are BF16, the others NVFP4.
NVFP4_LAYERS = LAYERS - 1
NVFP4 = gguf.GGMLQuantizationType.NVFP4


def _write_gguf(path: Path) -> None:
    rng = np.random.default_rng(3)
    writer = gguf.GGUFWriter(str(path), "inkling2_loop")
    p = "inkling2_loop."
    for key, value in {
        "block_count": LAYERS,
        "context_length": 4096,
        "embedding_length": HIDDEN,
        "expert_feed_forward_length": INTER,
        "expert_count": EXPERTS,
        "expert_used_count": TOP_K,
        "vocab_size": PADDED,
        "vocab_size_unpadded": VOCAB,
        "attention.key_length": HEAD_DIM,
        "attention.key_length_swa": HEAD_DIM,
        "attention.sliding_window": WINDOW,
        "attention.relative_length": D_REL,
        "attention.relative_extent": EXTENT,
        "attention.log_scale_floor": FLOOR,
        "shortconv.l_cache": TAPS,
        "attn_res.block_size": BLOCK,
        "loop.start": START,
        "loop.end": END,
        "loop.count": PASSES,
        "loop.gate_rank": RANK,
    }.items():
        writer.add_uint32(p + key, value)
    for key, value in {
        "expert_weights_scale": SCALE,
        "attention.layer_norm_rms_epsilon": 1e-6,
        "attention.qk_clip": QK_CLIP,
        "attention.relative_clip": REL_CLIP,
        "attention.log_scale_alpha": ALPHA,
        "activation.situ_beta": BETA,
        "activation.situ_linear_beta": LINEAR_BETA,
        "final_logit_softcapping": CAP,
    }.items():
        writer.add_float32(p + key, value)
    writer.add_bool(p + "loop.varying", False)
    writer.add_array(p + "attention.head_count", [HEADS] * LAYERS)
    writer.add_array(p + "attention.head_count_kv", [KV_HEADS] * LAYERS)
    writer.add_array(p + "attention.sliding_window_pattern", LOCAL)

    def normal(*shape, size=1.5):
        return (rng.standard_normal(shape) * size / np.sqrt(shape[-1])).astype("f4")

    def bf16(name, *shape, size=1.5):
        kind = gguf.GGMLQuantizationType.BF16
        data = gguf.quantize(normal(*shape, size=size), kind)
        writer.add_tensor(name, data, raw_dtype=kind)

    def fp32(name, *shape):
        writer.add_tensor(name, normal(*shape))

    def around_one(name, *shape):
        writer.add_tensor(name, rng.uniform(0.5, 1.5, shape).astype("f4"))

    def nvfp4(name, experts, rows, columns):
        blocks = rng.integers(0, 256, (experts, rows, columns // 64, 36), dtype="u1")
        blocks[..., :4] = rng.integers(0x40, 0x60, blocks[..., :4].shape)
        writer.add_tensor(f"{name}.weight", blocks.reshape(experts, rows, -1),
                          raw_dtype=NVFP4)  # fmt: skip
        # Brings the weights to the size of the other matrices'.
        scales = rng.uniform(0.5, 1.5, experts) * 0.02 / columns**0.5
        writer.add_tensor(f"{name}.scale", scales.astype("f4"))

    bf16("token_embd.weight", PADDED, HIDDEN, size=8)
    around_one("token_embd_norm.weight", HIDDEN)
    around_one("output_norm.weight", HIDDEN)
    fp32("output_res_query.weight", HIDDEN)
    bf16("output.weight", PADDED, HIDDEN, size=8)
    for i, local in enumerate(LOCAL):
        blk = f"blk.{i}."
        for name, rows in {
            "attn_q": HEADS * HEAD_DIM,
            "attn_gate": HEADS * HEAD_DIM,
            "attn_k": KV_HEADS * HEAD_DIM,
            "attn_v": KV_HEADS * HEAD_DIM,
            "attn_rel": HEADS * D_REL,
            "attn_sink_proj": HEADS,
        }.items():
            bf16(f"{blk}{name}.weight", rows, HIDDEN)
        bf16(blk + "attn_output.weight", HIDDEN, HEADS * HEAD_DIM)
        around_one(blk + "attn_q_clip.weight", HEADS, HEAD_DIM)
        around_one(blk + "attn_rel_clip.weight", HEADS, D_REL)
        writer.add_tensor(blk + "attn_rel_bias.weight", normal(EXTENT, D_REL, size=3))
        for name, channels in {
            "attn_k_conv": KV_HEADS * HEAD_DIM,
            "attn_v_conv": KV_HEADS * HEAD_DIM,
            "attn_post_conv": HIDDEN,
            "ffn_post_conv": HIDDEN,
        }.items():
            fp32(f"{blk}{name}.weight", channels, TAPS)
        if local:
            around_one(blk + "attn_norm.weight", HIDDEN)
        else:
            for name in "qkv":
                around_one(f"{blk}attn_{name}_inp_norm.weight", HIDDEN)
            for name in "kv":
                bf16(f"{blk}attn_{name}_conv_proj.weight", TAPS * KV_HEADS, HIDDEN)
        if i > 0:
            fp32(blk + "attn_res_query.weight", *([HIDDEN] if local else [3, HIDDEN]))
        fp32(blk + "ffn_res_query.weight", HIDDEN)
        around_one(blk + "ffn_norm.weight", HIDDEN)
        fp32(blk + "ffn_gate_inp.weight", EXPERTS, HIDDEN)
        writer.add_tensor(
            blk + "exp_probs_b.bias", rng.uniform(-0.4, 0.4, EXPERTS).astype("f4")
        )
        if i < NVFP4_LAYERS:
            nvfp4(blk + "ffn_gate_up_exps", EXPERTS, 2 * INTER, HIDDEN)
            nvfp4(blk + "ffn_down_exps", EXPERTS, HIDDEN, INTER)
        else:
            bf16(blk + "ffn_gate_up_exps.weight", EXPERTS, 2 * INTER, HIDDEN)
            bf16(blk + "ffn_down_exps.weight", EXPERTS, HIDDEN, INTER)
        if START <= i < END:
            fp32(blk + "loop_msg_query.weight", 4, HIDDEN)
            for name in ("q", "k", "v", "ffn"):
                bf16(f"{blk}loop_{name}_ctrl_down.weight", RANK, 2 * HIDDEN)
                bf16(f"{blk}loop_{name}_ctrl_gain.weight", HIDDEN, RANK)
                bf16(f"{blk}loop_{name}_ctrl_forget.weight", HIDDEN, RANK)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


# ---------------------------------------------------------------------------
# Reference: llama.cpp's src/models/inkling2.cpp and inkling2-loop.cpp
# ---------------------------------------------------------------------------


def _norm(x, weight=1.0):
    return x / (x.square().mean(-1, keepdim=True) + 1e-6).sqrt() * weight


def _clip(x, limit):
    return x * (limit / x.norm(dim=-1, keepdim=True)).clamp(max=1)


def _unpack_nvfp4(data):
    """One value at a time, from ggml's description of the block."""
    values = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    out = []
    for block in data.reshape(-1, 36).tolist():
        for group in range(4):
            exponent, mantissa = block[group] >> 3, block[group] & 7
            scale = (
                (1 + mantissa / 8) * 2.0 ** (exponent - 7)
                if exponent
                else mantissa / 8 * 2.0**-6
            )
            chunk = block[4 + 8 * group : 12 + 8 * group]
            for nibble in [b & 15 for b in chunk] + [b >> 4 for b in chunk]:
                sign = -1 if nibble & 8 else 1
                out.append(sign * values[nibble & 7] * scale)
    return torch.tensor(out).reshape(*data.shape[:-1], -1)


class _Reference:
    def __init__(self, path: Path):
        self.tensors = {}
        for t in gguf.GGUFReader(str(path)).tensors:
            if t.tensor_type == NVFP4:
                self.tensors[t.name] = _unpack_nvfp4(np.array(t.data))
            else:
                data = gguf.dequantize(t.data, t.tensor_type).astype("f4")
                self.tensors[t.name] = torch.from_numpy(np.array(data))

    @staticmethod
    def _mix(blocks, cur, query):
        states = torch.stack([_norm(s) for s in [*blocks, cur]], 1)
        weights = (states @ query / HIDDEN**0.5).softmax(1)
        return (weights[..., None] * states).sum(1)

    @staticmethod
    def _convolve(x, static, dynamic=None):
        tokens, channels = x.shape
        out = x.clone()
        for t in range(tokens):
            for lag in range(min(TAPS, t + 1)):
                tap = static[:, TAPS - 1 - lag]
                if dynamic is not None:
                    tap = tap + dynamic[t].reshape(-1, TAPS)[:, lag].repeat_interleave(
                        HEAD_DIM
                    )
                out[t] += tap * x[t - lag]
        return out / ((1 if dynamic is None else 2) * TAPS + 1) ** 0.5

    def _control(self, w, name, cur, message):
        gate = torch.cat([_norm(cur), _norm(message)], -1)
        gate = gate @ w(f"loop_{name}_ctrl_down.weight").T
        gain = (gate @ w(f"loop_{name}_ctrl_gain.weight").T).tanh()
        forget = (gate @ w(f"loop_{name}_ctrl_forget.weight").T).tanh()
        return (1 - forget) * cur + gain * message

    def _attention(self, w, local, q_in, k_in, v_in):
        tokens = q_in.shape[0]
        heads = (tokens, HEADS, -1)

        def key_value(name, x):
            taps = None if local else x @ w(f"attn_{name}_conv_proj.weight").T
            x = x @ w(f"attn_{name}.weight").T
            x = self._convolve(x, w(f"attn_{name}_conv.weight"), taps)
            return x.reshape(tokens, KV_HEADS, HEAD_DIM)

        q = (q_in @ w("attn_q.weight").T).reshape(heads) * w("attn_q_clip.weight")
        r = (q_in @ w("attn_rel.weight").T).reshape(heads) * w("attn_rel_clip.weight")
        q, r = _clip(q, QK_CLIP), _clip(r, REL_CLIP)
        if not local:
            position = torch.arange(1, tokens + 1) / FLOOR
            tau = 1 + ALPHA * position.clamp_min(1).log()[:, None, None]
            q, r = q * tau, r * tau
        k = _clip(key_value("k", k_in), QK_CLIP)
        v = _norm(key_value("v", v_in))
        sinks = q_in @ w("attn_sink_proj.weight").T
        out = torch.zeros(tokens, HEADS, HEAD_DIM)
        for t in range(tokens):
            first = max(0, t - WINDOW + 1) if local else 0
            for h in range(HEADS):
                kv = h // (HEADS // KV_HEADS)
                scores = k[first : t + 1, kv] @ q[t, h] / HEAD_DIM**0.5
                for s in range(first, t + 1):
                    if t - s < EXTENT:
                        bias = w("attn_rel_bias.weight")[t - s] @ r[t, h]
                        scores[s - first] += bias
                probs = torch.cat([scores, sinks[t, h][None]]).softmax(0)[:-1]
                out[t, h] = probs @ v[first : t + 1, kv]
        gate = (q_in @ w("attn_gate.weight").T).sigmoid()
        out = (out.reshape(tokens, -1) * gate) @ w("attn_output.weight").T
        return self._convolve(out, w("attn_post_conv.weight"))

    def _moe(self, w, x):
        scores = (x @ w("ffn_gate_inp.weight").T).sigmoid()
        chosen = (scores + w("exp_probs_b.bias")).topk(TOP_K).indices
        out = torch.zeros_like(x)
        for t in range(x.shape[0]):
            weights = scores[t, chosen[t]]
            weights = weights / weights.sum() * SCALE
            for weight, e in zip(weights, chosen[t]):
                matrices = []
                for name in ("ffn_gate_up_exps", "ffn_down_exps"):
                    matrix = w(f"{name}.weight")[e]
                    if f"{name}.scale" in w.names:
                        matrix = matrix * w(f"{name}.scale")[e]
                    matrices.append(matrix)
                gate, up = (matrices[0] @ x[t]).chunk(2)
                hidden = BETA * (gate / BETA).tanh() * gate.sigmoid()
                hidden = hidden * LINEAR_BETA * (up / LINEAR_BETA).tanh()
                out[t] += weight * (matrices[1] @ hidden)
        return self._convolve(out, w("ffn_post_conv.weight"))

    def _layer(self, i, cur, blocks, bank=None):
        def w(name):
            return self.tensors[f"blk.{i}.{name}"]

        prefix = f"blk.{i}."
        w.names = {n[len(prefix) :] for n in self.tensors if n.startswith(prefix)}
        local, start = LOCAL[i], cur
        inputs = [cur] * 3
        if i > 0:
            queries = w("attn_res_query.weight").reshape(-1, HIDDEN)
            inputs = [
                self._mix(blocks, cur, queries[0 if local else j]) for j in range(3)
            ]
        messages = None
        if bank is not None:
            messages = [self._mix(*bank, q) for q in w("loop_msg_query.weight")]
            inputs = [
                self._control(w, name, x, message)
                for name, x, message in zip("qkv", inputs, messages)
            ]
        norms = ["attn_norm"] * 3 if local else [f"attn_{n}_inp_norm" for n in "qkv"]
        inputs = [_norm(x, w(f"{n}.weight")) for x, n in zip(inputs, norms)]
        out = self._attention(w, local, *inputs)
        if i % BLOCK == 0:
            blocks = [*blocks, start]
            cur = out
        else:
            cur = start + out
        x = self._mix(blocks, cur, w("ffn_res_query.weight"))
        if messages is not None:
            x = self._control(w, "ffn", x, messages[3])
        return cur + self._moe(w, _norm(x, w("ffn_norm.weight"))), blocks

    def __call__(self, input_ids):
        t = self.tensors
        cur, blocks = _norm(t["token_embd.weight"][input_ids], t["token_embd_norm.weight"]), []  # fmt: skip
        for i in range(START):
            cur, blocks = self._layer(i, cur, blocks)
        prelude, bank = (cur, blocks), None
        for loop_pass in range(PASSES):
            if loop_pass:
                bank = (blocks[len(prelude[1]) + 1 :], cur)
            cur, blocks = prelude
            for i in range(START, END):
                cur, blocks = self._layer(i, cur, blocks, bank)
        for i in range(END, LAYERS):
            cur, blocks = self._layer(i, cur, blocks)
        cur = self._mix(blocks, cur, t["output_res_query.weight"])
        logits = _norm(cur, t["output_norm.weight"]) @ t["output.weight"].T
        return CAP * (logits / CAP).tanh()


# ---------------------------------------------------------------------------
# Stand-ins for the GPU kernels
# ---------------------------------------------------------------------------


def _dense_attention(layer, q, k, v, forward_batch, rel_bias, return_lse):
    """The Triton backend's contract for a prompt with a relative bias. CUDA extend takes no gate_sink."""
    tokens, heads = q.shape[0], layer.tp_q_head_num
    repeat = heads // layer.tp_k_head_num
    q = q.float().view(tokens, heads, -1)
    k, v = (
        x.float().view(tokens, layer.tp_k_head_num, -1).repeat_interleave(repeat, 1)
        for x in (k, v)
    )
    distance = torch.arange(tokens)[:, None] - torch.arange(tokens)
    scores = torch.einsum("thd,shd->ths", q, k) * layer.scaling
    near = (distance >= 0) & (distance < rel_bias.shape[-1])
    index = distance.clamp(0, rel_bias.shape[-1] - 1)[:, None].expand(-1, heads, -1)
    scores = scores + rel_bias.float().gather(2, index) * near[:, None]
    visible = distance >= 0
    if layer.sliding_window_size > 0:
        visible &= distance <= layer.sliding_window_size
    scores = scores.masked_fill(~visible[:, None], float("-inf"))
    out = torch.einsum("ths,shd->thd", scores.softmax(-1), v)
    return out.flatten(1).to(rel_bias.dtype), scores.logsumexp(-1)


def _gate_sink(output, gate, lse, sinks, *, output_dtype):
    heads = sinks.shape[1]
    out = output.unflatten(1, (heads, -1)) * (lse - sinks).sigmoid()[..., None]
    return (out.flatten(1) * gate.sigmoid()).to(output_dtype)


def _short_convolution(conv, x, forward_batch, state_layer, taps=None, rows=None):
    """The kernel's contract: static taps [D, W] oldest first; with input-dependent
    ones, static [W, D] newest first."""
    width = conv.kernel_size[0]
    padded = F.pad(x.float(), (0, 0, width - 1, 0))
    out = x.float().clone()
    for lag in range(width):
        if taps is None:
            weight = conv.weight[:, 0, width - 1 - lag].float()
        else:
            heads = taps.shape[1]
            dynamic = taps[:, :, lag].float()
            weight = dynamic.repeat_interleave(x.shape[1] // heads, 1)
            weight = weight + conv.static_w[lag].float()
        out += weight * padded[width - 1 - lag : padded.shape[0] - lag]
    scale = (width * (1 if taps is None else 2) + 1) ** -0.5
    return (out * scale).to(x.dtype)[rows or slice(None)]


def _tau(positions, n_floor, alpha):
    return 1 + alpha * ((positions + 1) / n_floor).clamp_min(1).log()


class _TinyFile(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.path = Path(directory.name) / "tiny.gguf"
        _write_gguf(cls.path)
        cls.config = Inkling2GGUFConfig.from_gguf(str(cls.path))

    @contextmanager
    def _loaded(self, tp_size=1, tp_rank=0):
        group = SimpleNamespace(
            world_size=tp_size, rank_in_group=tp_rank, cpu_group=None
        )
        previous = torch.get_default_dtype()
        with (
            published_topology(
                tp_size=tp_size, device="cpu", ranks=dict(world_rank=tp_rank)
            ),
            get_parallel().override(tp_group=group, attn_tp_group=group),
        ):
            torch.set_default_dtype(torch.float16)
            try:
                model = Inkling2GGUFForCausalLM(self.config, GGUFConfig())
                name_map = GGUF_HF_NAME_MAP_BUILDERS["inkling2_gguf"](self.config)
                weights = gguf_quant_weights_iterator(str(self.path), name_map)
                transform = GGUF_WEIGHT_TRANSFORMS["inkling2_gguf"]
                model.load_weights(transform(self.config, weights))
            finally:
                torch.set_default_dtype(previous)
            for module in model.modules():
                if hasattr(module, "materialize_gguf_weights"):
                    module.materialize_gguf_weights()
            yield model


class _OtherCardIdle:
    """A host exchange whose other card adds nothing. Rows that have not been asked for
    are NaN: a span must not depend on what arrives after it."""

    def __init__(self):
        self.taken = 0

    def reserve(self, *, rows, width, dtype):
        return [torch.full((n, width), float("nan"), dtype=dtype) for n in rows]

    def send(self, x):
        pass

    def receive(self, parts):
        def arriving(part):
            def get():
                self.taken += 1
                return part.zero_()

            return SimpleNamespace(get=get)

        return [arriving(part) for part in parts]


def _to_fp32(model):
    for module in model.modules():
        if hasattr(module, "out_dtype"):
            module.out_dtype = torch.float32
    for param in model.parameters():
        if param.dtype == torch.float16:
            param.data = param.data.float()


class TestAgainstReference(_TinyFile):
    def _error(self, fp32: bool, spans=None) -> float:
        input_ids = torch.tensor([3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8])
        with (
            self._loaded() as model,
            patch.object(RadixAttention, "forward", _dense_attention),
            patch.object(inkling2_gguf.ShortConv, "forward", _short_convolution),
            patch.object(inkling2_gguf, "compute_log_scaling_tau", _tau),
            patch.object(inkling2_gguf, "gate_sink", _gate_sink),
            torch.no_grad(),
        ):
            if spans is not None:
                exchange = _OtherCardIdle()
                for patched in (
                    patch.object(inkling2_gguf, "_spans", lambda *_: spans),
                    patch.object(
                        host_exchange, "get_host_exchange", lambda _: exchange
                    ),
                ):
                    self.enterContext(patched)
            if fp32:
                _to_fp32(model)
            batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
            hidden = model.model(input_ids, torch.arange(len(input_ids)), batch)
        if spans is not None:
            # attention and experts of each visit
            visits = LAYERS + (PASSES - 1) * (END - START)
            self.assertEqual(exchange.taken, 2 * len(spans) * visits)
        logits = model.logits_processor._compute_lm_head(hidden, model.lm_head)
        logits = CAP * (logits / CAP).tanh()
        expected = _Reference(self.path)(input_ids)
        self.assertGreater(expected.std().item(), 1.0)
        return ((logits - expected).norm() / expected.norm()).item()

    def test_logits_match_llama_cpp_graph(self):
        # Without FP16 rounding, which grows over the 16 layer visits.
        self.assertLess(self._error(fp32=True), 2e-4)

    def test_spans_of_a_prompt_match_too(self):
        spans = [slice(0, 5), slice(5, 7), slice(7, 12)]
        self.assertLess(self._error(fp32=True, spans=spans), 2e-4)

    def test_fp16_stays_close(self):
        self.assertLess(self._error(fp32=False), 0.05)


class _StepKernels:
    """What the kernels of the merged decode step compute (kernels/ops/attention/inkling2_step_pascal.py), one token at
    a time. A table holds tensors here, not their addresses."""

    @staticmethod
    def _convolve(x, weight, cache, slot, taps=None):
        window = torch.cat([cache[slot], x])
        if taps is not None:
            weight = weight + taps.view(-1, TAPS).t().repeat_interleave(HEAD_DIM, 1)
            weight = weight.flip(0).t()
        cache[slot] = window[1:]
        scale = (TAPS * (1 if taps is None else 2) + 1) ** -0.5
        return ((window.t() * weight).sum(1)[None] + x) * scale

    def mix(
        self, x, states, finished, queries, *, rank, mix_eps, norm_eps, delta=None,
        conv_weight=None, conv_cache=None, conv_state=None, add=True, norm=None,
        controllers=0, bank=None, message_queries=None, messages=None,
    ):  # fmt: skip
        if delta is not None:
            out = self._convolve(delta, conv_weight, conv_cache, conv_state.slots[0])
            x = x + out if add else out
        states[:, finished] = inkling2_gguf.rms_normalize(x, mix_eps)
        mixes = x[:, None]
        if queries is not None:
            mixes = inkling2_gguf.depth_mix(states[:, : finished + 1], queries)
        if bank is not None:
            messages = inkling2_gguf.depth_mix(bank, message_queries)
        out = pairs = None
        if controllers:
            mixes = mixes.expand(1, controllers, -1)
            taken = messages[:, :3] if controllers == 3 else messages[:, 3:]
            pairs = [inkling2_gguf.rms_normalize(m, mix_eps) for m in (mixes, taken)]
            pairs = torch.cat(pairs, -1)
        elif norm is not None:
            out = inkling2_gguf.rms_normalize(mixes, norm_eps) * norm
        return inkling2_step.step.Mixed(x, out, messages, mixes, pairs)

    @staticmethod
    def control(mixed, table, rank):
        count, out = mixed.mixes.shape[1], []
        for c, (down, gain, forget) in enumerate(zip(*table, strict=True)):
            hidden = mixed.pairs[:, c] @ down.t()
            gain, forget = ((hidden @ w.t()).tanh() for w in (gain, forget))
            message = mixed.messages[:, c if count == 3 else 3]
            out.append((1 - forget) * mixed.mixes[:, c] + gain * message)
        return torch.stack(out, 1)

    def heads(
        self, hidden, rank, q, rel, k, v, taps, weights, caches, state, q_scale,
        rel_scale, rel_table, tau, *, qk_clip, rel_clip, value_eps,
    ):  # fmt: skip
        k, v = (
            self._convolve(x, w, cache, state.slots[0], t).view(1, -1, HEAD_DIM)
            for x, w, cache, t in zip((k, v), weights, caches, taps or (None, None))
        )
        clip, tau = inkling2_gguf.l2_clip, 1 if tau is None else tau
        q = clip(q.view(1, -1, HEAD_DIM) * q_scale, qk_clip) * tau
        rel = clip(rel.view(1, -1, D_REL) * rel_scale, rel_clip) * tau
        v = inkling2_gguf.rms_normalize(v, value_eps)
        return *(x.flatten(1) for x in (q, clip(k, qk_clip), v)), rel @ rel_table.t()

    @staticmethod
    def dense(x, table, norm=None, eps=0.0):
        if norm is not None:
            x = inkling2_gguf.rms_normalize(x, eps) * norm
        return torch.cat([x[:, row] @ weight.t() for weight, row in table], 1)

    @staticmethod
    def router(x, gate, rank, norm=None, eps=0.0):
        if norm is not None:
            x = inkling2_gguf.rms_normalize(x, eps) * norm
        return x, x @ gate.t()

    @staticmethod
    def controller_table(loop, names):
        return [
            [getattr(getattr(loop, name), matrix).qweight for name in names]
            for matrix in ("down", "gain", "forget")
        ]


class TestMergedDecodeStep(_TinyFile):
    """srt/pascal/inkling2_step.py, token by token, with stand-ins for its kernels."""

    def test_matches_reference(self):
        input_ids = torch.tensor([3, 1, 4, 1, 5, 9, 2, 6])
        kernels, windows, seen = _StepKernels(), {}, {}

        def window(conv):
            size = conv.static_w.shape[1] if conv.dynamic else conv.weight.shape[0]
            key = (conv.layer_id, conv.sconv_type)
            return windows.setdefault(key, torch.zeros(2, TAPS - 1, size))

        def attention(layer, q, k, v, forward_batch, rel_bias, gate_sink):
            rows = seen.setdefault(layer.layer_id, [])
            rows.append((q, k, v, rel_bias, *gate_sink))
            q, k, v, bias, gate, sinks = (torch.cat(x) for x in zip(*rows))
            out, lse = _dense_attention(layer, q, k, v, forward_batch, bias, True)
            return _gate_sink(out, gate, lse, sinks, output_dtype=out.dtype)[-1:]

        state = SimpleNamespace(
            precomputed=dict(
                safe_idx=torch.tensor([1]), cache_mask=torch.tensor([True])
            ),
            track_cache_indices=None,
        )
        batch = SimpleNamespace(forward_mode=ForwardMode.DECODE, mamba_track_mask=None)
        step, conv = inkling2_step.step, inkling2_gguf.ShortConv
        with (
            self._loaded() as model,
            patch.object(RadixAttention, "forward", attention),
            patch.object(conv, "_sconv_cache", window),
            patch.object(conv, "_conv_state", lambda *_: state),
            patch.object(inkling2_gguf, "compute_log_scaling_tau", _tau),
            patch.object(inkling2_step, "applies", lambda *_: True),
            patch.object(inkling2_step, "_controller_table", kernels.controller_table),
            patch.object(step, "inkling2_dense_table", lambda matrices: matrices),
            patch.object(step, "inkling2_mix", kernels.mix),
            patch.object(step, "inkling2_control", kernels.control),
            patch.object(step, "inkling2_heads", kernels.heads),
            patch.object(step, "inkling2_dense", kernels.dense),
            patch.object(step, "inkling2_router", kernels.router),
            torch.no_grad(),
        ):
            _to_fp32(model)
            hidden = torch.cat(
                [
                    model.model(input_ids[i : i + 1], torch.tensor([i]), batch)
                    for i in range(len(input_ids))
                ]
            )
        logits = CAP * (hidden @ model.lm_head.qweight.t() / CAP).tanh()
        expected = _Reference(self.path)(input_ids)
        self.assertLess(((logits - expected).norm() / expected.norm()).item(), 2e-4)


class TestTensorParallelShards(_TinyFile):
    def test_ranks_split_heads_and_expert_columns(self):
        with self._loaded() as model:
            whole = dict(model.named_parameters())
        shards = []
        for rank in range(2):
            with self._loaded(tp_size=2, tp_rank=rank) as model:
                shards.append(dict(model.named_parameters()))
        # A full-attention layer in the loop, and the one with FP16 experts
        for layer in (3, 7):
            path = f"model.layers.{layer}."
            for name, dim in {
                "attn.q_proj.qweight": 0,
                "attn.k_tap_proj.qweight": 0,
                "attn.o_proj.qweight": 1,
                "attn.q_clip": 0,
                "attn.k_conv.static_w": 1,
            }.items():
                joined = torch.cat([shard[path + name] for shard in shards], dim)
                torch.testing.assert_close(joined, whole[path + name], rtol=0, atol=0)
            down = [
                m if m.is_floating_point() else unpack_nvfp4(m, columns)
                for m, columns in (
                    *((s[path + "mlp.experts.down"], INTER // 2) for s in shards),
                    (whole[path + "mlp.experts.down"], INTER),
                )
            ]
            torch.testing.assert_close(torch.cat(down[:2], 2), down[2], rtol=0, atol=0)
            gate_up = [s[path + "mlp.experts.gate_up"] for s in shards]
            joined = torch.cat([g.unflatten(1, (2, -1)) for g in gate_up], 2)
            expected = whole[path + "mlp.experts.gate_up"]
            torch.testing.assert_close(joined.flatten(1, 2), expected, rtol=0, atol=0)

    def test_missing_weight_is_an_error(self):
        # Uninitialized memory would serve as plausible-looking garbage.
        name_map = GGUF_HF_NAME_MAP_BUILDERS["inkling2_gguf"](self.config)
        del name_map["blk.2.ffn_down_exps.scale"]
        with patch.dict(
            GGUF_HF_NAME_MAP_BUILDERS, {"inkling2_gguf": lambda config: name_map}
        ):
            with self.assertRaisesRegex(ValueError, "down_scale"):
                with self._loaded():
                    pass


if __name__ == "__main__":
    unittest.main()
