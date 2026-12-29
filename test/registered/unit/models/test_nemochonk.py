"""NemoChonk (Mistral 5 Nano) from a GGUF on CPU: a tiny random file runs through
the config, name map, weight rewrites and model classes, and is compared with an
independent transcription of llama.cpp's graph over the file's own tensors."""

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
from tokenizers import Regex
from tokenizers.pre_tokenizers import Split

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.configs.nemochonk import (  # noqa: E402
    NemoChonkConfig,
    mtp_draft_config,
)
from sglang.srt.hf_transformers.gguf_native import (  # noqa: E402
    _PRE_TOKENIZER_REGEX,
    build_gguf_tokenizer,
)
from sglang.srt.layers.logits_processor import LogitsProcessor  # noqa: E402
from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend  # noqa: E402
from sglang.srt.layers.quantization.gguf import GGUFConfig  # noqa: E402
from sglang.srt.layers.radix_attention import RadixAttention  # noqa: E402
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention  # noqa: E402
from sglang.srt.model_loader.gguf_name_maps import (  # noqa: E402
    GGUF_HF_NAME_MAP_BUILDERS,
    GGUF_WEIGHT_TRANSFORMS,
)
from sglang.srt.model_loader.weight_utils import (  # noqa: E402
    gguf_quant_weights_iterator,
)
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402
from sglang.srt.models.nemochonk import NemoChonkForCausalLM  # noqa: E402
from sglang.srt.models.nemochonk_mtp import NemoChonkForCausalLMMTP  # noqa: E402
from sglang.srt.pascal.moe_gguf import repack_mxfp4  # noqa: E402
from sglang.srt.runtime_context import get_flags, get_parallel  # noqa: E402

register_cpu_ci(est_time=25, suite="base-a-test-cpu")

# The vocabulary is a whole number of padding units (64) on each of two ranks.
VOCAB, HIDDEN, LATENT, FF = 128, 64, 32, 48
HEADS, HEAD_DIM = 2, 32
INDEX_HEADS, INDEX_DIM = 2, 16
GDP_HEADS, KEY_DIM, VALUE_DIM, N, CONV = 2, 32, 16, 3, 4
EXPERTS, TOP_K, SCALE = 6, 2, 3.16
# A dense-FFN GDP block, a mixer-only one, and MoE blocks of both mixers.
KV_HEADS = [0, 0, 1, 0]
DENSE_FF = [FF, 0, 0, 0]
EXPERT_FF = [0, 0, FF, FF]


def _write_gguf(path: Path) -> None:
    rng = np.random.default_rng(5)
    writer = gguf.GGUFWriter(str(path), "nemochonk")
    prefix = "nemochonk."
    for key, value in {
        "block_count": len(KV_HEADS) + 1,
        "nextn_predict_layers": 1,
        "context_length": 4096,
        "embedding_length": HIDDEN,
        "attention.head_count": HEADS,
        "attention.key_length": HEAD_DIM,
        "expert_count": EXPERTS,
        "expert_used_count": TOP_K,
        "expert_shared_count": 1,
        "moe_latent_size": LATENT,
        "attention.indexer.head_count": INDEX_HEADS,
        "attention.indexer.key_length": INDEX_DIM,
        "attention.indexer.top_k": 2048,
        "ssm.conv_kernel": CONV,
        "ssm.group_count": GDP_HEADS,
        "ssm.state_size": KEY_DIM,
        "ssm.time_step_rank": GDP_HEADS,
        "ssm.inner_size": GDP_HEADS * VALUE_DIM,
        "hyper_connection.count": 3,
    }.items():
        writer.add_uint32(prefix + key, value)
    writer.add_float32(prefix + "attention.layer_norm_rms_epsilon", 1e-5)
    writer.add_float32(prefix + "attention.layer_norm_epsilon", 1e-6)
    writer.add_float32(prefix + "expert_weights_scale", SCALE)
    writer.add_bool(prefix + "expert_weights_norm", True)
    writer.add_string(prefix + "router_bias_space", "score")
    writer.add_array(prefix + "attention.head_count_kv", KV_HEADS + [1])
    writer.add_array(prefix + "feed_forward_length", DENSE_FF + [0])
    writer.add_array(prefix + "expert_feed_forward_length", EXPERT_FF + [FF])
    writer.add_token_list([f"t{i}" for i in range(VOCAB)])

    def matrix(name, *shape, dtype=np.float16):
        data = rng.standard_normal(shape) * 1.5 / np.sqrt(shape[-1])
        writer.add_tensor(name, data.astype(dtype))

    def bf16(name, *shape):
        data = (rng.standard_normal(shape) / np.sqrt(shape[-1])).astype(np.float32)
        kind = gguf.GGMLQuantizationType.BF16
        writer.add_tensor(name, gguf.quantize(data, kind), raw_dtype=kind)

    def vector(name, *shape, low=0.5, high=1.5):
        writer.add_tensor(name, rng.uniform(low, high, shape).astype(np.float32))

    bf16("token_embd.weight", VOCAB, HIDDEN)
    vector("output_norm.weight", HIDDEN)
    matrix("output.weight", VOCAB, HIDDEN)
    vector("hc_head_read.weight", 3)
    # The last block is the draft's: attention, the MoE and a plain residual.
    blocks = zip(KV_HEADS + [1], DENSE_FF + [0], EXPERT_FF + [FF])
    for i, (kv, dense, expert) in enumerate(blocks):
        blk = f"blk.{i}."
        trunk = i < len(KV_HEADS)

        def residual(kind, trunk=trunk):
            if not trunk:
                return
            vector(f"{blk}hc_{kind}_read.weight", 3)
            vector(f"{blk}hc_{kind}_write.weight", 3)
            mix = np.diag(rng.uniform(0.5, 1.0, 3)).astype(np.float32)
            writer.add_tensor(f"{blk}hc_{kind}_mix.weight", mix)

        vector(blk + "attn_norm.weight", HIDDEN)
        residual("attn")
        if kv:
            matrix(blk + "attn_q.weight", HEADS * HEAD_DIM, HIDDEN)
            bf16(blk + "attn_k.weight", HEAD_DIM, HIDDEN)
            bf16(blk + "attn_v.weight", HEAD_DIM, HIDDEN)
            matrix(blk + "attn_output.weight", HIDDEN, HEADS * HEAD_DIM)
            vector(blk + "indexer.q_norm.weight", HIDDEN)
            vector(blk + "indexer.q_norm.bias", HIDDEN)
            vector(blk + "indexer.k_norm.weight", INDEX_DIM)
            vector(blk + "indexer.k_norm.bias", INDEX_DIM)
            bf16(blk + "indexer.attn_q_b.weight", INDEX_HEADS * INDEX_DIM, HIDDEN)
            bf16(blk + "indexer.attn_k.weight", INDEX_DIM, HIDDEN)
            matrix(blk + "indexer.proj.weight", INDEX_HEADS, HIDDEN, dtype=np.float32)
        else:
            keys, values = GDP_HEADS * KEY_DIM, GDP_HEADS * VALUE_DIM
            matrix(blk + "attn_q.weight", keys, HIDDEN)
            matrix(blk + "attn_k.weight", N * keys, HIDDEN)
            matrix(blk + "attn_v.weight", N * values, HIDDEN)
            matrix(blk + "attn_gate.weight", values, HIDDEN)
            matrix(blk + "attn_output.weight", HIDDEN, values)
            bf16(blk + "ssm_alpha.weight", GDP_HEADS, HIDDEN)
            bf16(blk + "ssm_beta.weight", N * GDP_HEADS, HIDDEN)
            channels = (N + 1) * keys + N * values
            matrix(blk + "ssm_conv1d.weight", channels, CONV, dtype=np.float32)
            vector(blk + "ssm_a.weight", GDP_HEADS, low=-1.0, high=-0.1)
            vector(blk + "ssm_dt.bias", GDP_HEADS, low=-1.0, high=1.0)
            vector(blk + "ssm_norm.weight", values)
        if dense or expert:
            vector(blk + "ffn_norm.weight", HIDDEN)
            residual("ffn")
        if dense:
            matrix(blk + "ffn_up.weight", FF, HIDDEN)
            matrix(blk + "ffn_down.weight", HIDDEN, FF)
        if expert:
            vector(blk + "ffn_pre_exp_norm.weight", HIDDEN)
            if trunk:
                vector(blk + "hc_moe_read.weight", 3)
            matrix(blk + "ffn_gate_inp.weight", EXPERTS, HIDDEN, dtype=np.float32)
            vector(blk + "exp_probs_b.bias", EXPERTS, low=-0.4, high=0.4)
            matrix(blk + "ffn_latent_down.weight", LATENT, HIDDEN)
            matrix(blk + "ffn_latent_up.weight", HIDDEN, LATENT)
            vector(blk + "ffn_routed_norm.weight", LATENT)
            matrix(blk + "ffn_up_exps.weight", EXPERTS, FF, LATENT)
            matrix(blk + "ffn_down_exps.weight", EXPERTS, LATENT, FF)
            matrix(blk + "ffn_up_shexp.weight", FF, HIDDEN)
            matrix(blk + "ffn_down_shexp.weight", HIDDEN, FF)
    nextn = f"blk.{len(KV_HEADS)}.nextn."
    matrix(nextn + "eh_proj.weight", HIDDEN, 2 * HIDDEN)
    for name in ("enorm", "hnorm", "shared_head_norm"):
        vector(nextn + name + ".weight", HIDDEN)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


# ---------------------------------------------------------------------------
# Reference: llama.cpp's src/models/nemochonk.cpp, one token loop at a time
# ---------------------------------------------------------------------------


def _gdp_core(q, k, v, log_decay, beta):
    """``q [T, H, K]``, ``k/v [T, n, H, .]``, ``log_decay [T, H]``, ``beta [T, n, H]``."""
    state = torch.zeros(q.shape[1], v.shape[-1], q.shape[2])
    out = []
    for t in range(q.shape[0]):
        state = state * log_decay[t].exp()[:, None, None]
        for step in range(k.shape[1]):
            key = k[t, step]
            delta = v[t, step] - torch.einsum("hvk,hk->hv", state, key)
            state = state + torch.einsum("h,hv,hk->hvk", beta[t, step], delta, key)
        out.append(torch.einsum("hvk,hk->hv", state, q[t]))
    return torch.stack(out) / q.shape[2] ** 0.5


def _l2(x):
    return x / (x.square().sum(-1, keepdim=True) + 1e-6).sqrt()


def _rms(x, weight):
    return x / (x.square().mean(-1, keepdim=True) + 1e-5).sqrt() * weight


def _activation(x):
    return (16 * torch.tanh(x / 16)).clamp_min(0).square()


class _Reference:
    def __init__(self, path: Path):
        self.tensors = {
            t.name: torch.from_numpy(
                np.array(gguf.dequantize(t.data, t.tensor_type), dtype=np.float32)
            )
            for t in gguf.GGUFReader(str(path)).tensors
        }

    def _gdp(self, w, x):
        tokens = x.shape[0]
        mixed = torch.cat([x @ w(f"attn_{p}.weight").T for p in "qkv"], dim=1)
        kernel = w("ssm_conv1d.weight")
        padded = F.pad(mixed.T, (CONV - 1, 0))
        mixed = F.silu(F.conv1d(padded, kernel[:, None], groups=len(kernel)).T)
        keys, values = GDP_HEADS * KEY_DIM, GDP_HEADS * VALUE_DIM
        q, k, v = mixed.split([keys, N * keys, N * values], dim=1)
        decay = F.softplus(x @ w("ssm_alpha.weight").T + w("ssm_dt.bias"))
        out = _gdp_core(
            _l2(q.reshape(tokens, GDP_HEADS, KEY_DIM)),
            _l2(k.reshape(tokens, N, GDP_HEADS, KEY_DIM)),
            v.reshape(tokens, N, GDP_HEADS, VALUE_DIM),
            decay * w("ssm_a.weight"),
            (x @ w("ssm_beta.weight").T).sigmoid().reshape(tokens, N, GDP_HEADS),
        )
        gate = F.silu(x @ w("attn_gate.weight").T).reshape(out.shape)
        out = _rms(out * gate, 1.0).reshape(tokens, -1) * w("ssm_norm.weight")
        return out @ w("attn_output.weight").T

    def _mqa(self, w, x):
        tokens = x.shape[0]
        q = (x @ w("attn_q.weight").T).reshape(tokens, HEADS, HEAD_DIM)
        k, v = x @ w("attn_k.weight").T, x @ w("attn_v.weight").T
        logits = torch.einsum("thd,sd->hts", q, k) / HEAD_DIM**0.5
        causal = torch.ones(tokens, tokens, dtype=torch.bool).tril()
        probs = logits.masked_fill(~causal, float("-inf")).softmax(-1)
        out = torch.einsum("hts,sd->thd", probs, v).reshape(tokens, -1)
        return out @ w("attn_output.weight").T

    def _moe(self, w, x, routed):
        scores = (routed @ w("ffn_gate_inp.weight").T).sigmoid()
        chosen = (scores + w("exp_probs_b.bias")).topk(TOP_K).indices
        latent = routed @ w("ffn_latent_down.weight").T
        total = torch.zeros_like(latent)
        for t in range(x.shape[0]):
            weights = scores[t, chosen[t]]
            weights = weights / weights.sum() * SCALE
            for weight, expert in zip(weights, chosen[t]):
                hidden = _activation(w("ffn_up_exps.weight")[expert] @ latent[t])
                total[t] += weight * (w("ffn_down_exps.weight")[expert] @ hidden)
        routed = _rms(total, w("ffn_routed_norm.weight"))
        shared = _activation(x @ w("ffn_up_shexp.weight").T)
        return (
            shared @ w("ffn_down_shexp.weight").T + routed @ w("ffn_latent_up.weight").T
        )

    def __call__(self, input_ids):
        streams = self.tensors["token_embd.weight"][input_ids].expand(3, -1, -1)

        def read(weights, norm):
            return _rms(torch.einsum("k,ktd->td", weights, streams), norm)

        for i, (kv, dense, expert) in enumerate(zip(KV_HEADS, DENSE_FF, EXPERT_FF)):

            def w(name, i=i):
                return self.tensors[f"blk.{i}.{name}"]

            def write(kind, update):
                kept = torch.einsum("jk,ktd->jtd", w(f"hc_{kind}_mix.weight"), streams)
                return kept + w(f"hc_{kind}_write.weight")[:, None, None] * update

            routed = None
            if expert:
                routed = read(w("hc_moe_read.weight"), w("ffn_pre_exp_norm.weight"))
            x = read(w("hc_attn_read.weight"), w("attn_norm.weight"))
            streams = write("attn", (self._mqa if kv else self._gdp)(w, x))
            if dense or expert:
                x = read(w("hc_ffn_read.weight"), w("ffn_norm.weight"))
                if expert:
                    update = self._moe(w, x, routed)
                else:
                    hidden = _activation(x @ w("ffn_up.weight").T)
                    update = hidden @ w("ffn_down.weight").T
                streams = write("ffn", update)
        x = read(
            self.tensors["hc_head_read.weight"], self.tensors["output_norm.weight"]
        )
        return x @ self.tensors["output.weight"].T

    def draft(self, input_ids, hidden):
        def w(name):
            return self.tensors[f"blk.{len(KV_HEADS)}.{name}"]

        e = _rms(self.tensors["token_embd.weight"][input_ids], w("nextn.enorm.weight"))
        h = _rms(hidden, w("nextn.hnorm.weight"))
        x = torch.cat([e, h], dim=1) @ w("nextn.eh_proj.weight").T
        residual = x + self._mqa(w, _rms(x, w("attn_norm.weight")))
        routed = _rms(x, w("ffn_pre_exp_norm.weight"))
        out = residual + self._moe(w, _rms(residual, w("ffn_norm.weight")), routed)
        return _rms(out, w("nextn.shared_head_norm.weight"))


# ---------------------------------------------------------------------------
# Stand-ins for the GPU attention backends
# ---------------------------------------------------------------------------


def _linear_attention(layer, forward_batch, mixed_qkv, a, b):
    """The linear backend's contract: channels [V_0.., K_0.., Q], beta slot-major."""
    tokens, heads = mixed_qkv.shape[0], layer.num_v_heads
    kernel = layer.conv_weights.float()
    padded = F.pad(mixed_qkv.float().T, (kernel.shape[1] - 1, 0))
    mixed = F.silu(F.conv1d(padded, kernel[:, None], groups=len(kernel)).T)
    v, k, q = mixed.split([N * layer.v_dim, N * layer.k_dim, layer.q_dim], dim=1)
    decay = -layer.A_log.exp() * F.softplus(a.float() + layer.dt_bias)
    return _gdp_core(
        _l2(q.reshape(tokens, heads, -1)),
        _l2(k.reshape(tokens, N, heads, -1)),
        v.reshape(tokens, N, heads, -1),
        decay,
        b.float().sigmoid().reshape(tokens, N, heads),
    ).to(mixed_qkv.dtype)


def _dense_attention(layer, q, k, v, forward_batch, **index):
    tokens = q.shape[0]
    q = q.float().reshape(tokens, layer.tp_q_head_num, layer.head_dim)
    out = F.scaled_dot_product_attention(
        q.transpose(0, 1), k.float()[None], v.float()[None], is_causal=True
    )
    return out.transpose(0, 1).reshape(tokens, -1).to(k.dtype)


class _TinyFile(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.path = Path(directory.name) / "tiny.gguf"
        _write_gguf(cls.path)
        cls.config = NemoChonkConfig.from_gguf(str(cls.path))

    @contextmanager
    def _loaded(self, tp_size=1, tp_rank=0, dtype=torch.float32, draft=False):
        config = mtp_draft_config(self.config) if draft else self.config
        model_class = NemoChonkForCausalLMMTP if draft else NemoChonkForCausalLM
        group = SimpleNamespace(
            world_size=tp_size, rank_in_group=tp_rank, cpu_group=None
        )
        previous = torch.get_default_dtype()
        with (
            published_topology(
                tp_size=tp_size, device="cpu", ranks=dict(world_rank=tp_rank)
            ),
            get_parallel().override(tp_group=group, attn_tp_group=group),
            get_flags().moe.override(
                runner_backend=MoeRunnerBackend.TRITON, a2a_backend=MoeA2ABackend.NONE
            ),
        ):
            torch.set_default_dtype(dtype)
            try:
                model = model_class(config, GGUFConfig())
                name_map = GGUF_HF_NAME_MAP_BUILDERS["nemochonk"](config)
                weights = gguf_quant_weights_iterator(str(self.path), name_map)
                transform = GGUF_WEIGHT_TRANSFORMS["nemochonk"]
                model.load_weights(transform(config, weights))
            finally:
                torch.set_default_dtype(previous)
            for module in model.modules():
                if hasattr(module, "materialize_gguf_weights"):
                    module.materialize_gguf_weights()
            yield model


class TestAgainstReference(_TinyFile):
    def test_hidden_states_match_llama_cpp_graph(self):
        input_ids = torch.tensor([3, 1, 4, 1, 5, 9, 2, 6, 5, 3])
        with (
            self._loaded(dtype=torch.float16) as model,
            patch.object(RadixLinearAttention, "forward", _linear_attention),
            patch.object(RadixAttention, "forward", _dense_attention),
            torch.no_grad(),
        ):
            # The prefill graph runner's positional order
            hidden = model.model(input_ids, None, None, input_embeds=None)
            for layer in model.model.layers:
                if layer.ffn_type == "moe":
                    # The CUDA path refuses to route without it
                    self.assertIsNotNone(layer.mlp.topk.topk_config.output_format)
        logits = hidden.float() @ model.lm_head.qweight.float().T
        expected = _Reference(self.path)(input_ids)
        torch.testing.assert_close(logits, expected, rtol=0.02, atol=0.02)

        # The reference's routing and streams move the logits by far more than
        # the tolerance, so an ignored tensor cannot pass.
        self.assertGreater(expected.std().item(), 0.2)


class TestDraft(_TinyFile):
    def test_matches_llama_cpp_graph(self):
        input_ids = torch.tensor([3, 1, 4, 1, 5, 9, 2])
        # As large as the target's normalized output
        hidden = torch.randn(len(input_ids), HIDDEN, generator=torch.manual_seed(1))
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            contains_mm_inputs=lambda: False,
            spec_info=SimpleNamespace(hidden_states=hidden.half()),
        )
        with (
            self._loaded(dtype=torch.float16) as target,
            self._loaded(dtype=torch.float16, draft=True) as draft,
            patch.object(RadixAttention, "forward", _dense_attention),
            patch.object(LogitsProcessor, "forward", lambda self, ids, x, *_: x),
        ):
            draft.set_embed_and_head(*target.get_embed_and_head())
            draft.set_embed_module_from_target(target.model.embed_tokens)
            draft.set_lm_head_from_target(target.lm_head)
            out = draft(input_ids, None, batch).float()
        expected = _Reference(self.path).draft(input_ids, hidden)
        torch.testing.assert_close(out, expected, rtol=0.02, atol=0.02)
        self.assertGreater(expected.std().item(), 0.2)

    def test_mxfp4_repack_keeps_the_values(self):
        rng = np.random.default_rng(3)
        blocks = rng.integers(0, 256, (2, 3, 16, 17), dtype=np.uint8)
        blocks[..., 0] = rng.integers(110, 135, blocks.shape[:-1])
        rows = torch.from_numpy(blocks.reshape(2, 3, -1))
        repacked = repack_mxfp4(rows).view(2, 3, 2, 136)
        # As lane8_raw<139> reads it: exponents first, then each block's nibbles
        nibbles = repacked[..., 8:].reshape(2, 3, 2, 8, 16)
        nibbles = torch.cat([nibbles & 15, nibbles >> 4], dim=-1).long()
        halves = torch.tensor([0, 1, 2, 3, 4, 6, 8, 12]).float()
        values = torch.where(nibbles < 8, 1.0, -1.0) * halves[nibbles % 8]
        got = values * torch.exp2(repacked[..., :8, None].float() - 128)
        want = gguf.dequantize(blocks.reshape(6, -1), gguf.GGMLQuantizationType.MXFP4)
        np.testing.assert_array_equal(got.reshape(6, -1).numpy(), want)


class TestTensorParallelShards(_TinyFile):
    def test_each_rank_holds_its_heads_of_every_slot(self):
        """A plain row split would give rank 0 the first householder slots."""
        with self._loaded() as model:
            whole = model.model.layers[0].mixer
        for rank in range(2):
            with self._loaded(tp_size=2, tp_rank=rank) as model:
                mixer = model.model.layers[0].mixer
            for name, slots in (
                ("q_proj", 1),
                ("k_proj", N),
                ("v_proj", N),
                ("gate_proj", 1),
                ("b_proj", N),
            ):
                full = getattr(whole, name).qweight.reshape(slots, 2, -1, HIDDEN)
                local = getattr(mixer, name).qweight.reshape(slots, -1, HIDDEN)
                torch.testing.assert_close(local, full[:, rank], rtol=0, atol=0)
            # The convolution's channels follow the projections' rows.
            sizes = [N * whole.value_dim, N * GDP_HEADS * KEY_DIM, GDP_HEADS * KEY_DIM]
            channels = whole.conv1d.weight.split(sizes)
            local = [
                part.reshape(slots, 2, -1, CONV)[:, rank].reshape(-1, CONV)
                for part, slots in zip(channels, (N, N, 1))
            ]
            torch.testing.assert_close(
                mixer.conv1d.weight[:, 0], torch.cat(local), rtol=0, atol=0
            )
            torch.testing.assert_close(mixer.A_log, whole.A_log[rank : rank + 1])

    def test_missing_weight_is_an_error(self):
        # Uninitialized memory would serve as plausible-looking garbage.
        name_map = GGUF_HF_NAME_MAP_BUILDERS["nemochonk"](self.config)
        del name_map["blk.2.exp_probs_b.bias"]
        with patch.dict(
            GGUF_HF_NAME_MAP_BUILDERS, {"nemochonk": lambda config: name_map}
        ):
            with self.assertRaisesRegex(ValueError, "score_bias"):
                with self._loaded():
                    pass


class TestTokenizerIds(CustomTestCase):
    def test_leading_control_tokens_keep_the_file_ids(self):
        tokens = ["<unk>", "<s>", "</s>", "[INST]", "a", "b", "ab"]
        control = gguf.TokenType.CONTROL
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tokenizer.gguf"
            writer = gguf.GGUFWriter(str(path), "nemochonk")
            writer.add_tokenizer_model("gpt2")
            writer.add_tokenizer_pre("tekken-num3")
            writer.add_token_list(tokens)
            writer.add_token_types([control] * 4 + [gguf.TokenType.NORMAL] * 3)
            writer.add_token_merges(["a b"])
            writer.add_bos_token_id(1)
            writer.add_eos_token_id(2)
            writer.add_add_bos_token(True)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            tokenizer = build_gguf_tokenizer(str(path))
        self.assertEqual(tokenizer("[INST]aba</s>")["input_ids"], [1, 3, 6, 4, 2])
        self.assertEqual(tokenizer.convert_tokens_to_ids(tokens), list(range(7)))
        self.assertEqual(tokenizer.decode([3, 6], skip_special_tokens=True), "ab")


class TestTokenizerSplit(CustomTestCase):
    def test_digits_group_from_the_right(self):
        # Grouping from the left, as other vocabularies do, gives other tokens.
        split = Split(Regex(_PRE_TOKENIZER_REGEX["tekken-num3"]), "isolated")
        for text, pieces in (
            ("1234567", ["1", "234", "567"]),
            ("x=12345;", ["x", "=", "12", "345", ";"]),
            ("123456 98", ["123", "456", " ", "98"]),
        ):
            self.assertEqual([p for p, _ in split.pre_tokenize_str(text)], pieces)


if __name__ == "__main__":
    unittest.main()
