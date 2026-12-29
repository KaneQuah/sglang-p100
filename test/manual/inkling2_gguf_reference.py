"""What Inkling 2 should answer: the plain PyTorch transcription of llama.cpp's graph from
test/registered/unit/models/test_inkling2_gguf.py on the real GGUF, on the CPU in FP32.

Prints the likeliest next tokens after every token of a short prompt; with --url, also the
log-probabilities a running server gives to the same prompt.

Usage: python test/manual/inkling2_gguf_reference.py FILE.gguf [--url http://127.0.0.1:30077]
"""

import argparse
import sys
from pathlib import Path

import gguf
import numpy as np
import requests
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "test/registered/unit/models"))

import test_inkling2_gguf as tiny  # noqa: E402

from sglang.kernels.ops.moe.situ_moe_pascal import unpack_nvfp4  # noqa: E402
from sglang.srt.configs.inkling2_gguf import Inkling2GGUFConfig  # noqa: E402
from sglang.srt.hf_transformers.gguf_native import build_gguf_tokenizer  # noqa: E402


class _Experts:
    """[experts, rows, columns] of the file, made one expert at a time."""

    def __init__(self, tensor):
        self.tensor = tensor

    def __getitem__(self, expert) -> torch.Tensor:
        data = np.array(self.tensor.data[int(expert)])
        if self.tensor.tensor_type == tiny.NVFP4:
            return unpack_nvfp4(torch.from_numpy(data)).float()
        return torch.from_numpy(gguf.dequantize(data, self.tensor.tensor_type))


class _File(dict):
    def __init__(self, path: str):
        self.raw = {t.name: t for t in gguf.GGUFReader(path).tensors}

    def __iter__(self):
        return iter(self.raw)

    def __missing__(self, name: str):
        tensor = self.raw[name]
        if name.endswith(("ffn_gate_up_exps.weight", "ffn_down_exps.weight")):
            return _Experts(tensor)
        data = gguf.dequantize(np.array(tensor.data), tensor.tensor_type)
        self[name] = torch.from_numpy(data.astype("f4"))
        return self[name]


def _set_sizes(config: Inkling2GGUFConfig) -> None:
    core = config.loop_core_layers
    sizes = dict(
        HIDDEN=config.hidden_size,
        HEADS=config.num_attention_heads,
        KV_HEADS=config.num_key_value_heads,
        HEAD_DIM=config.head_dim,
        EXTENT=config.rel_extent,
        WINDOW=config.sliding_window_size,
        TOP_K=config.num_experts_per_tok,
        SCALE=config.route_scale,
        TAPS=config.sconv_kernel_size,
        QK_CLIP=config.qk_l2_clip_threshold,
        REL_CLIP=config.rel_l2_clip_threshold,
        BETA=config.mlp_gate_softcap,
        LINEAR_BETA=config.mlp_up_softcap,
        FLOOR=config.log_scaling_n_floor,
        ALPHA=config.log_scaling_alpha,
        LAYERS=config.num_hidden_layers,
        BLOCK=config.n_layers_per_attn_res_block,
        LOCAL=[i in config.local_layer_ids for i in range(config.num_hidden_layers)],
        START=core.start,
        END=core.stop,
        PASSES=config.loop_config["num_passes"],
    )
    for name, value in sizes.items():
        setattr(tiny, name, value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--url")
    parser.add_argument(
        "--prompt",
        default="The capital of France is Paris, and the capital of Japan is",
    )
    args = parser.parse_args()
    _set_sizes(Inkling2GGUFConfig.from_gguf(args.path))
    tokenizer = build_gguf_tokenizer(args.path)
    ids = tokenizer.encode(args.prompt, add_special_tokens=False)
    reference = tiny._Reference.__new__(tiny._Reference)
    reference.tensors = _File(args.path)
    with torch.no_grad():
        logprobs = reference(torch.tensor(ids)).log_softmax(-1)
    served = None
    if args.url:
        sampling = {"max_new_tokens": 1, "temperature": 0}
        request = dict(
            input_ids=ids,
            sampling_params=sampling,
            return_logprob=True,
            logprob_start_len=0,
        )
        answer = requests.post(f"{args.url}/generate", json=request, timeout=300)
        served = answer.json()["meta_info"]["input_token_logprobs"]
    for i in range(len(ids)):
        top = logprobs[i].topk(4)
        guesses = ", ".join(
            f"{tokenizer.decode([t])!r} {p:.2f}"
            for t, p in zip(top.indices.tolist(), top.values.tolist())
        )
        line = f"after {tokenizer.decode([ids[i]])!r}: {guesses}"
        if i + 1 < len(ids):
            line += f" | next one {logprobs[i, ids[i + 1]]:.3f}"
            if served:
                line += f", server {served[i + 1][0]:.3f}"
        print(line)


if __name__ == "__main__":
    main()
