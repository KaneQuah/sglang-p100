"""Which experts of a GGUF MoE model stay in VRAM (SGLANG_PASCAL_EXPERT_PLAN).

A model larger than the cards keeps part of its experts in system RAM. Whole layers in RAM
(SGLANG_PASCAL_HOST_EXPERTS) miss for almost every token there; the most used experts of every
layer in VRAM, with a few slots a layer for the experts used last, miss far less often. Two steps:

    python -m sglang.srt.pascal.expert_plan record --url http://127.0.0.1:30000 --out use.npy
    python -m sglang.srt.pascal.expert_plan plan --model model.gguf --use use.npy \
        --cards 2 --vram-mb 10500 --slots 32 --out plan.json

``record`` needs a server started with --enable-return-routed-experts (any expert setting) and
counts the experts of the tokens it writes. ``plan`` takes the most used experts per byte until
``--vram-mb`` a card, the slots of all layers included, is full.
"""

from __future__ import annotations

import argparse
import base64
import glob
import json
import re
import urllib.request

import numpy as np

PROMPTS = (
    "Write a Python class for an LRU cache with get, put and a size limit, with comments.",
    "Write a small HTML page with a form and the JavaScript that checks its fields.",
    "Find the bug: def mean(xs): return sum(xs) / len(xs) - 1. Explain it and write tests.",
    "Tell a short story about a lighthouse keeper who finds a letter in a bottle.",
    "Explain to a beginner how vaccines work and why some need several doses.",
    "A train leaves at 14:20 and drives 210 km at 84 km/h. When does it arrive? Show the steps.",
    "Solve x^2 - 7x + 10 = 0 in two ways and check the results.",
    "Write a polite email that moves a meeting from Tuesday to Thursday, then a shorter version.",
    "请用中文介绍一下长城的历史，并说明它的作用。",
    "Resume en español las causas principales de la Revolución Industrial.",
    "Give a SQL query for the three best customers per country, and explain the window function.",
    "Compare electric and petrol cars in a table: cost, range, upkeep, emissions.",
)


def count_experts(
    url: str, tokens: int, num_layers: int, num_experts: int
) -> np.ndarray:
    use = np.zeros((num_layers, num_experts), dtype=np.int64)
    for prompt in PROMPTS:
        body = {
            "text": prompt,
            "sampling_params": {
                "temperature": 0.7,
                "max_new_tokens": tokens,
                "ignore_eos": True,
            },
            "return_routed_experts": True,
        }
        request = urllib.request.Request(
            url.rstrip("/") + "/generate",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request) as response:
            meta = json.load(response)["meta_info"]
        ids = np.frombuffer(base64.b64decode(meta["routed_experts"]), dtype=np.int32)
        total = meta["prompt_tokens"] + meta["completion_tokens"] - 1
        ids = ids.reshape(total, num_layers, -1)[meta["prompt_tokens"] :]
        for layer in range(num_layers):
            use[layer] += np.bincount(ids[:, layer].ravel(), minlength=num_experts)
    return use


def expert_bytes(model: str) -> dict[int, int]:
    """Bytes of one expert for each MoE layer of a GGUF file (or of its parts)."""
    from sglang.srt.utils.gguf_reader import FastGGUFReader

    split = re.sub(r"-\d{5}-of-(\d{5}\.gguf)$", r"-*-of-\1", model)
    sizes: dict[int, int] = {}
    for path in sorted(glob.glob(split) if split != model else [model]):
        for tensor in FastGGUFReader(path).tensors:
            name = re.fullmatch(r"blk\.(\d+)\.ffn_\w+_exps\.weight", tensor.name)
            if name:
                layer = int(name.group(1))
                experts = int(tensor.shape[-1])  # GGUF order: the last is the outermost
                sizes[layer] = sizes.get(layer, 0) + int(tensor.n_bytes) // experts
    return sizes


def choose(
    use: np.ndarray, sizes: dict[int, int], budget: int, slots: int
) -> dict[int, list[int]]:
    """The most used experts per byte that fit in ``budget`` beside ``slots`` of every layer.
    ``use`` has one row for each layer of ``sizes``, in order."""
    layers = sorted(sizes)
    budget -= slots * sum(sizes.values())
    if budget < 0:
        raise ValueError("the slots alone do not fit in the budget")
    worth = use / np.array([sizes[layer] for layer in layers])[:, None]
    plan: dict[int, list[int]] = {layer: [] for layer in layers}
    for index in np.argsort(-worth, axis=None, kind="stable"):
        row, expert = divmod(int(index), use.shape[1])
        layer = layers[row]
        if sizes[layer] > budget:
            break
        budget -= sizes[layer]
        plan[layer].append(expert)
    return {layer: sorted(experts) for layer, experts in plan.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    record = commands.add_parser("record")
    record.add_argument("--url", default="http://127.0.0.1:30000")
    record.add_argument("--tokens", type=int, default=256)
    record.add_argument("--layers", type=int, default=48)
    record.add_argument("--experts", type=int, default=512)
    record.add_argument("--out", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("--model", required=True, help="the GGUF file, or its first part")
    plan.add_argument("--use", required=True)
    plan.add_argument("--cards", type=int, default=2)
    plan.add_argument(
        "--vram-mb", type=float, required=True, help="for experts, a card"
    )
    plan.add_argument("--slots", type=int, default=32)
    plan.add_argument("--out", required=True)
    args = parser.parse_args()

    if args.command == "record":
        np.save(
            args.out, count_experts(args.url, args.tokens, args.layers, args.experts)
        )
        return
    use = np.load(args.use)
    # each card holds its share of every expert
    sizes = {k: v // args.cards for k, v in expert_bytes(args.model).items()}
    layers = choose(use, sizes, int(args.vram_mb * 2**20), args.slots)
    with open(args.out, "w") as f:
        json.dump({"layers": layers}, f)
    ram = sum((use.shape[1] - len(ids)) * sizes[layer] for layer, ids in layers.items())
    kept = sum(
        int(use[i, layers[layer]].sum()) for i, layer in enumerate(sorted(layers))
    )
    print(
        f"{sum(map(len, layers.values()))} of {use.size} experts stay in VRAM and serve "
        f"{kept / max(use.sum(), 1):.0%} of the recorded picks; the others take "
        f"{ram * args.cards / 2**30:.1f} GiB of RAM on {args.cards} cards"
    )


if __name__ == "__main__":
    main()
