"""Compare an SGLang server with a llama.cpp server on the same GGUF.

  ref:     greedy continuations from llama.cpp (token-id prompts), saved to JSON
  compare: SGLang teacher-forced on the llama.cpp continuations -> top-1
           agreement per position, plus SGLang's own greedy prefix match

  python pascal_ref_compare.py ref --url http://127.0.0.1:8090 --tokenizer DIR --out ref.json
  python pascal_ref_compare.py compare --url http://127.0.0.1:30000 --ref ref.json
"""

import argparse
import json

import requests

PROMPTS = [
    "Explain how a hash map handles collisions, with a short Python example.",
    "Write a haiku about winter rain, then explain its imagery in two sentences.",
    "What is 17 * 23? Show the steps.",
    "Summarise the causes of the French Revolution in five bullet points.",
    "Translate to French: 'The library opens at nine and closes at five on weekdays.'",
    "Write a bash one-liner that counts lines in all .py files under the current directory.",
]


def chat_ids(tok, text):
    s = tok.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return tok.encode(s, add_special_tokens=False)


def ref(args):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    out = []
    for p in PROMPTS:
        ids = chat_ids(tok, p)
        r = requests.post(
            f"{args.url}/completion",
            json={
                "prompt": ids,
                "n_predict": args.n,
                "temperature": 0,
                "top_k": 1,
                "n_probs": 1,
                "cache_prompt": False,
                "return_tokens": True,
            },
            timeout=3600,
        ).json()
        gen = r.get("tokens") or [c["id"] for c in r["completion_probabilities"]]
        out.append({"prompt": p, "prompt_ids": ids, "gen_ids": gen, "text": r["content"]})
        print(repr(r["content"][:120]))
    json.dump(out, open(args.out, "w"))


def compare(args):
    data = json.load(open(args.ref))
    agree = total = 0
    prefix = []
    for d in data:
        ids, gen = d["prompt_ids"], d["gen_ids"]
        r = requests.post(
            f"{args.url}/generate",
            json={
                "input_ids": ids + gen,
                "sampling_params": {"max_new_tokens": 1, "temperature": 0},
                "return_logprob": True,
                "logprob_start_len": len(ids) - 1,
                "top_logprobs_num": 1,
            },
            timeout=3600,
        ).json()
        tops = r["meta_info"]["input_top_logprobs"]
        # tops[i] is the prediction for input position len(ids)-1+i+1
        pred = [t[0][1] for t in tops[1 : 1 + len(gen)]] if tops and tops[0] is None else [t[0][1] for t in tops[: len(gen)]]
        a = sum(int(x == y) for x, y in zip(pred, gen))
        agree += a
        total += len(gen)
        g = requests.post(
            f"{args.url}/generate",
            json={"input_ids": ids, "sampling_params": {"max_new_tokens": len(gen), "temperature": 0}},
            timeout=3600,
        ).json()
        mine = g["output_ids"] if "output_ids" in g else None
        m = 0
        if mine is not None:
            while m < min(len(mine), len(gen)) and mine[m] == gen[m]:
                m += 1
        prefix.append(m)
        print(f"teacher-forced top1 {a}/{len(gen)}  greedy prefix match {m}/{len(gen)}  | {g['text'][:80]!r}")
    print(f"TOTAL teacher-forced top-1 {agree}/{total} = {agree / total:.3f}; greedy prefix {prefix}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["ref", "compare"])
    ap.add_argument("--url", required=True)
    ap.add_argument("--tokenizer")
    ap.add_argument("--ref", default="ref.json")
    ap.add_argument("--out", default="ref.json")
    ap.add_argument("--n", type=int, default=64)
    a = ap.parse_args()
    (ref if a.mode == "ref" else compare)(a)
