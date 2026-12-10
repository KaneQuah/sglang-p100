"""Long-context bench for the Qwen4 SGLang server on :30000.

One document of real text (SGLang docs + source) with a needle every NEEDLE_EVERY tokens:
"The access code for vault K is NNNNNN." Contexts are prefixes of it, smallest first, so each
context's prefill reuses the cached prefix of the previous one: the first request at a context
measures prefill of the new tokens at that depth. Every stream asks for a different vault within
its context and decodes DECODE tokens (ignore_eos); we report time to first token, per-stream and
aggregate decode rate, and whether the code came back.

NOTE: the streams of one cell share the document (radix cache), so KV memory is one context plus
the suffixes; attention work per stream is the real per-request cost.

usage: longctx.py MODEL_DIR OUT.jsonl [contexts] [streams]
"""
import glob
import json
import os
import random
import sys
import threading
import time

import requests
from transformers import AutoTokenizer

URL = "http://127.0.0.1:30000/generate"
NEEDLE_EVERY = 65536
DECODE = 128
model_dir, out_path = sys.argv[1], sys.argv[2]
contexts = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "8192,32768,131072,261000,524288,1040000").split(",")]
streams = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "1,2,4,8").split(",")]
tok = AutoTokenizer.from_pretrained(model_dir)

# ---- document
cache = "/scratch/sglang-p100/agents/scratch/lever-13/longctx_doc.json"
if os.path.exists(cache):
    doc = json.load(open(cache))
    ids, codes = doc["ids"], {int(k): v for k, v in doc["codes"].items()}
else:
    root = "/scratch/sglang-p100/sglang"
    files = sorted(glob.glob(f"{root}/docs/**/*.md", recursive=True)) + sorted(
        glob.glob(f"{root}/python/sglang/srt/**/*.py", recursive=True)
    )
    rng = random.Random(0)
    ids, codes, k = [], {}, 0
    for f in files:
        try:
            text = open(f, errors="ignore").read()
        except OSError:
            continue
        ids += tok.encode(f"\n\n### File: {os.path.relpath(f, root)}\n\n{text}", add_special_tokens=False)
        while len(ids) >= (k + 1) * NEEDLE_EVERY - 30000 and k * NEEDLE_EVERY < 1_100_000:
            code = rng.randint(100000, 999999)
            codes[k] = code
            ids += tok.encode(f"\n\nThe access code for vault {k} is {code}.\n\n", add_special_tokens=False)
            k += 1
        if len(ids) > 1_100_000:
            break
    json.dump({"ids": ids, "codes": codes}, open(cache, "w"))
print(f"document {len(ids)} tokens, {len(codes)} needles", flush=True)

marker = "@@DOC@@"
tmpl = tok.apply_chat_template(
    [{"role": "user", "content": marker + "QUESTION"}], tokenize=False, add_generation_prompt=True,
    enable_thinking=False,
)
pre, post = tmpl.split(marker)
pre_ids = tok.encode(pre, add_special_tokens=False)


def run_one(ctx, vault, res, i):
    q = (
        f"\n\nQuestion: what is the access code for vault {vault}? "
        f"Reply with: The code is <number>."
    )
    p = post.replace("QUESTION", q)
    input_ids = pre_ids + ids[:ctx] + tok.encode(p, add_special_tokens=False)
    body = {
        "input_ids": input_ids,
        "sampling_params": {"max_new_tokens": DECODE, "temperature": 0, "ignore_eos": True},
        "stream": True,
    }
    t0 = time.time()
    first = None
    text = ""
    n = 0
    with requests.post(URL, json=body, stream=True, timeout=7200) as r:
        for line in r.iter_lines():
            if not line.startswith(b"data:") or line.strip() == b"data: [DONE]":
                continue
            d = json.loads(line[5:])
            if first is None:
                first = time.time()
            text = d.get("text", text)
            n = d.get("meta_info", {}).get("completion_tokens", n)
    t1 = time.time()
    res[i] = {
        "vault": vault, "ttft": first - t0 if first else None, "tokens": n,
        "decode_tps": (n - 1) / (t1 - first) if first and n > 1 and t1 > first else None,
        "ok": str(codes[vault]) in text[:120], "answer": text[:80],
    }


out = open(out_path, "a")
prev = 0
for ctx in contexts:
    ctx = min(ctx, len(ids))
    in_ctx = [k for k in codes if (k + 1) * NEEDLE_EVERY - 30000 < ctx]  # needles surely inside
    has_needle = bool(in_ctx)
    if not in_ctx:
        in_ctx = [0]  # no needle this early: decode is still timed, retrieval is not scored
    for s in streams:
        rng = random.Random(ctx * 10 + s)
        vaults = [in_ctx[(j * max(1, len(in_ctx) // s)) % len(in_ctx)] for j in range(s)]
        res = [None] * s
        # the first stream alone if this context is new: prefill of the new tokens is measured alone
        if prev < ctx:
            run_one(ctx, vaults[0], res, 0)
            pre_fill = {"new_tokens": ctx - prev, "ttft": res[0]["ttft"],
                        "prefill_tps": (ctx - prev) / res[0]["ttft"] if res[0]["ttft"] else None}
            prev = ctx
            print(f"ctx {ctx}: prefill {pre_fill['new_tokens']} new tokens in {pre_fill['ttft']:.1f}s = {pre_fill['prefill_tps']:.0f} tok/s", flush=True)
            out.write(json.dumps({"ctx": ctx, "prefill": pre_fill}) + "\n")
        t = [threading.Thread(target=run_one, args=(ctx, vaults[j], res, j)) for j in range(s)]
        a = time.time()
        for x in t:
            x.start()
        for x in t:
            x.join()
        wall = time.time() - a
        rates = [r["decode_tps"] for r in res if r and r["decode_tps"]]
        row = {
            "ctx": ctx, "streams": s, "per_stream_tps": sum(rates) / len(rates) if rates else None,
            "aggregate_tps": sum(r["tokens"] for r in res) / wall,
            "ttft_max": max(r["ttft"] for r in res), "needles_ok": sum(r["ok"] for r in res) if has_needle else None,
            "answers": [r["answer"] for r in res],
        }
        out.write(json.dumps(row) + "\n")
        out.flush()
        print(f"ctx {ctx} x{s}: per-stream {row['per_stream_tps']:.1f} tok/s, aggregate {row['aggregate_tps']:.1f}, "
              f"needles {row['needles_ok'] if has_needle else '-'}/{s}, ttft max {row['ttft_max']:.1f}s", flush=True)
