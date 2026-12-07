"""Multi-agent concurrency bench over the OpenAI chat API (engine-agnostic).

N agents start together. Each shares one long system prefix (tool docs,
project context), gets its own task, and runs T turns where its own previous
replies are appended (the "write" half of read/write). Reports per-turn TTFT,
reused prefix tokens (when the server reports cached_tokens) and aggregate
decode throughput. Run the same command against SGLang and llama.cpp to compare.

  python pascal_multiagent_bench.py --url http://127.0.0.1:30000 --agents 8 \
      --prefix-tokens 8000 --turns 3 --max-tokens 128
"""

import argparse
import asyncio
import json
import random
import statistics
import time

import aiohttp

WORDS = ("agent tool call result file read write patch test build server cache "
         "prefix radix token batch schedule decode prefill kernel tensor memory").split()


def make_prefix(n_tokens: int, seed: int = 0) -> str:
    rng = random.Random(seed)
    # ~1.3 tokens per word for this vocabulary; the server reports exact counts.
    words = [rng.choice(WORDS) for _ in range(int(n_tokens / 1.3))]
    lines = [" ".join(words[i : i + 16]) for i in range(0, len(words), 16)]
    return "You are a coding agent. Project notes follow.\n" + "\n".join(lines)


async def one_turn(session, url, model, messages, max_tokens, temperature):
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    ttft = None
    text = []
    usage = {}
    async with session.post(f"{url}/v1/chat/completions", json=body) as r:
        r.raise_for_status()
        async for raw in r.content:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                delta = ch.get("delta", {}).get("content") or ch.get("delta", {}).get("reasoning_content")
                if delta:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    text.append(delta)
    total = time.perf_counter() - t0
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    return {
        "ttft": ttft if ttft is not None else total,
        "total": total,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens") or 0,
        "cached_tokens": cached,
        "text": "".join(text),
    }


async def agent(i, session, args, prefix, results):
    messages = [{"role": "system", "content": prefix}]
    for t in range(args.turns):
        messages.append({"role": "user", "content": f"Agent {i}, step {t}: summarise subtask {i * 7 + t} in detail."})
        res = await one_turn(session, args.url, args.model, messages, args.max_tokens, args.temperature)
        res.update(agent=i, turn=t)
        results.append(res)
        messages.append({"role": "assistant", "content": res["text"]})


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--model", default="default")
    ap.add_argument("--agents", type=int, default=8)
    ap.add_argument("--prefix-tokens", type=int, default=8000)
    ap.add_argument("--turns", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--json", default=None, help="write raw results here")
    args = ap.parse_args()

    prefix = make_prefix(args.prefix_tokens)
    results: list = []
    timeout = aiohttp.ClientTimeout(total=3600)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        t0 = time.perf_counter()
        await asyncio.gather(*(agent(i, session, args, prefix, results) for i in range(args.agents)))
        wall = time.perf_counter() - t0

    out_tokens = sum(r["completion_tokens"] for r in results)
    print(f"agents={args.agents} turns={args.turns} prefix~{args.prefix_tokens} max_tokens={args.max_tokens}")
    print(f"wall {wall:.1f}s  completion tokens {out_tokens}  aggregate {out_tokens / wall:.1f} tok/s")
    for t in range(args.turns):
        rs = [r for r in results if r["turn"] == t]
        ttfts = sorted(r["ttft"] for r in rs)
        prompt = sum(r["prompt_tokens"] or 0 for r in rs)
        cached = [r["cached_tokens"] for r in rs if r["cached_tokens"] is not None]
        cache_s = f"cached {sum(cached)}/{prompt} ({100 * sum(cached) / max(prompt, 1):.0f}%)" if cached else "cached n/a"
        per_stream = [r["completion_tokens"] / max(r["total"] - r["ttft"], 1e-6) for r in rs if r["completion_tokens"] > 1]
        print(
            f"turn {t}: TTFT p50 {statistics.median(ttfts):.2f}s max {ttfts[-1]:.2f}s | "
            f"prompt {prompt} {cache_s} | decode/stream p50 {statistics.median(per_stream) if per_stream else 0:.1f} tok/s"
        )
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"args": vars(args), "wall": wall, "results": results}, f)


if __name__ == "__main__":
    asyncio.run(main())
