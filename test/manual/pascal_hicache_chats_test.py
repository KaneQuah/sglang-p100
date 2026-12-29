"""Long chats that take turns on a small card pool: are their answers right after the history left the cards?

Each document hides three codes (start, middle, end). "new" reads it, "card" asks again at once,
"back" asks after the other chats pushed it out. Start a server with --max-total-tokens below the
size of all chats together and --enable-cache-report, then:
  python test/manual/pascal_hicache_chats_test.py --save /tmp/replies.json
Restart it with the same --hicache-storage-backend directory and compare with the saved replies:
  python test/manual/pascal_hicache_chats_test.py --compare /tmp/replies.json
With --at-once 4, four chats run at the same time, and "again" replaces "card": a second round of returns.
Replies may then differ in wording, because the batch changes the rounding; the codes must still be right.
"""

import argparse
import json
import pathlib
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

DOCS = (
    pathlib.Path(__file__).resolve().parents[2] / "docs" / "docs" / "advanced_features"
)
PLACES = ("start", "middle", "end")
QUESTION = (
    "Three notes in the document above give a secret code each. First list the three codes in the "
    "order they appear, separated by commas. Then say in two sentences what the document is about."
)


def ask(url: str, prompt: str, new_tokens: int) -> dict:
    body = {
        "model": "default",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": new_tokens,
        "logprobs": True,
        "return_cached_tokens_details": True,
    }
    request = urllib.request.Request(
        f"{url}/v1/chat/completions",
        json.dumps(
            body | {"stream": True, "stream_options": {"include_usage": True}}
        ).encode(),
        {"Content-Type": "application/json"},
    )
    start, first, text, probs, usage, tiers = (
        time.perf_counter(),
        None,
        "",
        [],
        {},
        None,
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        for line in response:
            if not line.startswith(b"data: {"):
                continue
            chunk = json.loads(line[6:])
            if "error" in chunk:
                raise RuntimeError(chunk["error"])
            usage = chunk.get("usage") or usage
            tiers = (chunk.get("sglext") or {}).get("cached_tokens_details") or tiers
            for choice in chunk.get("choices", ()):
                delta = choice["delta"]
                # A thinking model's first words arrive as reasoning.
                piece = delta.get("reasoning_content") or delta.get("content") or ""
                if piece and first is None:
                    first = time.perf_counter()
                text += piece
                probs += [
                    t["logprob"]
                    for t in (choice.get("logprobs") or {}).get("content") or ()
                ]
    return {
        "text": text,
        "prompt": usage.get("prompt_tokens"),
        "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "tiers": tiers,
        "first_s": (first or time.perf_counter()) - start,
        "logprob": sum(probs) / len(probs) if probs else None,
    }


def make_chats(count: int, characters: int) -> list[dict]:
    texts = [p.read_text() for p in sorted(DOCS.glob("*.mdx"))]
    texts = [t[:characters] for t in texts if len(t) >= characters][:count]
    if len(texts) < count:
        raise SystemExit(f"only {len(texts)} documents have {characters} characters")
    chats = []
    for i, text in enumerate(texts):
        codes = [
            f"{random.Random(f'{i} {place}').randrange(10**6):06d}" for place in PLACES
        ]
        half = len(text) // 2
        notes = [
            f"\n\nNote: the {place} code is {code}.\n\n"
            for place, code in zip(PLACES, codes)
        ]
        document = notes[0] + text[:half] + notes[1] + text[half:] + notes[2]
        chats.append({"prompt": f"Document {i}:{document}{QUESTION}", "codes": codes})
    return chats


def visit(url: str, name: str, i: int, chat: dict, new_tokens: int) -> str:
    r = ask(url, chat["prompt"], new_tokens)
    found = sum(code in r["text"] for code in chat["codes"])
    logprob = "none" if r["logprob"] is None else f"{r['logprob']:.3f}"
    print(
        f"{name}, chat {i}: {found} of 3 codes, {r['prompt']} tokens, {r['cached']} reused {r['tiers']}, "
        f"first token {r['first_s']:.2f} s, mean logprob {logprob}\n    {r['text']!r}",
        flush=True,
    )
    return r["text"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    parser.add_argument("--chats", type=int, default=4)
    parser.add_argument("--characters", type=int, default=16000)
    parser.add_argument("--new-tokens", type=int, default=96)
    parser.add_argument("--at-once", type=int, default=1)
    parser.add_argument("--save")
    parser.add_argument("--compare")
    args = parser.parse_args()

    ask(args.url, "Say hello.", 8)
    chats = make_chats(args.chats, args.characters)
    replies = {}
    if args.compare:
        replies = json.loads(pathlib.Path(args.compare).read_text())
        names = ["restarted"]
    else:
        names = ["new", "back"] + ["again"] * (args.at_once > 1)
    for name in names:
        if args.at_once > 1:
            start = time.perf_counter()
            with ThreadPoolExecutor(args.at_once) as pool:
                jobs = [
                    pool.submit(visit, args.url, name, i, chat, args.new_tokens)
                    for i, chat in enumerate(chats)
                ]
                replies[name] = [job.result() for job in jobs]
            print(f"{name}: all chats took {time.perf_counter() - start:.1f} s")
            continue
        replies[name] = []
        for i, chat in enumerate(chats):
            replies[name].append(visit(args.url, name, i, chat, args.new_tokens))
            if name == "new":
                again = visit(args.url, "card", i, chat, args.new_tokens)
                replies.setdefault("card", []).append(again)
    for name, texts in replies.items():
        right = sum(c in t for chat, t in zip(chats, texts) for c in chat["codes"])
        print(f"{name}: {right} of {len(PLACES) * len(texts)} codes")
        equal = sum(a == b for a, b in zip(replies["new"], texts))
        print(f"{name}: {equal} of {len(texts)} replies are the same as when new")
    if args.save:
        pathlib.Path(args.save).write_text(json.dumps(replies))
