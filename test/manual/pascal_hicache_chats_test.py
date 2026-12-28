"""Long chats that take turns on a small card pool: is each one read again, or brought back from RAM or disk?

Start a server with --max-total-tokens below the size of all chats together, then:
  python test/manual/pascal_hicache_chats_test.py --save /tmp/replies.json
Restart it with the same --hicache-storage-backend directory and compare with the saved replies:
  python test/manual/pascal_hicache_chats_test.py --compare /tmp/replies.json
"""

import argparse
import json
import pathlib
import time
import urllib.request

DOCS = (
    pathlib.Path(__file__).resolve().parents[2] / "docs" / "docs" / "advanced_features"
)


def ask(url: str, prompt: str, new_tokens: int) -> dict:
    body = {
        "text": prompt,
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": new_tokens,
            "ignore_eos": True,
        },
        "stream": True,
    }
    request = urllib.request.Request(
        f"{url}/generate",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    start, first, last = time.perf_counter(), None, None
    with urllib.request.urlopen(request, timeout=600) as response:
        for line in response:
            if not line.startswith(b"data: {"):
                continue
            last = json.loads(line[6:])
            if "error" in last:
                raise RuntimeError(last["error"])
            first = first or time.perf_counter()
    end, meta = time.perf_counter(), last["meta_info"]
    return {
        "text": last["text"],
        "prompt": meta["prompt_tokens"],
        "cached": meta["cached_tokens"],
        "details": meta.get("cached_tokens_details"),
        "first_s": first - start,
        "write_tok_s": (meta["completion_tokens"] - 1) / (end - first),
    }


def prompts(chats: int, characters: int) -> list[str]:
    texts = [p.read_text() for p in sorted(DOCS.glob("*.mdx"))]
    texts = [t for t in texts if len(t) >= characters][:chats]
    if len(texts) < chats:
        raise SystemExit(f"only {len(texts)} documents have {characters} characters")
    return [f"{t[:characters]}\n\nSummary of the document above:" for t in texts]


def turn(url: str, name: str, chats: list[str], new_tokens: int) -> list[str]:
    replies = []
    for i, prompt in enumerate(chats):
        r = ask(url, prompt, new_tokens)
        replies.append(r["text"])
        print(
            f"{name}, chat {i}: {r['prompt']} tokens, {r['cached']} reused {r['details']}, "
            f"first token {r['first_s']:.2f} s, writes {r['write_tok_s']:.1f} tok/s",
            flush=True,
        )
    return replies


def same(name: str, a: list[str], b: list[str]) -> None:
    print(
        f"{name}: {sum(x == y for x, y in zip(a, b))} of {len(a)} replies are the same"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    parser.add_argument("--chats", type=int, default=4)
    parser.add_argument("--characters", type=int, default=20000)
    parser.add_argument("--new-tokens", type=int, default=64)
    parser.add_argument("--save")
    parser.add_argument("--compare")
    args = parser.parse_args()

    ask(args.url, "Warm up the kernels, please.", 8)
    chats = prompts(args.chats, args.characters)
    if args.compare:
        saved = json.loads(pathlib.Path(args.compare).read_text())
        same(
            "after the restart",
            saved,
            turn(args.url, "restarted", chats, args.new_tokens),
        )
    else:
        new = turn(args.url, "new", chats, args.new_tokens)
        same("second visit", new, turn(args.url, "again", chats, args.new_tokens))
        if args.save:
            pathlib.Path(args.save).write_text(json.dumps(new))
