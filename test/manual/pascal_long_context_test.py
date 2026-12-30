"""One chat that grows to a very long context: reading and writing speed, and codes hidden all through it.

  python test/manual/pascal_long_context_test.py --tokens 20000 200000 1000000
  python test/manual/pascal_long_context_test.py --tokens 20000 200000 1000000 --read 19711 196840 990112 --probe
Each stage sends the text of the one before plus more, so a server with a prefix cache only reads the new part.
The text is this repository's docs and Python files. A code stands every tenth of a stage's new text. The second line asks more about the last text without sending the
stages again; --read are the prompt tokens that the first line printed, from which the same text is made.
"""

import argparse
import json
import pathlib
import random
import re
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]


def source_text() -> str:
    paths = [
        *(ROOT / "docs").rglob("*.md*"),
        *(ROOT / "python/sglang/srt").rglob("*.py"),
    ]
    paths = sorted(p for p in paths if p.stat().st_size < 200_000)
    random.Random(0).shuffle(paths)
    return "\n\n".join(p.read_text(errors="ignore") for p in paths)


SAMPLING = {"temperature": 0}
# For --marked: a question that cannot be taken for more of the text.
MARK = """

=== END OF THE TEXT ===

The text above is only reference material and is complete. Do not continue it. You are the assistant; answer this \
question of the user from the text, in one short sentence.

Question: """


def ask(url: str, prompt: str, new_tokens: int) -> dict:
    body = {
        "model": "default",
        "messages": [{"role": "user", "content": prompt}],
        **SAMPLING,
        "max_tokens": new_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    request = urllib.request.Request(
        f"{url}/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    start, first, text, usage = time.perf_counter(), None, "", {}
    with urllib.request.urlopen(request, timeout=6 * 3600) as response:
        for line in response:
            if not line.startswith(b"data: {"):
                continue
            chunk = json.loads(line[6:])
            if "error" in chunk:
                raise RuntimeError(chunk["error"])
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices", ()):
                delta = choice["delta"]
                piece = (delta.get("reasoning_content") or "") + (
                    delta.get("content") or ""
                )
                if piece and first is None:
                    first = time.perf_counter()
                text += piece
    end = time.perf_counter()
    first = first or end
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    return {
        "text": text,
        "prompt": usage["prompt_tokens"],
        "cached": cached,
        "first_s": first - start,
        "read": (usage["prompt_tokens"] - cached) / (first - start),
        "write": (usage["completion_tokens"] - 1) / max(end - first, 1e-9),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    parser.add_argument("--tokens", type=int, nargs="+", default=[20_000, 200_000])
    parser.add_argument("--read", type=int, nargs="+", default=[])
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--marked", action="store_true")
    # NemoChonk's own settings: --sampling '{"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}'
    parser.add_argument("--sampling", type=json.loads, default={"temperature": 0})
    parser.add_argument("--new-tokens", type=int, default=600)
    args = parser.parse_args()
    SAMPLING.clear()
    SAMPLING.update(args.sampling)
    source, rng = source_text(), random.Random(1)
    print(f"{len(source)} characters of text", flush=True)
    document, used, codes, ratio = "", 0, [], 3.2  # characters a token
    for tokens in args.tokens:
        wanted = int((tokens - 1500) * ratio * 0.985) - len(document)
        part = source[used : used + wanted]
        if len(part) < wanted:
            print(f"only {len(part)} of {wanted} characters of text are left")
        used += len(part)
        size = len(part) // 10 + 1
        for i in range(0, len(part), size):
            codes.append(f"{rng.randrange(10**6):06d}")
            document += f"{part[i : i + size]}\n\nSecret code number {len(codes)} is {codes[-1]}.\n\n"
        # The first code, one in the middle and the last: near the end of the thinking budget lists get cut.
        chosen = [1, len(codes) // 2, len(codes)]
        question = "\n\nThe text above hides numbered secret codes. Reply with only codes number {}, {} and {}.".format(
            *chosen
        )
        if len(args.read) >= args.tokens.index(tokens) + 1:
            ratio = len(document) / args.read[args.tokens.index(tokens)]
            continue
        r = ask(args.url, document + question, args.new_tokens)
        found = [codes[n - 1] in r["text"] for n in chosen]
        ratio = len(document) / r["prompt"]
        tail = re.sub(r"\s+", " ", r["text"])[-160:]
        print(
            f"{r['prompt']} tokens, {r['cached']} reused: first token {r['first_s']:.1f} s ({r['read']:.0f} tok/s read), "
            f"writes {r['write']:.1f} tok/s, codes (first, middle, last) {found}\n    {tail!r}",
            flush=True,
        )
    if args.probe:
        probe(
            args.url,
            document + (MARK if args.marked else "\n\n"),
            codes,
            args.new_tokens,
        )


def probe(url: str, document: str, codes: list, new_tokens: int) -> None:
    n = len(codes)
    picks = sorted({1, 2, n // 4, n // 2, 3 * n // 4, n - 5, n - 1, n})
    questions = [
        (
            f"What is secret code number {i}? It is written in the text above.",
            codes[i - 1],
        )
        for i in reversed(picks)
    ]
    questions += [
        ("How much is 17 x 23? Ignore the text above.", "391"),
        ("In two sentences: what kind of files is the text above made of?", None),
    ]
    right = 0
    for question, answer in questions:
        r = ask(url, document + question, new_tokens)
        found = answer is None or answer in r["text"]
        right += found
        print(
            f"{question}\n    expected {answer}, {'found' if found else 'NOT FOUND'}; {r['prompt']} tokens, "
            f"{r['cached']} reused, first token {r['first_s']:.1f} s, writes {r['write']:.1f} tok/s\n"
            f"    {re.sub(chr(10), ' ', r['text'])[-500:]!r}",
            flush=True,
        )
    print(f"{right} of {len(questions)}")


if __name__ == "__main__":
    main()
