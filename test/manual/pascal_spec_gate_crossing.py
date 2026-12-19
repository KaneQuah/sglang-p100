"""pascal_spec_gate_crossing.py OUT TOKENIZER_JSON [reps], server on :30000 with SGLANG_SPEC_MAX_RUNNING=1: greedy answers while short chats join and leave, so the gate (T=1) switches both ways mid-answer.
Then the server is left idle, its cache flushed, and every answer is read back in one go (as rescore.py): gap of each
written token to the reader's own top choice. Also: where repeats first differ and how close the top two were there."""
import json, sys, threading, time, requests
from tokenizers import Tokenizer
U = "http://127.0.0.1:30000"; H = {"Authorization": "Bearer bench-local"}; TK = Tokenizer.from_file(sys.argv[2])
src = open(json.__file__).read()[:6000]; REPS = int(sys.argv[3]) if len(sys.argv) > 3 else 2
def wrap(t): return TK.encode(f"<|im_start|>user\n{t}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False).ids
P = {"edit": f"Here is a Python file:\n\n```python\n{src}\n```\n\nRename the variable `obj` to `value` and return the whole file, otherwise unchanged. Return only code.",
     "essay": "Write a detailed essay about the history of the printing press.", "code": "Write a Python class for an LRU cache with tests, then rewrite it with type hints."}
def gen(ids, n, **k):
    return requests.post(U + "/generate", json={"input_ids": ids, "sampling_params": {"max_new_tokens": n, "temperature": 0}, **k}).json()
def flush():
    for _ in range(20):
        if requests.post(U + "/flush_cache", headers=H).status_code == 200: return
        time.sleep(0.5)
    raise SystemExit("flush failed")
def score(name, ids, out):
    flush(); lp, top, B = [], [], 48
    for a in range(0, len(out) - B, 2 * B if len(out) > 400 else B):
        q = ids + out[: a + B]
        s = gen(q, 1, return_logprob=True, top_logprobs_num=1, logprob_start_len=len(q) - B - 1)["meta_info"]
        lp += s["input_token_logprobs"][-B:]; top += s["input_top_logprobs"][-B:]
    gap = [t[0][0] - l[0] for l, t in zip(lp, top)]
    print(f"{name} tokens {len(out)} scored {len(lp)} not-top {sum(x > 0 for x in gap)} gap>0.5: {sum(x > .5 for x in gap)} gap>2: {sum(x > 2 for x in gap)} worst {max(gap):.2f} mean nll {-sum(l[0] for l in lp) / len(lp):.4f}", flush=True)
res = {}
for k, p in P.items():
    ids = wrap(p); first = None
    for rep in range(REPS):
        flush(); stop = threading.Event(); side = []
        def joiners():
            i = 0
            while not stop.wait(1.0):  # ~1 s alone, then a 60-160 token chat beside it
                q = wrap(f"Write a Python function that parses ISO-8601 dates, with docstring and tests. Variant {k}{i}.")
                side.append((q, gen(q, 60 + 50 * (i % 3))["output_ids"])); i += 1
        t = threading.Thread(target=joiners); t.start()
        g = gen(ids, 1500, return_logprob=True, top_logprobs_num=2, logprob_start_len=len(ids)); stop.set(); t.join()
        out, m = g["output_ids"], g["meta_info"]; res[f"{k}{rep}"] = out
        print(f"{k}{rep}: {len(side)} joins, {m.get('spec_verify_ct')} steps for {len(out)} tokens", flush=True)
        score(f"{k}{rep}", ids, out)
        if side: score(f"   joiner {k}{rep}", *max(side, key=lambda s: len(s[1])))
        if first is None: first = out, m["output_top_logprobs"]
        else:
            i = next((i for i, (x, y) in enumerate(zip(first[0], out)) if x != y), None)
            print(f"   vs rep 0: {'same' if i is None else f'differs at {i}, top-2 gap {first[1][i][0][0] - first[1][i][1][0]:.3f}'}", flush=True)
json.dump(res, open(sys.argv[1], "w"))
