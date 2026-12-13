"""Quality gate: mean negative log-likelihood of a fixed passage (teacher-forced prompt logprobs).
A wrong expert / router mapping shows up as a large NLL increase; fp rounding moves it by ~0.01.

  python nll_check.py --tag profiled [--out results/nll.jsonl]
"""
import argparse
import json
import urllib.request

PASSAGE = (
    "The lighthouse stood at the edge of the cliff, its white paint peeling in long strips that the wind "
    "carried out to sea. Every evening the keeper climbed the one hundred and twelve steps to the lamp room, "
    "wound the clockwork that turned the great lens, and lit the wick. He kept a log of every ship that passed, "
    "the weather, and the state of the light. In the spring the gulls nested on the gallery rail, and in the "
    "winter storms the spray reached the windows of the lamp room itself.\n\n"
    "def merge_sorted(a, b):\n    \"\"\"Merge two sorted lists into one sorted list.\"\"\"\n    i = j = 0\n"
    "    out = []\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            out.append(a[i])\n"
    "            i += 1\n        else:\n            out.append(b[j])\n            j += 1\n    out.extend(a[i:])\n"
    "    out.extend(b[j:])\n    return out\n\n"
    "Photosynthesis converts light energy into chemical energy. In the light-dependent reactions, water is split "
    "and oxygen is released, while ATP and NADPH are produced. The Calvin cycle then uses these to fix carbon "
    "dioxide into sugars."
)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from tokenizers import Tokenizer
    import os
    tok = Tokenizer.from_file(os.environ.get("TOKENIZER_JSON", os.path.expanduser("~/llm/models/qwen4-iq1s/tokenizer.json")))
    ids = tok.encode(PASSAGE).ids
    lp = []
    W = 16  # <= 24 rows: the LM head stays on the GGUF mat-vec (more dequantizes it, 970 MB)
    for start in range(1, len(ids), W):
        end = min(len(ids), start + W)
        body = json.dumps({"input_ids": ids[:end], "sampling_params": {"temperature": 0, "max_new_tokens": 1},
                           "return_logprob": True, "logprob_start_len": start}).encode()
        req = urllib.request.Request(a.url + "/generate", data=body, headers={"Content-Type": "application/json"})
        d = json.loads(urllib.request.urlopen(req, timeout=900).read())
        lp += [x[0] for x in d["meta_info"]["input_token_logprobs"] if x[0] is not None]
    nll = -sum(lp) / len(lp)
    rec = {"tag": a.tag, "tokens": len(lp), "mean_nll": nll}
    print(json.dumps(rec))
    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
