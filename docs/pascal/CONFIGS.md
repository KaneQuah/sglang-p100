# Suggested configurations: Qwen4-35B-A3B GGUF on P100s

Measured on Tesla P100 16 GB cards capped at 150 W, with 64 GB of host RAM. Card 0 sits in a CPU x16 Gen3
slot and card 1 in a chipset x4 slot. KV is fp16 throughout.

Decode figures are total tok/s over N concurrent ~256-token greedy streams. Prefill is an 8k cold prompt.
Numbers are from [BENCHMARKS.md](BENCHMARKS.md) (2026-12-14, `d39750d8`), except the single-card short-prompt
row for IQ3_S / Q4_K_XL / Q5_K_S (2026-12-13). BENCHMARKS.md has every quant at 8k-1M context.

## Which quant

Quality is measured against UD-Q5_K_S with llama.cpp KLD on wikitext-2, 40 x 512 tokens.

| Quant | KLD | Top-1 agree | Use it when |
|---|---|---|---|
| UD-Q4_K_XL | 0.042 | 92.1% | Default. Fastest and nearly the best quality |
| Q5_K_S | ref | ref | Best quality. Slightly slower, and less KV room on 2 cards |
| GSQ IQ3_S | 0.127 | 86.3% | Only for KV capacity or on one card. Never faster than Q4_K_XL |
| GSQ IQ2_S | 0.260 | 81.1% | The only build that fits one card without RAM spillover |

## Two cards (TP2): the normal setup

Start from the launch line in [README.md § GGUF models](README.md#gguf-models-llamacpp-files):
`--tp 2 --ep-size 1 --mem-fraction-static 0.90 --chunked-prefill-size 4096 --max-mamba-cache-size 40`,
with `NCCL_P2P_LEVEL=PHB SGLANG_QWEN4_GGUF_HOST_EMBED=1`.

| Workload | Config | Numbers |
|---|---|---|
| Chat, agents, coding, 1-8 streams | Q4_K_XL + MTP (`--speculative-algorithm NEXTN --speculative-num-steps 1 --speculative-eagle-topk 1 --speculative-num-draft-tokens 2 --max-running-requests 8`) | Code and edit prompts: 143 / 190 / 242 / 289 tok/s at 1 / 2 / 4 / 8 streams. Prose: 126 / 167 / 218 / 266. 8k prefill 1199 tok/s (1245 plain) |
| Best quality | Q5_K_S + MTP, `--max-running-requests 4 --max-mamba-cache-size 20` | Code and edit prompts: 138 / 181 / 228 tok/s at 1 / 2 / 4 streams. Plain decode at 8 streams: 252 |
| Most KV in VRAM | GSQ IQ3_S, plain | 523k KV tokens. Decode 86 / 135 / 166 / 204. MTP loses at 8 streams; `SGLANG_SPEC_MAX_RUNNING` can stop drafting there (not measured on IQ3_S) |
| Long context, up to 128k | Any quant on default flags, plus `--context-length N` | KV moves to host RAM automatically, with a VRAM hot cache. Q4_K_XL is fastest here: 84 tok/s at 1 stream and 110 total at 8 streams at 128k, prefill 1005 tok/s |
| Long context, 512k-1M | **GSQ IQ3_S**, default flags plus `--context-length 1048576 --chunked-prefill-size 8192` | Only IQ3_S leaves VRAM for the full hot cache. 1 stream: 62 tok/s at 512k, 52 at 1M; 8 streams total 70 / 42. Prefill 618 / 389 tok/s. Q4_K_XL and Q5_K_S get about a tenth of the hot cache: prefill falls to 425 / 283 tok/s at 512k and 121 at 1M (Q4), and 8 streams OOM (Q4 at 1M, Q5 at 512k). Use `--max-running-requests 4` if you must run them that long |

Long-context notes:
- 1M needs the YaRN x4 model directories (`qwen4-*-1m`).
- Two-card long-context decode is limited by card 1's x4 link: with KV in host RAM it runs at about 88% of that link (see BENCHMARKS.md § PCIe traffic).
- In the 1M tests, every needle was found.

## Long documents next to running chats

By default SGLang reads a whole prompt before it returns to running requests, so one long document freezes every
chat. Set `--prefill-decode-interval K`: after each prefill chunk, the server runs K decode steps before the next.

Q4_K_XL, two cards, 2 chats running while two 100k documents arrive (2026-12-16, one run per row):

| Config | Both chats meanwhile | Longest chat gap | Document time to first token |
|---|---|---|---|
| Plain, interval 0 (default) | 0.1 tok/s | 79 s | 80 / 160 s |
| **Plain, interval 32** | **31 tok/s** | **1.8 s** | 99 / 199 s (+24%) |
| MTP, interval 0 (default) | 0.1 tok/s | 83 s | 83 / 168 s |
| **MTP, interval 16** | **31 tok/s** | **1.9 s** | 100 / 201 s (+20%) |

These ran with the four-card switch layout (each card Gen3 x8, shared Gen2 x16 uplink), so do not compare them with
the other tables here.

Use, with `SGLANG_PASCAL_KV_HOST=0` to keep the KV in VRAM:

- Plain: `--context-length 131072 --chunked-prefill-size 2048 --prefill-decode-interval 32 --max-mamba-cache-size 20`
  (145k-token pool, 4 requests)
- MTP: `--context-length 131072 --chunked-prefill-size 2048 --prefill-decode-interval 16 --max-mamba-cache-size 15 --mem-fraction-static 0.92`
  (130k-token pool, 3 requests)

How to tune it:

1. **The chunk size sets the longest chat gap.** About 0.9 s at 1024, 1.7 s at 2048, 3.2 s at 4096. 2048 is the best
   balance; 1024 reads a document 12% slower even without an interval.
2. **The interval sets chat speed against document time.** At chunk 2048 with a 50k document:

   | Interval | Plain: both chats / document | MTP: both chats / document |
   |---|---|---|
   | 8 | 9.5 tok/s / +6% | 17 tok/s / +10% |
   | 32 | 32 tok/s / +25% | 55 tok/s / +41% |

   An MTP step yields up to two tokens and takes longer, so use about half the plain interval.
3. **Check that the document fits the KV pool next to the chats** (`max_total_num_tokens` and `max_running_requests` in
   the server log). If it does not, it waits in the queue until the chats finish. Fewer mamba slots give a larger pool
   but fewer concurrent requests (here about 5 slots each). MTP with the default 40 slots has only a 34k-token pool.
4. **`--enable-mixed-chunk` is not a substitute.** It puts one token per chat into each chunk: the freeze is gone, but a
   chat gets about 0.6 tok/s at chunk 2048. On top of interval 32 it adds at most 0.8 tok/s and slows the document by
   1-2 s. Leave it off. Since `f04ab4d5` it no longer crashes this model, and output matched the unmixed runs with 20k
   and 50k documents, plain and MTP.

Without `--enable-mixed-chunk` too, `POST /set_internal_state` (admin key) changes `prefill_decode_interval` and
`chunked_prefill_size` (up to the launch value) on a running server, so K can be tuned without a reload.

Not tested: answer quality at 100k with an interval, KV in host RAM with an interval, one card, four cards, more than
two chats during a document.

## One card with the Neo kernels (IQ3_XXS)

GSQ IQ3_XXS fits one card without expert spillover when the KV lives in host RAM. These settings use the
[Neo kernel library](README.md#neo-kernels-optional-faster); build it first. Figures are from
[BENCHMARKS.md](BENCHMARKS.md#after-the-vram-and-prompt-attention-work-2026-12-20).

```bash
CUDA_VISIBLE_DEVICES=0 \
SGLANG_PASCAL_NEO_LIB=<build dir>/libneo_ops.so \
SGLANG_QWEN4_GGUF_HOST_EMBED=1 \
SGLANG_PASCAL_KV_HOST=1 SGLANG_PASCAL_KV_HOST_GB=3 SGLANG_PASCAL_KV_HOT_TOKENS=65536 \
SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1 SGLANG_SPEC_LOOKUP_WIDTH=8 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -m sglang.launch_server \
  --model-path model-00001-of-00002.gguf --tokenizer-path <dir> \
  --load-format gguf --quantization gguf --dtype float16 --tp 1 --ep-size 1 \
  --language-model-only --ple-offload-embedding --context-length 131072 \
  --mem-fraction-static 0.975 --chunked-prefill-size 1024 --prefill-decode-interval 16 \
  --cuda-graph-max-bs-decode 2 --disable-prefill-cuda-graph --skip-server-warmup \
  --max-mamba-cache-size 8 --max-running-requests 2 \
  --speculative-algorithm NEXTN --speculative-num-steps 7 --speculative-eagle-topk 1 --speculative-num-draft-tokens 8
```

| Chats at once | Change from the line above | Total tok/s | Hot cache, tokens a layer |
|---|---|---|---|
| 1-2 | none | 92.3 / 128.4, code edit 168-172 | 62232 |
| 4 | `--cuda-graph-max-bs-decode 4 --max-mamba-cache-size 12 --max-running-requests 4 --mamba-radix-cache-strategy extra_buffer_lazy` | 158.1, code edit 167-168 | 25880 |
| 8, short requests | unset `SGLANG_SPEC_LOOKUP_WIDTH`, set `SGLANG_MAMBA_SLOTS_PER_REQUEST=2`, `--speculative-num-steps 1 --speculative-num-draft-tokens 2 --cuda-graph-max-bs-decode 8 --max-mamba-cache-size 18 --max-running-requests 8 --mamba-radix-cache-strategy extra_buffer_lazy` | 157.2 at 4 chats, 170.3 at 8 | 8760 |
| 8 long conversations | the 8-chat line with `--cuda-graph-max-bs-decode 4 --max-running-requests 4` and `SGLANG_PASCAL_KV_HOST_GB=5` | see below | 9416 |

- **Which to take:** the 4-chat line for up to 4 long conversations: its hot cache is three times larger. The 8-chat line
  gives the first token soonest for 8 short requests (0.65 s, against 7.5 s on the 4-chat line).
- **8 long conversations** need free state slots and KV for the chats that are not writing. On the 8-chat line the running
  requests take 16 of the 18 slots, so finished turns are dropped and read again. Measured with 12-turn chats growing to
  about 20k tokens, time to first token over the last four turns:

  | Settings | Chats | Median | Longest | Prompt from cache |
  |---|---|---|---|---|
  | 4-chat line | 4 | 5.1 s | 7.4 s | 90% |
  | 4-chat line | 8 | 99 s | 124 s | 37% |
  | 8 short requests | 8 | 67 s | 107 s | 56% |
  | 8 long conversations | 4 | 2.8 s | 6.6 s | 90% |
  | 8 long conversations | 8 | 16.7 s | 21.1 s | 90% |

  Two cards (Q4_K_XL, 40 slots) held 8 such chats at a median of 5.7 s.
- **Update builds older than 2026-12-21** before using the 4- and 8-chat lines: when the state slots ran out, the server
  stopped with `StateSlotsExhausted`. Requests now wait.
- **`SGLANG_SPEC_LOOKUP_WIDTH=8`** drafts from repeated text on top of MTP (it needs `--speculative-eagle-topk 1` and
  the step and draft-token flags above). It pays on edits; on fresh text it makes no difference up to 4 chats.
  `SGLANG_SPEC_LOOKUP_MID=0` drops its 4-token step to save VRAM (used for Flash-Next in T10.md; not measured on P100s).
- **`extra_buffer_lazy`** needs 3 state slots a chat instead of 4 (with `SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1`).
  `SGLANG_MAMBA_SLOTS_PER_REQUEST=2` allows 2: more chats at once, fewer finished prefixes to resume from.
- **`SGLANG_PASCAL_KV_HOT_SPARE_MB`** (default 112) is the VRAM left free when the KV hot cache is sized, for what is
  allocated afterwards. Free VRAM fell to about 60 MB in our tests without an error. Raise the value if the server runs
  out of memory after start-up; the hot cache gets smaller.
- **`SGLANG_PASCAL_SPARSE_PREFILL_NEO=0`** goes back to the older prompt attention kernel (about 2.5% slower on a 60k read).
- **`SGLANG_SPEC_MAX_RUNNING=N`** stops drafting above N running requests. Off by default: on two cards it cost 7-21%.
- The server logs the hot cache it got.
- **Two cards:** the library changes little (see BENCHMARKS.md), so it is optional there.

## One card: RAM spillover

Use the card in the x16 slot. Spillover streams expert weights over PCIe, and the x4 slot would be about 4x
slower (not measured).

Only IQ2_S fits entirely in one card's VRAM. Every larger quant needs three settings together:
1. `SGLANG_PASCAL_HOST_EXPERTS=N`: the experts of MoE layers 0..N-1 live in pinned host RAM.
2. KV in host RAM with a small VRAM hot cache.
3. One prefill staging slot.

### Launch line (Q4_K_XL)

```bash
CUDA_VISIBLE_DEVICES=0 \
SGLANG_QWEN4_GGUF_HOST_EMBED=1 \
SGLANG_PASCAL_HOST_EXPERTS=21 SGLANG_PASCAL_HX_STAGE_BUFS=1 \
SGLANG_PASCAL_KV_HOST=1 SGLANG_PASCAL_KV_HOST_GB=3 SGLANG_PASCAL_KV_HOT_TOKENS=2048 \
SGLANG_PASCAL_KV_HOT_PACK_GB=0 SGLANG_PASCAL_KV_HOT_STRICT=1 \
python -m sglang.launch_server \
  --model-path model-00001-of-00002.gguf --tokenizer-path <dir> \
  --load-format gguf --quantization gguf --dtype float16 --tp 1 --ep-size 1 \
  --language-model-only --ple-offload-embedding --context-length 32768 \
  --mem-fraction-static 0.97 --chunked-prefill-size 2048 --cuda-graph-max-bs-decode 4 \
  --max-mamba-cache-size 20 --max-running-requests 4 --disable-prefill-cuda-graph
```

### Per quant

All configs serve 4 requests of up to 32k context each. 30k context decode is 1 stream, measured after a 30k prefill.
For 128k, set `--context-length 140000` and `SGLANG_PASCAL_KV_HOST_GB=4`; Q4_K_XL and Q5_K_S also need
`--chunked-prefill-size 1024` (2048 OOMs in the QSA indexer at 128k depth; 1024 costs about 20% prefill). 128k results
for every quant are in BENCHMARKS.md: decode at 1 stream barely moves from 8k to 128k (IQ3_S 27.1 -> 26.6, Q4_K_XL 11.8 -> 11.6).

| Quant | `HOST_EXPERTS` | `KV_HOT_TOKENS` | Decode 1 / 2 / 4 streams | 8k prefill | 30k prefill | 30k decode |
|---|---|---|---|---|---|---|
| IQ2_S | 0 (no spill, KV auto) | - | 59 / 87 / 94 | 624 | 587 (32k) | 32.7 (32k) |
| GSQ IQ3_S | 6 | 4096 | 43.0 / 54.1 / 62.3 | 579 | 546 | 27.0 |
| UD-Q4_K_XL | 21 | 2048 | 14.0 / 14.9 / 15.4 | 683 | 637 | 11.8 |
| Q5_K_S | 22 | 2048 | 13.6 / 14.4 / 14.8 | 656 | 610 | 11.4 |

For comparison, two cards decode at 86-100 tok/s on 1 stream. One card works for IQ2_S and IQ3_S. With
Q4_K_XL and Q5_K_S it fits, but at about 14 tok/s.

### What each setting does, and why these values

- **`SGLANG_PASCAL_HOST_EXPERTS`**
  - Decode reads the routed experts of host layers in place over PCIe. `nvidia-smi dmon` shows the link carrying
    11-12.5 GB/s (about 80% of x16) while the useful expert bytes come to about 5 GB/s: zero-copy reads move more
    than they use. Decode is link-bound and falls as more experts move to RAM.
  - The values above are the lowest that load and pass an 8k prefill and a 30k run at 4 streams, with about
    0.55 GB of VRAM left. One fewer does not start (tried 2026-12-14): Q4_K_XL hx20 and Q5_K_S hx21 leave no
    room under `--mem-fraction-static 0.97`, and IQ3_S hx5 gets 10520 of the 16384 hot-cache lines.
- **KV in RAM + hot cache** (`KV_HOST=1`, `KV_HOST_GB=3`)
  - Qwen4 KV is only about 20 KB a token (10 full-attention layers). The hot cache holds the selected tokens
    in VRAM, which frees 4-5 expert layers compared with a VRAM KV pool.
  - It costs 2-5% at 30k context.
  - `KV_HOT_PACK_GB=0` gives the cache the VRAM that is otherwise held back for the prefill pack. The pack
    is carved from the staging slot (one prefill arena, `SGLANG_PASCAL_PREFILL_ARENA=0` turns that off), so
    with staging on it needs no VRAM of its own and the default 1.25 GB reserve shrinks by one slot.
  - `KV_HOT_STRICT=1` makes the server fail at the first request if the cache gets fewer lines than asked
    for, instead of silently shrinking.
  - Capping a VRAM pool (`--max-total-tokens 32768`) is about 10% slower and holds one 32k request in total.
- **`SGLANG_PASCAL_HX_STAGE_BUFS=1`**
  - Batches of 65+ tokens copy each host layer's experts into a VRAM slot in one transfer, then run the
    normal kernel.
  - The slot is the size of the largest host layer: 330 / 504 / 568 MB for IQ3_S / Q4_K_XL / Q5_K_S.
  - It costs about one expert layer and 4-5% decode, and takes prefill from 93-163 to 580-680 tok/s.
  - A second slot (the default is 2) gave no extra prefill speed and cost one more layer.
  - `SGLANG_PASCAL_HX_STAGE=0` turns staging off.
- **`--max-mamba-cache-size 20 --max-running-requests 4`**: 40 state slots take about 2.4 GB, which a single
  card cannot spare. 20 slots (1.23 GB) is untested as a lever and could go lower for single-user use.

### Host RAM

The pinned expert backing is 1.5 GB (IQ3_S hx6), 9.7 GB (Q4_K_XL hx21) or 10.8 GB (Q5_K_S hx22). Add 3 GB of
host KV and the PLE n-gram table, which is file-backed and read from SSD. Each config fits in 64 GB.

### Not in this branch

Per-expert placement from a routing profile (`SGLANG_PASCAL_HOST_EXPERTS_PROFILE`, branch `p100-hx-prof`)
holds each layer's most-used experts in VRAM instead of whole layers. It gave about +14% decode on held-out
prompts against whole-layer spill at equal VRAM, but has not been merged with the configs above. An adaptive
VRAM expert cache is the next untested lever.

Raw results (benchmark host, outside the repo): `/scratch/sglang-p100/agents/scratch/hx-combo/` (`bench.jsonl`, `pf-*.json`, `lc.jsonl`).
