# Suggested configurations: Qwen4-35B-A3B GGUF on P100s

Measured on Tesla P100 16 GB cards capped at 150 W, with 64 GB of host RAM. Card 0 sits in a CPU x16 Gen3
slot and card 1 in a chipset x4 slot. KV is fp16 throughout.

Decode figures are total tok/s over N concurrent ~256-token greedy streams. Prefill is an 8k cold prompt.
The per-quant numbers for two cards come from [README.md](README.md) (2026-12-12). The single-card numbers
are from 2026-12-13.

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
| Chat, agents, coding, 1-8 streams | Q4_K_XL + MTP (`--speculative-algorithm NEXTN --speculative-num-steps 1 --speculative-eagle-topk 1 --speculative-num-draft-tokens 2 --max-running-requests 8`) | Code and edit prompts: 142 / 186 / 238 / 287 tok/s at 1 / 2 / 4 / 8 streams. Prose: 120 / 167 / 208 / 268. 8k prefill 1241 tok/s |
| Best quality | Q5_K_S + MTP, `--max-running-requests 4 --max-mamba-cache-size 20` | Code and edit prompts: 137 / 180 / 230 tok/s at 1 / 2 / 4 streams. Plain decode at 8 streams: 250 |
| Most KV in VRAM | GSQ IQ3_S, plain | 523k KV tokens. Decode 86 / 134 / 164 / 201. MTP loses at 8 streams; the fix (`SGLANG_SPEC_SKIP_ZERO_STEP_DRAFT_EXTEND=1` + steps=0 gate) is on branch `p100-mtp-gate`, not merged here |
| Long context, 128k-1M | Any quant on default flags, plus `--context-length N` | KV moves to host RAM automatically, with a VRAM hot cache. IQ3_S, 1 stream: 73.5 tok/s at 128k, 60.5 at 512k, 50.4 at 1M |

Long-context notes:
- 1M needs the YaRN x4 model directories (`qwen4-*-1m`).
- Q4_K_XL runs 1M at 1-8 streams on stock flags.
- In the 1M tests, every needle was found.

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

| Quant | `HOST_EXPERTS` | `KV_HOT_TOKENS` | Decode 1 / 2 / 4 streams | 8k prefill | 30k prefill | 30k decode |
|---|---|---|---|---|---|---|
| IQ2_S | 0 (no spill, KV in VRAM) | - | 60 / 89 / 95 | 628 | | |
| GSQ IQ3_S | 6 | 4096 | 43.0 / 54.1 / 62.3 | 579 | 546 | 27.0 |
| UD-Q4_K_XL | 21 | 2048 | 14.0 / 14.9 / 15.4 | 683 | 637 | 11.8 |
| Q5_K_S | 22 | 2048 | 13.6 / 14.4 / 14.8 | 656 | 610 | 11.4 |

For comparison, two cards decode at 86-100 tok/s on 1 stream. One card works for IQ2_S and IQ3_S. With
Q4_K_XL and Q5_K_S it fits, but at about 14 tok/s.

### What each setting does, and why these values

- **`SGLANG_PASCAL_HOST_EXPERTS`**
  - Decode reads the routed experts of host layers in place over PCIe, at about 5 GB/s effective, so speed
    falls as more experts move to RAM.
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
