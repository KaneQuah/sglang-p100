# Benchmarks: Qwen4-35B-A3B GGUF on Tesla P100s (2026-12-14)

All numbers here come from one run on branch `p100` at **d39750d8**. That head includes:
- RAM spillover with prefill staging;
- KV in host RAM with a VRAM hot cache;
- the shared prefill arena;
- deterministic QSA top-k for prefill.

Older tables in [README.md](README.md) are history. Suggested launch settings are in [CONFIGS.md](CONFIGS.md).

**Hardware.**
- Tesla P100 16 GB cards capped at 150 W. Card 0 sits in a CPU x16 Gen3 slot; card 1 in a chipset x4 Gen3 slot.
- 64 GB DDR4-3200 host RAM.
- KV is fp16 everywhere. Greedy decoding.

**Models.**

| Name here | File |
|---|---|
| Q4_K_XL | Unsloth UD-Q4_K_XL |
| Q5_K_S | UD-Q5_K_S |
| IQ3_S, IQ2_S | ISTA-DASLab GSQ-RCO builds |

All four use the full BF16 PLE n-gram table, read from SSD. Quality: [CONFIGS.md § Which quant](CONFIGS.md#which-quant).

**How it was measured.** Raw files on the benchmark host: `/scratch/sglang-p100/agents/scratch/bench-317/`.
- *Short prompts* (`spec_bench.py`). N concurrent streams of 256 tokens (384 for edit), prefill excluded. Each cell is the best of 2 runs; the numbers are **total tok/s** across the streams. There are three prompt types:
  - *prose*: an open story;
  - *code*: write a module;
  - *edit*: repeat a 1.2k-token file with one rename.
- *8k prefill*: best of 3 cold 8k prompts (`pf_check.py`).
- *Long context* (`longctx.py`). One real document with a needle every 64k tokens:
  - contexts are prefixes of it, so each step's prefill figure covers **only the new tokens** at that depth;
  - each of the N streams asks a different needle question and decodes 128 tokens;
  - decode is **per stream**; "total" is aggregate tok/s with time to first token included;
  - "needles" counts correct answers; 8k and 32k contain no needle.

## Two cards (TP2), 32k context, short prompts

Server: `--tp 2 --ep-size 1 --mem-fraction-static 0.90 --chunked-prefill-size 4096 --max-mamba-cache-size 40`.
MTP adds `--speculative-algorithm NEXTN --speculative-num-steps 1 --speculative-eagle-topk 1 --speculative-num-draft-tokens 2 --max-running-requests 8`.

Total tok/s at 1 / 2 / 4 / 8 streams:

| Quant | Mode | prose | code | edit | 8k prefill |
|---|---|---|---|---|---|
| Q4_K_XL | plain | 102 / 163 / 202 / 262 | 100 / 163 / 203 / 262 | 99 / 161 / 199 / 254 | 1245 |
| Q4_K_XL | MTP | 126 / 167 / 218 / 266 | **143 / 190 / 242 / 289** | 143 / 185 / 239 / 286 | 1199 |
| Q5_K_S | plain | 89 / 158 / 196 / 252 | 93 / 158 / 196 / 251 | 97 / 157 / 194 / 245 | 1206 |
| Q5_K_S | MTP (4 max) | 114 / 158 / 209 / - | 138 / 181 / 228 / - | 137 / 179 / 225 / - | 1162 |
| IQ3_S | plain | 86 / 134 / 165 / 203 | 86 / 135 / 166 / 204 | 86 / 133 / 162 / 197 | 1067 |
| IQ3_S | MTP | 104 / 134 / 170 / 160 | 116 / 156 / 188 / 175 | 118 / 154 / 188 / 174 | 1030 |

- On Q4_K_XL and Q5_K_S, MTP wins at every stream count.
- On IQ3_S, MTP loses to plain at 8 streams. `SGLANG_SPEC_MAX_RUNNING` can stop drafting there (not measured on IQ3_S).
- Q5_K_S with MTP fits 4 streams (`--max-running-requests 4 --max-mamba-cache-size 20`).
- Within 2% of the 12-12 numbers (`91a9942`).

## Two cards (TP2), long context: 8k to 1M

Server: default flags plus `--context-length 1048576 --chunked-prefill-size 8192 --max-running-requests 8`, with the YaRN x4 model directories. KV placement is automatic: it moves to host RAM, and the VRAM hot cache gets whatever VRAM the weights leave.

Prefill is tok/s over the new tokens. Decode is per stream at 1 / 2 / 4 / 8 streams. Total is aggregate tok/s at 8 streams.

**IQ3_S.** The hot cache got its full 262144 tokens a layer (5.8 GiB a card):

| Context | Prefill | Decode per stream | Total at 8 | Needles |
|---|---|---|---|---|
| 8k | 966 | 79 / 62 / 39 / 24 | 166 | - |
| 32k | 963 | 78 / 61 / 38 / 24 | 147 | - |
| 128k | 879 | 75 / 58 / 36 / 22 | 98 | 8/8 |
| 512k | 618 | 62 / 45 / 28 / 17 | 70 | 8/8 |
| 1M | 389 | 52 / 35 / 22 / 13 | 42 | 8/8 |

**Q4_K_XL.** The hot cache got 28168 of the 262144 tokens a layer it asked for (1.6 GiB free a card), and the prefill chunk was cut to 4096:

| Context | Prefill | Decode per stream | Total at 8 | Needles |
|---|---|---|---|---|
| 8k | 1171 | 89 / 76 / 47 / 31 | 208 | - |
| 32k | 1164 | 88 / 73 / 45 / 29 | 174 | - |
| 128k | 1005 | 84 / 64 / 39 / 22 | 110 | 8/8 |
| 512k | 425 | 67 / 46 / 29 / 16 | 68 | 8/8 |
| 1M | 121 | 56 / 38 / 23 / OOM | - | 4/4 |

**Q5_K_S.** The hot cache got 25920 tokens a layer, and the chunk was cut to 2048:

| Context | Prefill | Decode per stream | Total at 8 | Needles |
|---|---|---|---|---|
| 8k | 1101 | 88 / 73 / 46 / 30 | 201 | - |
| 32k | 1100 | 86 / 72 / 44 / 28 | 170 | - |
| 128k | 914 | 81 / 64 / 38 / 21 | 108 | 8/8 |
| 512k | 283 | 66 / 47 / 29 / OOM | - | 4/4 |
| 1M | not run (server died at 512k x8) | | | |

Reading these:
- **Up to 128k, Q4_K_XL is fastest**, as on short prompts.
- **Past 128k, IQ3_S wins.** Its smaller weights leave VRAM for the full hot cache and an 8192-token prefill chunk.
  - Q4_K_XL and Q5_K_S hold about a tenth of the hot cache they ask for. Their K/V reads go to host RAM.
  - Their prefill collapses past 512k (Q4_K_XL 1M: 121 tok/s, 71 minutes for the 512k-1M stretch).
- **The OOMs at 8 streams** (Q4_K_XL 1M, Q5_K_S 512k) come from the QSA indexer's prefill scoring. Its scratch grows with context depth, and there is no VRAM left beside the weights.
  - For 512k-1M on these quants, use `--max-running-requests 4`. Or take IQ3_S.
- **IQ3_S against 12-11 (`1d68d85`), same flags:** prefill matches to 512k (966 / 963 / 879 / 618 vs 948 / 946 / 877 / 604).
  - 1M is about 9% slower (389 vs 425). That is the cost of the deterministic prefill top-k: `torch.topk` is about 3.4x slower than the radix kernel at every width, which adds about 2.6 s per 8k chunk at 1M depth. `SGLANG_QSA_DET_TOPK=0` gives the speed back, but runs are then no longer reproducible.
  - Decode matches: 1M x8 13.0 vs 12.4 per stream.

## One card (TP1, card 0 in the x16 slot)

Settings per [CONFIGS.md § One card](CONFIGS.md#one-card-ram-spillover). For these runs, `--context-length 140000` and `SGLANG_PASCAL_KV_HOST_GB=4`.

Decode is per stream at 1 / 2 / 4 streams. Total is aggregate tok/s at 4 streams. All needles at 128k were found (4/4).

| Quant | Host layers, chunk | Context | Prefill | Decode per stream | Total at 4 |
|---|---|---|---|---|---|
| IQ2_S | none (KV auto), 2048 | 8k | 612 | 33.0 / 27.9 / 17.7 | 64 |
| | | 32k | 587 | 32.7 / 27.5 / 17.7 | 62 |
| | | 128k | 545 | 32.0 / 26.7 / 17.2 | 56 |
| IQ3_S | hx6, hot 4096, 2048 | 8k | 557 | 27.1 / 19.8 / 12.8 | 46 |
| | | 32k | 534 | 27.1 / 19.8 / 12.7 | 44 |
| | | 128k | 501 | 26.6 / 19.2 / 12.2 | 40 |
| Q4_K_XL | hx21, hot 2048, **1024** | 8k | 439 | 11.8 / 6.8 / 3.7 | 13.3 |
| | | 32k | 470 | 11.7 / 6.7 / 3.6 | 13.1 |
| | | 128k | 441 | 11.6 / 6.7 / 3.6 | 12.8 |
| Q5_K_S | hx22, hot 2048, **1024** | 8k | 412 | 11.5 / 6.6 / 3.5 | 12.8 |
| | | 32k | 439 | 11.5 / 6.5 / 3.5 | 12.5 |
| | | 128k | 416 | 11.3 / 6.5 / 3.4 | 12.3 |

- With chunk 2048, Q4_K_XL and Q5_K_S prefill faster (8k / 32k: 538 / 590 and 520 / 570), but they OOM at 128k in the QSA indexer's scoring.
- Chunk 1024 fits 128k and costs about 20% prefill.

Short prompts on one card, total tok/s at 1 / 2 / 4 streams:

| Quant | prose | code | edit | 8k prefill |
|---|---|---|---|---|
| IQ2_S | 59 / 87 / 94 | 59 / 88 / 93 | 39 / 63 / 78 | 624 |

The single-card IQ3_S, Q4_K_XL and Q5_K_S short-prompt numbers from 12-13 are in CONFIGS.md: 43.0 / 54.1 / 62.3, 14.0 / 14.9 / 15.4 and 13.6 / 14.4 / 14.8.

Open question: decode after an 8k prompt is slower than short-prompt decode on the same server. It is 13% slower on two cards (Q4_K_XL 89 vs 102) and 44% slower for single-card IQ2_S (33 vs 59). Not investigated yet.

## Neo kernels and lookup drafting, IQ3_XXS (2026-12-19)

Branch `p100` at `7542dbc4`, GSQ IQ3_XXS (YaRN x4 model directory, `--context-length 131072`), cards at 150 W.
[Library build](README.md#neo-kernels-optional-faster).

Total tok/s is completion tokens over wall time, prompts included: 12 short prompts of 300 tokens, N at a time.
Code edit returns a 6,000-character Python file with one rename (about 1,600 tokens, decode rate, 2 runs).
Read 60k is prompt tokens over time to first token for one cold 60k-token document. One run a row.

### One card

Settings: [CONFIGS.md § One card with the Neo kernels](CONFIGS.md#one-card-with-the-neo-kernels-iq3_xxs). MTP is 1 step
of 2 tokens; "lookup 8" is `SGLANG_SPEC_LOOKUP_WIDTH=8` with 7 steps of 8 tokens.

| Drafting | 1 chat | 2 chats | 4 chats | 8 chats | code edit | read 60k |
|---|---|---|---|---|---|---|
| none | 75.1 | 114.6 | 123.8 | 126.2 | - | - |
| MTP | - | - | **145.5** | - | - | - |
| MTP + lookup 8 | 94.8 | 129.2 | 124.7 | - | 170-173 | 861 |

The "none" and "MTP" rows ran with `SGLANG_PASCAL_KV_HOT_TOKENS=16384`, 12 mamba slots and 8 / 4 running requests.
The 4-chat lookup row ran with 26 slots and 8 running requests.

With and without the library, same day, same settings (MTP + lookup 8, 2 running requests), using a library built
from this repository:

| Library | 1 chat | 2 chats | code edit | read 60k |
|---|---|---|---|---|
| yes | 92.3 | 128.6 | 167-173 | 863 |
| no | 69.2 | 87.6 | 101-116 | 598 |

### Two cards, with and without the library

`--tp 2 --ep-size 1 --chunked-prefill-size 2048 --prefill-decode-interval 16 --max-mamba-cache-size 15`, KV placement
automatic, MTP 1 step (`--mem-fraction-static 0.92`) or lookup 8 (`0.84`), `NCCL_P2P_LEVEL=PHB`,
`SGLANG_QWEN4_GGUF_HOST_EMBED=1`.

| Drafting | Library | 1 chat | read 60k |
|---|---|---|---|
| MTP | no | 105.7 | 1133 |
| MTP | yes | 105.2 | 1161 |
| MTP + lookup 8 | no | 106.3 | 1128 |
| MTP + lookup 8 | yes | 104.9 | 1160 |

### After the VRAM and prompt attention work (2026-12-20)

Same tests, with the KV hot cache given the VRAM it can use and prompt attention on a port of Neo's kernel.
"Chats + document" is a cold 60k document (two 30k ones in the last row) arriving beside running chats.

| One card, IQ3_XXS ([settings](CONFIGS.md#one-card-with-the-neo-kernels-iq3_xxs)) | 1 chat | 2 chats | 4 chats | 8 chats | code edit | read 60k | chats + document |
|---|---|---|---|---|---|---|---|
| 1-2 chats, lookup 8 | 92.3 | 128.4 | - | - | 168-172 | 891 | - |
| 4 chats, lookup 8 | - | - | 158.1 | - | 167-168 | 874 | 3 chats at 45.0 tok/s, longest gap 1.3 s |
| 8 chats, MTP | - | - | 157.2 | 170.3 | - | - | 6 chats at 71.3 tok/s, longest gap 1.3 s |

Two cards, Q4_K_XL, MTP: 64 short prompts of 300 tokens, total tok/s (mean of 4 runs, 2 for "before"):

| Build | 4 chats | 8 chats |
|---|---|---|
| before (`a6ee0070`) | 211.9 | 250.0 |
| after, older prompt attention kernel | 212.4 | 249.1 |
| after | 212.5 | 249.6 |

Reading 60k tokens on two cards, KV in VRAM: 1261 before, 1292 with the new prompt attention kernel (mean of 3).
Quality over 8,192 tokens, new kernel against old: mean NLL +0.0011 ± 0.0017 on one card and +0.0023 ± 0.0013 on two
(standard error over 64 texts). Greedy repeats are identical on both.

## PCIe traffic

Sampled once a second with `nvidia-smi dmon -s tu` during the long-context and single-card runs, and split into prefill and decode using the server log. The NVML counters are short samples, so read medians and p90, not single seconds. The analyser is `pcie_analyze.py`, next to the raw data.

Link ceilings: card 0 Gen3 x16 is about 15.8 GB/s, card 1 Gen3 x4 about 3.9 GB/s.

| Setup | Phase | Card 0 host->GPU, median / p90 | Card 1 host->GPU, median / p90 |
|---|---|---|---|
| One card, Q4_K_XL / Q5_K_S spill | decode, 1-2 streams | 11.4-12.4 / 12.2-12.5 GB/s (78-79% of x16) | - |
| One card, Q4_K_XL / Q5_K_S spill | prefill (staging copies) | 5.5-7.3 / 14.0 GB/s (89%) | - |
| Two cards, IQ3_S long context | decode | 4.8-5.1 / 5.0-5.2 GB/s (32%) | 2.2-2.3 / 3.45 GB/s (**88% of x4**) |
| Two cards, IQ3_S long context | prefill | bursts to 4.8 GB/s p90 | bursts to 3.45 GB/s p90 (87%) |
| Two cards, Q4_K_XL / Q5_K_S long context | prefill | bursts to 7.9-13.9 GB/s p90 | 3.48-3.49 GB/s p90 (88%) |

- **One-card spill decode is limited by the x16 link.** The link carries 11-12.5 GB/s, near its practical ceiling, but
  the expert bytes the kernels actually use come to about 5 GB/s (12-13 measurement), so zero-copy reads move roughly twice
  what they need. Copying hot experts into VRAM in bulk would use the link better. More decode speed has to come from fewer bytes over the link, by keeping more experts in VRAM (per-expert placement, an adaptive expert cache), not from faster kernels.
- **Two-card long-context decode is limited by card 1's x4 link.** With KV in host RAM, card 1 sits at about 88% of its link while card 0 uses about a third of its own. Card 1's KV reads set the pace.
  - Ways out: a bigger hot cache on card 1, uneven KV placement, or a better slot for card 1.

## What changed since the 12-12 tables

- **Two-card short-prompt numbers:** unchanged within noise.
- **Deterministic top-k:**
  - `317cab95` made QSA block top-k deterministic. It had also slowed decode 27% (Q4_K_XL 100 -> 73 tok/s at 1 stream), so `24cb38ec` limits it to prefill. Decode is deterministic only with `SGLANG_QSA_DET_TOPK_DECODE=1`, at that cost.
  - `d39750d8` masks in place: the first version's extra copy OOMed one card at 128k.
- **One card, prefill arena (`2afc7380`):** the QSA prefill pack now lives in the staging slot. No speed change.
