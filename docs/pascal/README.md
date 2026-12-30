# SGLang on Pascal (Tesla P100 / P40, sm_60 / sm_61)

Branch `p100` of this fork. Upstream SGLang targets sm_75+; this branch makes the
engine serve on Pascal without changing behaviour on newer GPUs (everything is
gated on `sglang.srt.pascal.is_pascal()`, detected through NVML; `SGLANG_PASCAL=1/0`
forces it).

## What the port does

| Problem on sm_60 | Fix | Where |
|---|---|---|
| `sgl_kernel` AOT wheel has no sm_60 code (38/44 sources use cp.async / mma / cutlass) | `sgl_kernel` import name is aliased to a shim with Triton/torch ops (rmsnorm family, gated activations, MoE sums, `weak_ref_tensor`); off-path names are explicit placeholders that raise if called; unknown names raise `ImportError` so upstream fallbacks still trigger | `python/sglang/srt/pascal/sgl_kernel_shim/` |
| Triton emits sm_70-only PTX: eviction hints, `.acq_rel` etc. on atomics / ld / st, `fence` | Triton stage hook rewrites PTX for cc < 70 (strip hints; relaxed op bracketed by `membar`). Folded into Triton's cache key | `python/sglang/srt/pascal/triton_ptx.py` |
| torch Inductor refuses cc < 7 | `torch.compile` is a pass-through (eager); `SGLANG_PASCAL_TORCH_COMPILE=1` opts back in | `python/sglang/srt/pascal/__init__.py` |
| JIT CUDA kernels: `__grid_constant__`, `tanh.approx` need sm_70 / sm_75 | dropped / `tanhf` below those archs | `kernels/jit/include/sgl_kernel/{utils,activation}.cuh` |
| FlashInfer | platform capability off on Pascal: triton attention, pytorch sampling | `srt/platforms/cuda.py` |
| HiCache copy kernels use L1 eviction hints, which need sm_70 | `.cg` loads and stores below sm_70 | `kernels/jit/csrc/kvcacheio/hicache.cuh` |
| JIT custom all-reduce (v2) needs NVLink and sm_70 memory-model PTX | sm_60 forms in `ptx.cuh` (volatile ld/st, scoped atom/red, `membar.sys`); enabled for 2 ranks with PCIe P2P, messages <= 64 KB (`SGLANG_PASCAL_CUSTOM_AR_MAX_KB`; 1 MB runs at ~2 GB/s, 4 MB hangs), larger ones stay on NCCL. 5-25 us vs NCCL 28-53 us; `SGLANG_PASCAL_CUSTOM_AR=0` turns it off | `distributed/device_communicators/custom_all_reduce_v2.py`, `include/sgl_kernel/distributed/ptx.cuh` |
| Hyper-connection mix (rank 256, 8 MB fp16 weights, 80 calls/step) is 7 eager kernels, ~60-105 us | 2-kernel CUDA mix for <= 8 rows (split-K down + fused up/sigmoid/mean): 25 us at 1 row, 58 at 8; `SGLANG_PASCAL_HC_MIX=0` turns it off | `srt/pascal/hc_mix.py`, `kernels/jit/csrc/gemm/hc_mix_pascal.cuh` |
| `sm75` gate in the model loader | admits Pascal (fp16 fallback below sm_80 already exists upstream) | `model_runner_components/load_model_utils.py` |
| JIT nvcc must not be CUDA 13 (no sm_60) | Pascal mode moves `CUDA_HOME` to the newest CUDA 12.x when nvcc is 13+ | `pascal/__init__.py` |

No bf16 arithmetic on Pascal: models are served in **fp16** (upstream's sm<80 rule).

## Install (CUDA 12.x driver, Python 3.12)

```bash
python3 -m venv .venv
.venv/bin/pip install "torch==2.14.1" torchvision "torchaudio==2.11.0" \
    --index-url https://download.pytorch.org/whl/cu126      # cu126 wheels ship sm_60
# sglang deps minus the sm_75+/CUDA-13 packages (flashinfer, sglang-kernel,
# deep-gemm/ep, fa3, flash-mla, cutlass-dsl, tilelang, nvshmem, cuda-python>=13):
.venv/bin/pip install -r docs/pascal/requirements-pascal.txt \
    --extra-index-url https://download.pytorch.org/whl/cu126
SGLANG_BUILD_RUST_EXTS=none .venv/bin/pip install --no-deps --no-build-isolation -e python
```

## Run

```bash
.venv/bin/python -m sglang.launch_server --model-path <hf-model> --tp 4 --port 30000
```

No Pascal-specific flags are needed. Useful ones for agent serving:
`--enable-cache-report` (returns `cached_tokens`), `--schedule-policy lpm`
(longest-prefix-match first), `--chunked-prefill-size 4096`.

## GGUF models (llama.cpp files)

Suggested launch configurations per card count, quant and workload, including one card with
experts and KV spilled to host RAM: [CONFIGS.md](CONFIGS.md).

```bash
# Qwen4-35B-A3B UD-Q4_K_XL on 2 cards (36 GB file; the 10.7 GiB PLE n-gram table
# stays block-quantized in pinned host RAM, gathered over UVA)
NCCL_P2P_LEVEL=PHB python -m sglang.launch_server \
  --model-path model-00001-of-00002.gguf --tokenizer-path <dir with tokenizer + config.json> \
  --load-format gguf --quantization gguf --dtype float16 --tp 2 --ep-size 1 \
  --language-model-only --ple-offload-embedding --mem-fraction-static 0.90 \
  --chunked-prefill-size 4096 --max-mamba-cache-size 40 --cuda-graph-max-bs-decode 16 \
  --context-length 131072 --disable-prefill-cuda-graph
```

Without `--context-length` the KV cache is sized for the model's 1,048,576 tokens and takes 12.2 GiB of RAM a card.
Capturing prefill graphs ran out of VRAM with this setup.

`--ep-size 1` splits every expert across the cards (gate/up rows and down columns: each card's half of a
down row is one super-block), so both cards do the same work for every token. `--ep-size 2` (128 whole
experts a card) also works; the busier card then holds the other at each MoE all-reduce (~17 us median).
`--max-mamba-cache-size 40` allows 8 running requests (5 state slots each);
more slots take KV memory. `NCCL_P2P_LEVEL=PHB` lets NCCL use P2P between
cards on CPU root ports. `SGLANG_QWEN4_GGUF_HOST_EMBED=1` keeps the IQ4_NL
token table in pinned host RAM too (UVA gather): KV grows from 48.5k to 96.6k
tokens at the same speed.

#### Images and video

llama.cpp keeps Qwen4's vision tower in a separate file (`mmproj-*.gguf`, about 0.9 GB). Put one next to the model's
`.gguf` and leave out `--language-model-only`. The model's `config.json`, `preprocessor_config.json` and
`video_preprocessor_config.json` must be there too. F16, BF16 and quantized files all load, as fp16.

- Without an mmproj file the server is text-only. With several it stops and asks for one.
- `--language-model-only` still turns vision off when the file is there.
- On a P100 the blocks of the tower stay in pinned RAM and are copied to the cards one at a time while an image is
  read, so that the text model keeps the VRAM. `--mm-enable-dp-encoder` runs out of memory on two 16 GB cards.
- Pass `--mm-preprocessing-device cpu`: the cards have no room for it.
- Larger media are scaled down to 2,048 tokens an image and 8,192 a video (one token covers 32x32 pixels). Set
  other limits with `--mm-process-config`; the tower's time grows with the square of an image's size.
- Video needs `decord2` (in `requirements-pascal.txt`).

Measured on two P100s with UD-Q4_K_XL:

| Input | First token |
|---|---|
| One picture, about 400 tokens | 1.0-1.5 s |
| Two pictures | 1.5 s |
| 3000x2000 picture, scaled to the limit | 3.7-3.8 s |
| Short mp4 | 2.6-2.8 s |

Text is as fast as without a tower (125-144 tok/s writing). On 21 simple drawings with text and two questions each, 42 of
42 answers held the right text, as in llama.cpp with the same files.

VRAM is nearly full: it peaks at about 16,265 MiB a card, with 10 MiB free at the lowest point. The log can show
out-of-memory warnings while a picture or a long text is read; the server recovered from all of them and no request
failed.

Several pictures at once, all answers right:

| | One message, all done | As separate chats, all done |
|---|---|---|
| 2 pictures | 1.5 s | 2.9 s |
| 4 pictures | 2.6 s | 3.1 s |
| 8 pictures | 5.0 s | 5.7 s |
| 2 of 3000x2000 | 7.7 s | 7.5 s |
| 4 of 3000x2000 | 14.8 s | 14.4 s |

At the lowest point 4 MiB of VRAM was free.

**Limit the number of pictures.** All pictures of a request are prepared in RAM before its length is checked, so a
request with far too many can use up the RAM: 72 pictures of 3000x2000 stopped a server that was capped at 21.5 GB.
`--limit-mm-data-per-request '{"image": 16}'` refuses such a request in 0.2 s, before its pictures are loaded. A chat sends
its earlier pictures again with each message, so they count too. With the limit, 16 pictures of 3000x2000 in one message
were all read correctly; the first word came after 59 s, and RAM use grew by about 2 GB. The limit is per request: several
such requests at the same moment can still use up the RAM, so take a lower one, such as 8, if many chats send large
pictures.

Chats with a temperature above 0 write about 10% slower than at 0 when drafting. `min_p` is refused with drafting.

### Older model families

These GGUF families load with the weights of the original checkpoint: checked on CPU with tiny random
Q8_0 models, whole and split for two cards. Of the families in the table, only Llama has run on P100s
(below).

| Family | Before | `config.json` + tokenizer next to the `.gguf` |
|---|---|---|
| Llama, Granite | ran on scrambled query/key heads | needed for Llama 3.1+ and Granite |
| Mistral | refused with a `config.json`, scrambled without | optional |
| Mixtral, Qwen2-MoE | refused | needed for Mixtral |
| Gemma 1, 2 | norms off by one | needed for Gemma 1 |
| Gemma 3 (text) | refused | needed for 4B and larger; the vision tower is not loaded |
| Gemma 4, all sizes | refused | recommended, and needed for images (below); the audio tower is not loaded |
| GPT-OSS | refused | needed |
| Qwen3.5, 3.6, 3.8 | refused, except Q8_0 files with a text-only `config.json` | needed; the original one works; the vision tower and MTP layer are not loaded |
| Qwen3.5-type MoE (35B A3B, Ornith 1.5 35B) | refused | the same |
| Muse Glimmer 1.5 30B (text) | failed while loading | only the tokenizer files; leave `config.json` out, it selects the image model |

Start from `--load-format gguf --quantization gguf --dtype float16 --tp 2 --ep-size 1`. GPT-OSS and Gemma 3
can exceed the fp16 range, so give them `--dtype float32`: the quantized weights stay packed, while
activations, KV cache, embedding and (for GPT-OSS) LM head take twice the memory. GPT-OSS experts are
converted from MXFP4 to Q8_0 without loss while loading, which makes 20B about 20 GB, so it needs two cards;
120B does not fit.

Gemma 4 E4B and 26B A4B have run on two P100s, and `--dtype float16` gave the same replies as float32 to six
test prompts, faster. By file size, E2B also fits one card and 12B and 31B need both; these have not been run.
The 26B A4B experts are 704 wide, which is not a whole number of 256-value blocks, so llama.cpp stores
`ffn_down_exps` in a 32-value type (Q5_1 and Q8_0 in the UD-Q4_K_XL file). The experts run on the generic GGUF
kernels: the fused Pascal ones take SiLU only.

Run on 2x P100 16GB (`--tp 2 --ep-size 1`, 8k context, about 950 tokens in and 256 out). The float16 rows are
commit a1b0c43d, mean of 2 runs. The float32 rows are commit 9735eff8, before the faster Q8_0 kernels for these
widths, mean of 3 runs:

| Model | dtype | Write, 1 chat | Write, 4 chats total | Read, 1 chat | Peak memory a card | Right answers |
|---|---|---|---|---|---|---|
| Gemma 4 E4B Q8_0 | float16, `SGLANG_PASCAL_HOST_AR=1` | 81.0 tok/s | 148.8 tok/s | 1,099 tok/s | 14,429 MiB | 5 of 5 |
| Gemma 4 E4B Q8_0 | float16 | 72.3 tok/s | 156.0 tok/s | 1,103 tok/s | 14,461 MiB | 5 of 5 |
| Gemma 4 E4B Q8_0 | float32 | 42.1 tok/s | 67.6 tok/s | 694 tok/s | 15,549 MiB | 5 of 5 |
| Gemma 4 26B A4B UD-Q4_K_XL | float16, `SGLANG_PASCAL_HOST_AR=1` | 79.3 tok/s | 152.7 tok/s | 636 tok/s | 14,433 MiB | 5 of 5 |
| Gemma 4 26B A4B UD-Q4_K_XL | float16 | 70.3 tok/s | 145.1 tok/s | 625 tok/s | 14,507 MiB | 5 of 5 |
| Gemma 4 26B A4B UD-Q4_K_XL | float32 | 41.9 tok/s | 75.3 tok/s | 336 tok/s | 16,141 MiB | 5 of 5 |

These cards cannot copy to each other directly (`NCCL_P2P_DISABLE=1 SGLANG_PASCAL_CUSTOM_AR=0`). There,
`SGLANG_PASCAL_HOST_AR=1` sums the cards' results through shared host memory instead of NCCL, and writing with one
chat is 12-13% faster with the same replies. E4B's total for four chats depends on how the server groups the four prompts:
148.8 tok/s is with groups of 1 and 3 and 156.0 with 2 and 2; the unmeasured warm-ups had them the other way round
(166.5 with the setting, 140.4 without). Not run with it: long prompts, other sizes.

```bash
NCCL_P2P_DISABLE=1 SGLANG_PASCAL_CUSTOM_AR=0 SGLANG_PASCAL_HOST_AR=1 python -m sglang.launch_server \
  --model-path gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf --load-format gguf --quantization gguf --dtype float16 \
  --tp 2 --ep-size 1 --context-length 8192 --disable-prefill-cuda-graph --mem-fraction-static 0.85 \
  --max-running-requests 8 --cuda-graph-max-bs-decode 8 --chunked-prefill-size 4096
```

For images, put the model's `mmproj-F16.gguf` next to the `.gguf`, with the original `config.json`,
`processor_config.json` and tokenizer files, and add `--mm-preprocessing-device cpu`:

- Without an mmproj file the server is text-only. With several it stops and asks for one. The 12B has another kind of
  vision input and stays text-only.
- An image takes up to 280 tokens. For small print, `--mm-process-config '{"image": {"max_soft_tokens": 1120}}'`
  allows more (70, 140, 280, 560 or 1120).
- On a P100 the tower stays in pinned RAM and is copied to the cards one block at a time while an image is read.
- 26B A4B lets all parts of an image see each other only if one prefill chunk holds the whole image. An image that is
  split over two chunks is read in order, like text, and the server log says so. E4B always reads that way.

Run on 2x P100 16GB (commit 30be6044, the launch command above with an mmproj, one run a model):

| | E4B Q8_0 | 26B A4B UD-Q4_K_XL |
|---|---|---|
| Text in 21 simple drawings, two questions each | 41 of 42 right | 42 of 42 |
| First token, new picture | 0.6 s | 1.8 s |
| First token, same picture again | 0.2 s | 0.2 s |
| First token, two pictures in one message | 1.1 s | 3.1 s |
| First token, four chats with a picture at once | 0.7-3.5 s | 6.2-7.9 s |
| Writing, 1 chat, text only | 81.0 tok/s | 78.6 tok/s |
| Peak memory, card 0 | 14,357 MiB | 14,387 MiB |

E4B's one miss was a zero for the letter O. A list in small print on a 3000x2000 picture is too small at the default
280 tokens: both models gave wrong numbers rather than say so. With 1,120 tokens 26B A4B read all of it, with the first
token after 5.5 s and a peak of 14,733 MiB. Not run: video, longer contexts with pictures, other sizes.

On commit 9735eff8 (26B A4B in float16 with the `q8_gemm_half` row check added), all four also found a fact in a
3,800-token prompt, and 26B A4B in float16 in a 24,380-token one (32k context).

Run on 2x P100 16GB (commit 0f8beec1 plus the RAM fix that followed it, 8k context, 256 tokens out):

| Model | Write, 1 chat | Write, 4 chats total | Read, about 3,700 tokens | Peak memory a card | Right answers |
|---|---|---|---|---|---|
| Ornith 1.5 35B Q5_K_M, later run | 129 tok/s | 224.8 tok/s (earlier run) | 1,361 tok/s | 14,943 MiB | 5 of 5 |
| GPT-OSS 20B F16, `--dtype float32` | 71.4 tok/s | 135.9 tok/s | 751 tok/s | 16,057 MiB | 5 of 5 |
| Qwen3.8 27B UD-Q6_K, later run | 31.6 tok/s | 47.6 tok/s | 219 tok/s | 15,191 MiB | 5 of 5 |
| Muse Glimmer 1.5 30B Q6_K, later run | 28.8 tok/s | 46.2 tok/s | 200 tok/s | 15,405 MiB | 5 of 5 |

The later runs had merged parts of different quant types kept apart, and Qwen3.8 and Muse Glimmer also the Q4_K / Q5_K
/ Q6_K mat-vec for matrices wider than 2,048 columns. With the first change only, they wrote 18.0 and 15.3 tok/s.
All four also found a
fact in a prompt of about 6,700 tokens. The host-memory settings above were on. GPT-OSS needs `--mem-fraction-static 0.92`: at 0.85 its KV pool is smaller than the 8k context. The others ran with 0.90, and
Ornith and Qwen3.8 with `--max-mamba-cache-size 20`.

Run on 2x P100 16GB (commit cdc6e20f, fp16, `--tp 2`, 8k context, about 1,000 tokens in and 256 out, prompt
cache cleared, mean of 3 runs):

| Model | Write, 1 chat | Write, 4 chats total | Read, 1 chat | Right answers |
|---|---|---|---|---|
| Qwen3 8B Q8_0 GGUF | 84 tok/s | 133 tok/s | 697 tok/s | 5 of 5 |
| Llama 3.1 8B Instruct Q8_0 GGUF | 89 tok/s | 133 tok/s | 733 tok/s | 5 of 5 |
| Llama 3.1 8B Instruct safetensors | 49 tok/s | 80 tok/s | 753 tok/s | 4 of 5 |

The two Llama versions gave the same text on four of the five questions; on the fifth the safetensors run
made an arithmetic slip. Five questions are a smoke test, not an accuracy benchmark. These runs kept the
prefill CUDA graph, which took 2 to 6 minutes of each start and 1.1 to 1.3 GB per card;
`--disable-prefill-cuda-graph` skips it.

On a P100 the experts of a step of 1 to 8 tokens run in one launch that asks for each row of weights before the
one in hand is used up (`pascal/moe_window.py`; the kernel is [404 Engine](https://github.com/junkgpulab/404-engine)'s,
MIT). `SGLANG_PASCAL_MOE_STREAM_ROWS=0` brings the older kernels back. On 2x P100 16GB (UD-Q4_K_XL,
`SGLANG_SPEC_LOOKUP_WIDTH=8 SGLANG_SPEC_LOOKUP_MTP_STEPS=3`, one start each; the 4 / 8 token, error and four-chat rows
are from commit 377fc4c3, which streamed only steps of 3 to 8 tokens, the others from 0baaef24):

| | Older kernels | Streamed |
|---|---|---|
| One MoE block, 1 / 2 tokens (layers 0, 16, 24) | 71-73 / 86-99 us | 48-50 / 60-66 us |
| One MoE block, 4 / 8 tokens (same layers) | 117-134 / 168-204 us | 81-87 / 129-146 us |
| Largest error against fp32 | 6.0e-4 to 1.8e-3 | 2.0e-4 to 2.2e-4 |
| Writing step, one chat, prose and code | 19.7-20.0 ms | 18.4-18.6 ms |
| Prose / code, one chat (median of 6) | 102-109 / 161-177 tok/s | 111-115 / 178-185 tok/s |
| File edit, one chat (median of 6) | 280 tok/s | 306 tok/s |
| Four chats, total | 223 tok/s | 250 tok/s |

GSM8K with the streamed kernel: 99 of the first 100 (sgl-eval 0.1.3, 4 at a time, temperature 0.7, top_p 0.8, top_k 20,
thinking off); the same 100 were not run on the older kernels. A prompt repeated at temperature 0 can still give another
text now and then, with either set of kernels: the drafter's choice between copied and drafted tokens differed first.

The hyper-connection combine, the mix and the first products behind it (input projections, or router, picks and shared
gate|up rows) of a step of 1 to 4 tokens also run in one launch, `pascal/hc_step.py`, again 404 Engine's kernel.
`SGLANG_PASCAL_HC_STEP_ROWS=0` brings the separate ones back. Same machine and flags, commit e82b5679, one start each,
median of 3:

| | Separate kernels | One launch |
|---|---|---|
| Combine, mix and projections, 4 / 2 / 1 tokens | 74 / 73 / 64 us | 52 / 48 / 45 us |
| Largest error against fp64 (random weights) | 2.7e-4 to 6.6e-4 | 2.1e-4 to 2.3e-4 |
| Writing step of 2 / 4 tokens | 12.4 / 17.8 ms | 10.3 / 15.5 ms |
| Code, one chat | 185-191 tok/s | 209-213 tok/s |
| File edit, one chat (steps of 8 tokens: not covered) | 303 tok/s | 305 tok/s |

With `SGLANG_SPEC_LOOKUP_MTP_STEPS=3` the MTP layer drafts three tokens only while at least
`SGLANG_SPEC_LOOKUP_MTP_MIN_ACCEPT_RATE` (0.7) of its recent drafts were right, else one; 0 always drafts three. Measured
before the joined kernel, commit f66ccd2a, always three against 0.7: four prose prompts 115 / 117 / 126 / 95 against 125 /
124 / 128 / 124 tok/s; code 183-188 against 186-190; a file edit 308 with both. At 0.8 code fell to 173-176.

MTP drafting (the GGUF's `blk.40` NextN layer) adds:

```bash
SGLANG_QWEN4_GGUF_HOST_EMBED=1 ... --speculative-algorithm NEXTN \
  --speculative-num-steps 1 --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 2 --max-running-requests 8
```

The draft shares the target's host embedding module and quantized LM head.
llama.cpp normalizes `nextn.hnorm` per hc stream; that is the default for GGUF
(`SGLANG_QWEN4_MTP_HNORM=joint|stream`). One draft step is the sweet spot:
8 requests x 2 verify tokens = 16 rows, the widest the GGUF mat-vec kernels
take; 2 steps (24 rows) drop 8-agent throughput from 65 to 48 tok/s.

### NemoChonk (Mistral 5 Nano, 95B-A7B)

Text, and images with an mmproj file (below), from a llama.cpp GGUF whose tensors use the legacy, K-quant or IQ types. MXFP4 tensors (the Q3_K_XL file)
are not supported. The model's maths are checked on a CPU against a transcription of llama.cpp's graph
(`test/registered/unit/models/test_nemochonk.py`), and the real file has run on two P100s (below).

```bash
# IQ3_XXS (37 GB) on 2 cards: six late MoE layers live in system RAM (about 7 GB) and keep
# their 128 most recently used experts in VRAM.
SGLANG_PASCAL_HOST_EXPERTS="22,24,29,30,32,33" SGLANG_PASCAL_EXPERT_SLOTS=128 \
SGLANG_PASCAL_HX_STAGE=0 SGLANG_PASCAL_HOST_AR=1 NCCL_P2P_LEVEL=PHB python -m sglang.launch_server \
  --model-path NemoChonk-Nano-95B-A7B-IQ3_XXS.gguf \
  --load-format gguf --quantization gguf --dtype float16 --tp 2 \
  --mem-fraction-static 0.97 --chunked-prefill-size 1024 --max-mamba-cache-size 10 \
  --max-running-requests 1 --context-length 8192 --max-total-tokens 16384 --reasoning-parser mistral \
  --hybrid-cache-checkpoints-level 3 --mamba-track-interval 2048
```

Measured on two P100s with `NCCL_P2P_DISABLE=1 SGLANG_PASCAL_CUSTOM_AR=0` (that PC cannot use direct card-to-card copies),
one chat, a different real document each time, 256 tokens written, nothing cached, two runs each:

| Prompt | First word | Reading | Writing after it |
|---|---|---|---|
| 1,000 tokens | 2.4 s | 415-418 tok/s | 62-67 tok/s |
| 4,000 tokens | 9.3-11.1 s | 362-432 tok/s | 57-62 tok/s |
| 7,500 tokens | 17.8-18.2 s | 412-422 tok/s | 61-64 tok/s |

After a short prompt it writes 71-73 tok/s; experts missing from the VRAM slots are copied while the card computes. Peak VRAM is 16,071 MiB a card, which leaves 198 MiB, and at least 8 GB of a
31 GB PC's RAM stayed free. llama.cpp (9c6a37d) with the same file and texts there wrote 18-20 tok/s and read 259-294. Twenty documents
of 3,000 to 5,800 tokens read at about 390 tok/s, against about 100 with `SGLANG_PASCAL_MERGED_STEPS=0` on an earlier
commit, which turns the merged kernels below off; all 80 answers were right with both. Time reading with real text:
prompts made of a few repeated words route to few experts.

For several chats or a 16k context, keep more layers in RAM:
`SGLANG_PASCAL_HOST_EXPERTS="14,15,17,19,22,24,29,30"`, `--max-running-requests 4 --max-mamba-cache-size 20
--context-length 16384 --max-total-tokens 24576`. Each chat needs 5 state slots, so with 10 only two run at once.

- Before the last two writing kernels, one chat wrote 51-52 tok/s here and four 73-74 in total. Four prompts of 1,980 tokens sent together all had their first
  word after 18.7 s.
- The peak is 15,463 MiB a card, but only 3.6 GB of the 31 GB PC's RAM stayed free.

Notes:

- The last two flags make follow-up questions quick: after a 5,048-token document they had their first word in 0.4-0.8 s
  instead of about 12.5 s. At the default level 2 only the state near the end of an answer is kept. The model's thinking
  is not sent back, so the next turn often cannot use that state and reads everything again. Writing speed and VRAM did
  not change. There are 10 states in all, so switching between several long chats still means reading some again.
- The late layers reuse few experts within a chat: about 95% of their routes found the expert in a slot. The early
  ones (3 to 9) reuse far fewer.
- The token pool of the first setup ended at 8,934 tokens, whatever `--max-total-tokens` says: room for one full-length
  chat. It is about 87 MiB, so a lower `--mem-fraction-static` leaves no room for it unless `SGLANG_PASCAL_EXPERT_SLOTS`
  goes down too (a slot is about 6.3 MiB a card over the six layers).
- Accuracy: 98 of the first 100 GSM8K questions (sgl-eval 0.1.3, temperature 1.0, top-p 1.0, min-p 0.005, reasoning
  effort high, up to 7,000 tokens; none was cut off). Without the merged kernels it was 98 too.
- Tool calls need `--tool-call-parser mistral` as well; two were checked and came out right.
- The config and the tokenizer come from the GGUF. The Triton attention and expert backends are the defaults.
- The model always thinks first: its template takes `reasoning_effort` low, high (the default) or max, not none.
- `--tp` is 1 or 2, without data, expert or pipeline parallelism.
- The token table (1.6 GB as fp16) always stays in pinned RAM.
- MoE layers are 3-5, 7-10, 12-15, 17-20, 22-25, 27-30, 32-34 and 36-37.
- Merged kernels (`python/sglang/srt/pascal/merged_steps.py`): one launch for the projections of a GDP layer, for each
  read and write of the residual streams, for the router, for the routed experts of up to 128 tokens, and for the rest
  of a GDP layer's writing step (convolution, recurrence and norm); three for a writing step of the sparse attention.
  When writing, the weights are multiplied two at a time in fp16 and summed in fp32. They fetch each row of weights ahead, because on a P100 weights outside the
  4 MB L2 otherwise stream at only about 76 GB/s. Longer chunks group the experts in VRAM by expert and multiply in
  fp16. Experts in RAM that are not in a slot are first copied there, each once a chunk
  and in pieces if they do not all fit. Without slots, more than 64 tokens take one product per expert, read from RAM.
- The first start after an update can take 8 minutes longer, while the changed kernels compile. The result is cached.
- `--chunked-prefill-size 2048` with 96 slots and 0.96 read 8-11% faster and wrote 2-8% slower.
- The GDP layers' convolution windows are stored in fp16 on Pascal. With `SGLANG_MAMBA_CONV_DTYPE=bfloat16` the merged
  GDP step does not run.
- No MTP drafting or PD disaggregation; HiCache works, see [below](#chat-history-in-ram-and-on-disk-hicache).

For images (this model takes no video), put its `mmproj-*.gguf` (F16, 3.3 GB) next to the `.gguf`; nothing else is
needed. Without the file, or with `--language-model-only`, the server is text-only. On a P100 the blocks of the vision
tower stay in pinned RAM and are copied to the cards one at a time while an image is read, so that the experts keep the
VRAM. Pass `--mm-preprocessing-device cpu`. The tower is checked on a CPU against Mistral's reference encoder with small
random weights (`test/registered/unit/models/test_nemochonk_vl.py`).

With pictures, keep layers `14,15,17,19,22,24,29,30` in RAM: with six layers there, text alone already comes within
about 90 MiB of the limit (not tried with pictures). Measured on two P100s with those eight layers, 128 slots and `--mem-fraction-static 0.97`, one chat at a time:

| | 8k context | 16k context, `--max-total-tokens 24576` |
|---|---|---|
| First token, 3000x2000 picture | 11.0 s | 46.8 s with 12,000 tokens of text |
| First token, 3,438 tokens of text | 9.5 s | not measured |
| Writing | 48-55 tok/s | not measured |
| Peak VRAM a card | 16,217 MiB | 16,255 MiB |
| Lowest free VRAM | 54 MiB | 16 MiB |

At 8k, five of five questions about pictures were answered correctly, and the text in 21 of 21 simple drawings was read
(one answer had a long dash for a hyphen). The log can show out-of-memory warnings, more of them at 16k; the server
recovered from all of them and no request failed. Do not run several picture chats at once with the 16k settings: that is
not tested, and almost no VRAM is left. About 14 GB of RAM is pinned.

Several pictures at once with the 8k settings, all answers right. Separate chats wait for each other:

| | One message, all done | As separate chats, first word of the first / last | All done |
|---|---|---|---|
| 2 pictures | 7.7 s | 6.0 / 10.5 s | 11.6 s |
| 4 pictures | 14.1 s | 3.4 / 17.7 s | 19.4 s |
| 8 pictures | 26.8 s | 3.5 / 36.1 s | 37.3 s |
| 2 of 3000x2000 | 23.4 s | 11.2 / 23.4 s | 24.5 s |
| 3 of 3000x2000 | 36.8 s | not measured | not measured |
| 4 of 3000x2000 | not measured | 11.4 / 48.1 s | 49.2 s |

With the large pictures 12 MiB of VRAM was free at the lowest point. Five of them in one message do not fit the 8k
context: the server refuses the request with a clear error and goes on.

### Qwen3.8 Flash Next

ISTA-DASLab's `Qwen3.8-Flash-Next-GSQ-RCO` in IQ3_XXS (two files, 75.8 GB), text only, on 2 cards. 28.8 GB of it is
the n-gram table, which stays on the SSD. The rest, 47 GB, is shared between the cards and system RAM: the most used
experts of every layer stay in VRAM, and the others (18.7 GiB) in RAM. Which ones stay is decided by a plan file:

```bash
# 1. once: count which experts the model picks, on a server started with --enable-return-routed-experts,
#    with whole layers in RAM: the launch below without SGLANG_PASCAL_EXPERT_PLAN, but with SGLANG_PASCAL_EXPERT_SLOTS=16
#    SGLANG_PASCAL_HOST_EXPERTS="0,2,4,28,29,30,32,34,35,37,38,39,42,43,44,46,47"
python -m sglang.srt.pascal.expert_plan record --out use.npy
# 2. write the plan: 12,160 MiB of experts and slots a card
python -m sglang.srt.pascal.expert_plan plan --model Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --use use.npy --cards 2 --slots 32 --vram-mb 12160 --out plan.json
# 3. serve
SGLANG_PASCAL_EXPERT_PLAN=plan.json SGLANG_PASCAL_EXPERT_SLOTS=32 SGLANG_PASCAL_HX_STAGE=0 \
SGLANG_QWEN4_GGUF_HOST_EMBED=1 SGLANG_PASCAL_HOST_AR=1 NCCL_P2P_DISABLE=1 SGLANG_PASCAL_CUSTOM_AR=0 \
MALLOC_MMAP_THRESHOLD_=65536 MALLOC_TRIM_THRESHOLD_=131072 python -m sglang.launch_server \
  --model-path Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --load-format gguf --quantization gguf --dtype float16 --tp 2 --context-length 8192 --max-total-tokens 9216 \
  --chunked-prefill-size 1024 --max-running-requests 1 --max-mamba-cache-size 5 --cuda-graph-max-bs-decode 1 \
  --disable-prefill-cuda-graph --ple-offload-embedding --mem-fraction-static 0.98
```

- It needs about 25 GB of free RAM. On a PC with 32 GB, 2.5 GB stay free while it serves: close other programs, and give
  the server a memory limit of its own (`systemd-run --user --scope -p MemoryMax=26G`), so that running out stops only the server.
- Each layer has 32 places in VRAM for the RAM experts it used last. Fewer places take less RAM: a
  simulation gave 29 missing experts a token with 32 and 42 with 16, against 109 with 19 whole layers in RAM.
- Which experts are popular depends on the text, so record texts like the ones you will use (`PROMPTS` in
  `srt/pascal/expert_plan.py`).
- The hyper-connection weights (BF16 in the file) are kept as Q8_0, and the token table stays in RAM in the file's format.
- With `SGLANG_PASCAL_KV_HOST=1` its history goes to system RAM behind the same VRAM cache as Qwen4 35B's. Not run on the
  cards yet, see [below](#a-long-chats-history-in-system-ram).

Run on 2x P100 16GB, one of them on PCIe 3.0 x4 (one chat, plan from 8 short texts):

| Layout | Write | Read, about 3,740 tokens | First token, 155 tokens | Free RAM |
|---|---|---|---|---|
| Plan (above), commit 70dac465 | 32 tok/s; two texts not in the plan 32 and 35 | 368 tok/s | 1.5 to 1.6 s | 2.5 GB |
| 17 whole layers in RAM, 16 slots, commit de1e3e59 | 16 tok/s | 370 tok/s | 1.6 to 1.8 s | 4.3 GB |

Short questions: 4 of 5 right, and a fact in a 3,300-token prompt was found. The miss is a sum whose deciding digit is a
near tie (0.60 to 0.39), so it comes out right in some runs. GSM8K, first questions, with sgl-eval 0.1.3 (thinking off, temperature 0.7, top-p 0.8,
top-k 20, presence penalty 1.5, 512 tokens), before the plan existed: 28 of 32, the other four cut off at the token limit.
Not run: several chats at once, contexts above 8k, pictures.

### Inkling 2 Mini

unsloth's `Inkling-2-Mini-UD-Q8_K_XL.gguf` (22.9 GB; NVFP4 and BF16 inside, no Q8) on 2 cards, text only. It needs
`pip install tml-renderers`, which writes the chat prompts.

```bash
NCCL_P2P_DISABLE=1 SGLANG_PASCAL_CUSTOM_AR=0 SGLANG_PASCAL_HOST_AR=1 SGLANG_PASCAL_PREFILL_OVERLAP=1 \
  python -m sglang.launch_server --model-path Inkling-2-Mini-UD-Q8_K_XL.gguf \
  --load-format gguf --quantization gguf --dtype float16 --tp 2 --context-length 8192 --disable-prefill-cuda-graph --mem-fraction-static 0.90 \
  --max-running-requests 4 --cuda-graph-max-bs-decode 4 --chunked-prefill-size 2048 --prefill-decode-interval 16 \
  --max-mamba-cache-size 20 --hybrid-cache-checkpoints-level 3 --mamba-track-interval 2048
```

- The file's BF16 matrices are kept in FP16, its NVFP4 experts packed (rearranged for a cheaper
  decode, `pack_nvfp4`); residuals, mixes and norms run in FP32.
- The 12 core layers run three times, so a token makes 48 layer visits, each with its own KV and convolution state.
- Up to 8 chats at once write through merged kernels (`srt/pascal/inkling2_step.py`);
  `SGLANG_PASCAL_MERGED_STEPS=0` runs the separate operations.
- With `SGLANG_PASCAL_PREFILL_OVERLAP=1` the cards swap a prompt chunk's outputs through host memory on their copy
  engines instead of NCCL (`srt/pascal/host_exchange.py`), and a chunk of 1,024 rows or more is computed in two halves:
  one is worked on while the other crosses the link.
- `--chunked-prefill-size 1024` needs 460 MiB less a card but reads at about 780 tok/s.
- `--prefill-decode-interval 16` lets running chats write about 16 tokens between two chunks of another chat's prompt.
  Without it they wait until the whole prompt is read. Longest pause of one running chat while a prompt of 7,000 tokens
  is read: 2.2 to 2.6 s instead of 6.3 to 6.5 s; the new chat's first token comes 0.6 s later. One chat alone keeps
  its speed. Only 16 was tried.
- Raw `/generate` text can split a few strings (`" ===="`, `"_kwargs"`) differently from the original tokenizer,
  because the file's merges do. Chats do not.

Run on 2x P100 16GB (commit f561b90f for chunks of 2,048, without the interval, and 313d5c00 for 1,024; 256 tokens out):

| Prompt chunk | Write, 1 chat | Write, 4 chats total | Read, 3,689 tokens | Peak memory a card | Right answers |
|---|---|---|---|---|---|
| 2,048 (above) | 83 tok/s | 168 tok/s | 870 to 880 tok/s | 15,665 MiB | 5 of 5 |
| 1,024 | 84.6 tok/s | 167.7 tok/s | 774 to 783 tok/s | 15,221 MiB | 5 of 5 |

At commit 8b794490 the log-probabilities of a 13-token prompt were within 0.005 of a plain PyTorch calculation from the same file
(`test/manual/inkling2_gguf_reference.py`, about 8 minutes on the CPU). A fact in the long prompt was found in 3 of 3
runs. Not run: an accuracy benchmark, contexts above 8k, pictures, drafting.

## A long chat's history in system RAM

The keys and values of the chat being worked on do not have to fit in VRAM. HiCache (next section) is something else: it
parks the history of idle chats. The two do not work together.

| Model | How a layer reads its history | What goes to RAM | Turned on by | Run on the cards |
|---|---|---|---|---|
| Qwen4 35B | sparse, about 2,048 tokens | all keys and values, fp16, with a VRAM cache of the most used | itself, when `--context-length` does not fit in VRAM | yes |
| Mistral 5 Nano (NemoChonk) | sparse, 2,048 tokens | all keys and values, 8 bits, one copy for both cards | itself, when `--context-length` does not fit in VRAM | yes |
| Qwen3.8 Flash Next | sparse, 2,048 tokens | as Qwen4 35B | `SGLANG_PASCAL_KV_HOST=1` | **no** |
| Qwen3.8 27B, Ornith 1.5 35B and other Qwen3.5 types | every token, in every fourth layer | 8-bit keys and values that do not fit in VRAM | `SGLANG_PASCAL_KV_HOST=1` | **no** |
| Muse Glimmer 1.5 30B | every token, in 13 of 52 layers | the same | `SGLANG_PASCAL_KV_HOST=1` | **no** |

`SGLANG_PASCAL_KV_HOST=0` keeps everything in VRAM. `SGLANG_PASCAL_KV_HOST_RESERVE_GB` (1.5) is the RAM left free, except
with the Qwen4 kind, which takes `SGLANG_PASCAL_KV_HOST_GB`.
The rows marked "no" were checked with a CPU simulator of the kernels and unit tests only, except that Flash Next's
attention kernels also ran on both cards with random data (`pascal_kv_hot_test.py`); the model itself did not.

### Mistral 5 Nano with 1M tokens

```bash
SGLANG_PASCAL_HOST_EXPERTS="14,15,17,19,22,24,29,30,32,33" SGLANG_PASCAL_EXPERT_SLOTS=96 \
SGLANG_PASCAL_HX_STAGE=0 SGLANG_PASCAL_HOST_AR=1 NCCL_P2P_DISABLE=1 SGLANG_PASCAL_CUSTOM_AR=0 \
python -m sglang.launch_server --model-path NemoChonk-Nano-95B-A7B-IQ3_XXS.gguf \
  --load-format gguf --quantization gguf --dtype float16 --tp 2 --context-length 1048576 \
  --mem-fraction-static 0.97 --chunked-prefill-size 1024 --max-mamba-cache-size 10 --max-running-requests 1 \
  --cuda-graph-max-bs-decode 1 --prefill-decode-interval 16 --reasoning-parser mistral --hybrid-cache-checkpoints-level 3 --mamba-track-interval 2048
```

The log then says `Keys and values in system RAM: 1049600 tokens`. They take 4.25 GiB of RAM (4,352 bytes a token), and the
int8 index keys 1.02 GiB of VRAM a card. `SGLANG_PASCAL_KV_HOST_BITS=4` halves the RAM, with rows that are 9% off
instead of 0.5%.

One chat on two P100s (commit 550d4a1d) that grows from stage to stage, so that each one reads only what is new; three of the
six-digit codes hidden in its text are asked for each time (`test/manual/pascal_long_context_test.py`):

| Prompt | New tokens | First word | Reading | Writing | Codes found |
|---|---|---|---|---|---|
| 101,755 | 86,843 | 269 s | 323 tok/s | 47 tok/s | 3 of 3 |
| 240,239 | 138,543 | 495 s | 280 tok/s | 44 tok/s | 3 of 3 |
| 493,261 | 253,069 | 1,049 s | 241 tok/s | not measured (short answer) | 3 of 3 |
| 1,012,214 | 519,094 | 2,989 s | 174 tok/s | 32-40 tok/s (later questions) | **0 of 3** |

**At 1 million tokens the model runs, but its answers are not reliable.** Of nine more questions about the same text (eight
codes and one sum), it got 4 right with temperature 0. With the end of the text marked ("=== END OF THE TEXT ===", then "do
not continue it") and the maker's sampling (temperature 1.0, top_p 1.0, min_p 0.005) it got 6 right, and 2 with that sampling
alone. Many of the wrong replies carried on writing the text instead of answering. So mark where a long text ends. The same
kind of questions about the 493,261-token text got 8 of 9 right, marked or not; nothing in between was tested. Whether the
drop comes from the model, its 3-bit weights or this code is not known: both lengths use the same path through RAM. Follow-up questions start after 4 to 6 s.

At least 942 MiB of VRAM a card and 6.1 GB of RAM stayed free. Only one chat at a time was tried.

### Models that read their whole history

For Qwen3.5 types and Muse Glimmer there is no hot part to cache: every written token reads every earlier one. So the rows
are kept with 8 bits instead of 16, which nearly doubles the tokens that fit in VRAM, and only the slots that still do not fit
go to RAM. Muse Glimmer also needs a small `--swa-full-tokens-ratio`, or its sliding-window layers take the VRAM: they need
only about 2,048 tokens a chat plus the prompt chunks being read.

Estimates, not measurements, from the speeds in the table under
[Older model families](#older-model-families) and PCIe as the kernels read it on that PC (about 2.8 GB/s for the card on x4;
the other card has x8 and waits for it):

| Model | VRAM a card for 262,144 tokens, 8 bits | Writes now | With 10,000 tokens in RAM | With 32,000 | With 100,000 |
|---|---|---|---|---|---|
| Ornith 1.5 35B | 1.3 GiB | 129 tok/s | 37 tok/s | 14 tok/s | 5 tok/s |
| Qwen3.8 27B | 4.3 GiB | 32 tok/s | 11 tok/s | 4 tok/s | 1.5 tok/s |
| Muse Glimmer 1.5 30B | 0.9 GiB | 31 tok/s | 22 tok/s | 13 tok/s | 6 tok/s |

Prompts suffer much less, because a chunk of 1,024 tokens fetches those rows once: with 100,000 tokens in RAM that is 0.1 to
0.6 s a chunk. No speculative decoding, HiCache, PD disaggregation, data or pipeline parallelism, or captured
prompt graphs (`--disable-prefill-cuda-graph`).

## Chat history in RAM and on disk (HiCache)

HiCache keeps the KV of idle chats and shared prompts in RAM and, with a storage backend, on disk, so the cards need
room only for the chats that are being read or written. Add to the launch command:

```bash
export SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR=<folder> SGLANG_HICACHE_FILE_BACKEND_MAX_SIZE=20G
... --page-size 64 --max-total-tokens 10000 \
  --enable-hierarchical-cache --hicache-size 3 --hicache-write-policy write_through \
  --hicache-storage-backend file --hicache-storage-prefetch-policy wait_complete
```

- `--max-total-tokens` is the KV pool on the cards. It must hold at least one whole chat.
- `--hicache-size` is GB of RAM **a card**. HiCache leaves 10 GiB of RAM free and refuses to start if the pools do not
  fit. A memory limit on the server (`systemd-run -p MemoryMax=`) counts too.
- The disk limit is also per card. Write `20G`: `20GB` is not understood and turns the limit off.
- Use `--page-size 64`. Page size 1 writes one file a token and pool.
- KV rows must be a multiple of 128 bytes a card.

Gemma 4 26B A4B UD-Q4_K_XL on 2x P100 16GB (commit 7761af8d, fp16, `--tp 2`, the settings above, four chats of
4,458 to 7,181 tokens taking turns, three codes hidden in each, `test/manual/pascal_hicache_chats_test.py`):

| Visit | First token (mean) | Codes found |
|---|---|---|
| New | 9.8 s | 12 of 12 |
| Still on the cards | 0.28 s | 12 of 12 |
| Back from RAM | 0.34 s | 12 of 12 |
| From disk after a restart (files may have been in Linux's cache) | 0.75 s | 12 of 12 |

Replies from RAM and disk were the same, letter for letter, as with the history still on the cards. Writing takes
the same time with and without HiCache (53.6 tok/s with one chat, measured at page size 1). The four chats took
2.1 GB on disk, about 100 KB a token. Not tested: a full disk limit, other models.

Several chats at once (`--max-total-tokens 20000`, eight chats of 3,830 to 7,181 tokens, four sent at a time with
`--at-once 4`, one run each; all codes were found every time):

| Round | All eight took, d9337865 | First token (mean, slowest) | All eight took, b295a03f |
|---|---|---|---|
| New | 76 s | 21.4 s, 40.2 s | 80 s |
| Back, from RAM and disk | 8.2 s | 1.3 s, 3.8 s | 9.6 s |
| Back again | 8.2 s | 1.1 s, 3.5 s | 22 s |
| After a restart, from disk | 8.8 s | 1.4 s, 3.8 s | 19 s |

The older commit read one saved chat again from the start in each of the last two rounds. Some replies are worded
differently from the first round (2 to 4 of 8); the same load was not run without HiCache.

NemoChonk (Mistral 5 Nano) needs most of the RAM for itself, so lower the 10 GiB that HiCache leaves free. Add this to
its one-chat launch command (above), with the storage variables from the top of this section:

```bash
SGLANG_HICACHE_HOST_MEMORY_RESERVE_GB=4 ... --page-size 64 \
  --enable-hierarchical-cache --hicache-size 1 --hicache-write-policy write_through \
  --hicache-storage-backend file --hicache-storage-prefetch-policy wait_complete
```

A card holds 9,088 tokens and 10 states there; RAM then holds 31,680 tokens and 48 states more. On 2x P100 with 31 GB
of RAM (commit 506841df, IQ3_XXS, four chats of 2,514 to 3,743 tokens taking turns, 700 tokens written, one run):

| Visit | First token (mean, slowest) | Codes found |
|---|---|---|
| New | 10.0 s, 16.9 s | 12 of 12 |
| Still on the cards | 1.06 s, 2.57 s | 12 of 12 |
| Back from RAM | 0.58 s, 0.77 s | 12 of 12 |
| From disk after a restart (files may have been in Linux's cache) | 0.87 s, 0.98 s | 12 of 12 |

It wrote 65 tok/s, and at least 291 MiB of VRAM and 12 GB of RAM stayed free. The replies were worded differently from
the first ones, also those with the history still on the cards; the cause is not known. Not tested with this model:
longer chats, several at once, pictures.

## Neo kernels (optional, faster)

[Project Neo](https://github.com/JahadTK/Project-Neo) (MIT, (c) 2026 JahadTK) is a P100 engine with fast CUDA kernels
for GGUF weights. This branch can run them inside SGLang. They are not part of the Python install: you build one
library and point `SGLANG_PASCAL_NEO_LIB` at it. Without it the branch still works and uses its own kernels, which are
slower on one card: on IQ3_XXS, 69 against 92 tok/s for one chat and 598 against 863 tok/s reading a 60k document.

What the library takes over (`python/sglang/srt/pascal/neo.py`):

- routed IQ2 / IQ3 experts, and the whole MoE block of a writing step;
- dense Q4_K / Q5_K / Q6_K / IQ4_XS matrices whose input is a multiple of 2,048 wide.

On IQ3_S with 8 of 256 experts, the expert step takes 59 us for one row instead of 115, and 344 instead of 717 for 8;
a 1,024-token prompt chunk takes 8.5 ms instead of 24.6. Matrices it has no kernel for stay on the branch's kernels
(the server log says `Neo expert kernels: types X / Y stay on the JIT kernels`). Measured server speeds:
[BENCHMARKS.md](BENCHMARKS.md#neo-kernels-and-lookup-drafting-iq3_xxs-2026-12-19).

### Build

Needs git, CMake 3.24+, a CUDA 12.x toolkit (13 dropped sm_60) and g++-13. From the repository root:

```bash
python/sglang/srt/pascal/neo_ops/build.sh "$PWD/neo-build"
export SGLANG_PASCAL_NEO_LIB=$PWD/neo-build/libneo_ops.so
```

The script clones Project Neo into `neo-build/`, checks out commit `f57bd1f`, applies
`matvec-keep-parts.patch`, builds Neo's static libraries and links them with our C entry points (`neo_ops.cu`).
It takes about 3 minutes with 4 jobs. `NVCC`, `CXX_HOST`, `JOBS` and `NEO_REPO` (a local clone instead of GitHub)
override the defaults. Neo's licence is copied next to the library; keep it there if you pass the library on.

Do not build with `--use_fast_math` or flush-to-zero: the kernels read quantized weights as denormal floats.

### Use

Export `SGLANG_PASCAL_NEO_LIB` before `sglang.launch_server`; unset it to turn the library off. Weights are
rearranged in VRAM at load (same size). Only sm_60 (P100) has been built and tested. Settings:
[CONFIGS.md § One card with the Neo kernels](CONFIGS.md#one-card-with-the-neo-kernels-iq3_xxs).

## Measured (2026-12-08)

**Current numbers are in [BENCHMARKS.md](BENCHMARKS.md)** (2026-12-14, `d39750d8`): 1 and 2 cards, Q4_K_XL / Q5_K_S /
IQ3_S / IQ2_S, 1-8 streams, 8k to 1M context, plus PCIe traffic. The tables below are the history of how we got there.

4k-token shared prefix per agent, 3 turns, 128 new tokens, greedy; aggregate =
completion tokens / wall clock, prefills included
(`test/manual/pascal_multiagent_bench.py`):

| model | cards | decode/stream, 1 agent | aggregate, 8 / 16 agents | cache hit after turn 0 |
|---|---|---|---|---|
| Qwen4-35B-A3B Q4_K_XL | 2 | 30.9 tok/s (23.7 before the custom all-reduce and HC mix) | 71.6 / 84.8 tok/s (66.7 / 77.9 before) | 94-95% |
| Qwen4-35B-A3B Q4_K_XL + MTP (1 step) | 2 | 30-34 tok/s (40-50 on code) | 65.2 / 75.4 tok/s (8 running max) | 94-95% |

These multi-agent rows predate the kernels below and have not been re-run.
The 1-agent column there includes each turn's prefill.
| Qwen3.8-27B Q8_0 | 4 | 25.4 tok/s | 20.9 / 59.4 tok/s (8-agent run included its cold 4k prefills) | 94-95% |

Outputs checked against llama.cpp `llama-eval-callback` tensor sums layer by
layer (Qwen4) and greedy text.

Pure single-stream decode after the Pascal decode kernels (2026-12-08;
streaming, 256 greedy tokens, `ignore_eos`, prefill excluded):

| Qwen4-35B-A3B Q4_K_XL, 2 P100s | prose | code | 9.7k-token context |
|---|---|---|---|
| no drafting | 77.3 tok/s | 77.3 tok/s | |
| MTP, 1 step | 98.0 tok/s | 114.8 tok/s | 97.0 tok/s |

| Kernel (`srt/pascal/`, `kernels/jit/csrc/`) | Replaces | Effect |
|---|---|---|
| MoE gate_up+SiLU and down+weighted-sum, fp32 dequant (`moe_gguf.py`, `moe/gguf_moe_pascal.cuh`) | mmvq with q8_1 activations | 47 -> 52 tok/s |
| Q8_0R / fp16 mat-vec for <= 2 rows, warp softmax top-k router (`_q8r_cuda.py`, `_pascal_small.py`) | cuBLAS gemv, Triton router | -> 62 tok/s |
| Q8_0 hyper-connection mix weights (`hc_mix.py`) | fp16 mix weights | same speed, KV 93k -> 110k tokens |
| Q6_K K=2048 mat-vec over repacked rows (LM head) | mmvq | 1089 -> 433 us; -> 64.7 tok/s |
| Vocab-sharded greedy verify | logits all-gather over PCIe | MTP +1.5 tok/s |
| QSA indexer decode scores, honours `min_scored_len` | torch reference (~10 kernels a layer) | MTP 80 -> 90 tok/s |
| Split-K sparse-attention decode (`_pascal_small.sparse_decode`) | Triton chunk kernel, 1 CTA a row | MTP 90 -> 98 tok/s; 51 -> 97 at 9.7k context |

After the 2026-12-09 kernels below (same 2 cards, `--chunked-prefill-size 4096`;
16k cold read; chats = N concurrent 256-token greedy streams, short prompts,
aggregate tok/s with prefill included; two-needle test at 9k passes plain and MTP):

| | one chat prose / code | 16k read | 1 / 2 / 4 / 8 chats, prose | same, code |
|---|---|---|---|---|
| no drafting | 97.0 / 96.8 tok/s | 1146 tok/s | 93 / 148 / 183 / 241 | 92 / 146 / 180 / 238 |
| MTP, 1 step | 118.1 / 132.1 tok/s | 1099 tok/s | 113 / 146 / 189 / 236 | 124 / 156 / 204 / 249 |

| Kernel (2026-12-09) | Replaces | Effect (same-session A/B) | Off switch |
|---|---|---|---|
| Whole MoE block in one launch for <= 4 rows: router, routed GGUF experts, Q8_0 shared expert, 2 grid barriers (`moe_block.py`, `moe/gguf_moe_block_pascal.cuh`) | ~10 launches a layer | plain 77 -> 85, MTP code 106 -> 119 | `SGLANG_PASCAL_MOE_BLOCK=0` |
| One-launch GDN decode/verify step: conv1d, L2 norm, gates, delta rule, gated RMSNorm (`gdn_step.py`, `attention/gdn_pascal.cuh`) | 4 Triton kernels a layer | plain 77 -> 81, MTP prose 98 -> 103 | `SGLANG_PASCAL_GDN_STEP=0` |
| Q8_0R mat-vec pass count by batch; GDN qkvz+ba in one launch | 3.4-wave grids | MTP prose 97 -> 101 | `SGLANG_PASCAL_Q8R_TUNE=0`, `SGLANG_PASCAL_GROUPED_PROJ=0` |
| Q8_0R decode-once mat-vec for 3-8 rows (`q8r_bmv`) | `q8r_gemv` | 8 chats +3.7% | `SGLANG_PASCAL_Q8R_BATCH=0` |
| One-launch HC mix (norm + down + inject + grid barrier + up); all-reduce fused with the gated combine | 3 kernels + combine GEMV | ~0.3 ms a step | `SGLANG_PASCAL_HC_FUSED=0`, `SGLANG_PASCAL_AR_COMBINE=0` |
| Grouped-by-expert GGUF MoE prefill (`moe_gguf.py`) | per-expert dequant + cuBLAS loop | read 611 -> 878 tok/s | `SGLANG_PASCAL_MOE_PF=0` |
| CUDA QSA sparse-attention prefill (`sparse_prefill.py`); GDN chunk tiles; chunk 4096 | Triton chunk prefill (24 -> 5.5 ms a layer) | read 878 -> 1146 tok/s | `SGLANG_PASCAL_SPARSE_PREFILL=0` |
| fp16x2 (HFMA2) expert dot products in the MoE block: weights decoded once to half2 integers, shared by the rows, fp32 sums every 16 (rel err 2e-4 -> 1.7e-3) | fp32 dequant + FMA per row | MTP prose 118.3 -> 123.3, code 132.3 -> 139.8, plain 96.6 -> 98.4 | `SGLANG_PASCAL_MOE_BLOCK_H2=0` |
| fp16 tiles + HFMA2 in the grouped MoE prefill, now default | fp32 FMA tiles | read 1137 -> 1192 tok/s | `SGLANG_PASCAL_MOE_PF_F16=0` |
| Experts split across the cards (`--ep-size 1`): all MoE kernels take 256-wide expert halves (Q6_K down rows repacked to 224 B) | 128 whole experts a card (`--ep-size 2`) | plain 98.6 -> 102.5; MTP prose 124.4 -> 127.2, code 133.5 -> 131.7; MTP 4 / 8 chats (code) 205 -> 223 / 252 -> 266 | `--ep-size 2` |

Tried and dropped (measured): data-parallel attention (`--attn-dp-size 2`, plain
-25%, read -39%); batched MoE grouped by expert (2.5-3x slower: the kernel is
compute-bound per pick, chats share few experts); host-side gaps (GPU is >96%
busy with MTP; the remaining cost is ~1 us a graph node over ~1430 kernels a step).
More MTP draft steps: 2 steps 91 / 112 tok/s, 3 steps 84 / 104 (vs 118 / 132 at 1):
the second draft token is accepted ~25% of the time while the step grows 14 -> 21 ms.
Host PLE gather on rank 0 only (card 1's host reads take ~100 us vs 13): no change,
the read is off the critical path.
In-server each all-reduce costs ~16 us vs ~5 us standalone: mostly one card
waiting for the other.

GGUF formats: Q8_0, Q4_K, Q5_K, Q6_K and every IQ type (IQ1_S/M, IQ2_XXS/XS/S, IQ3_XXS/S,
IQ4_XS/NL) have CUDA decode kernels for experts (fused block, per-op decode, grouped prefill) and
for dense 1-4 row mat-vecs (`gguf_iq_lane.cuh`); legacy Q4_0/Q4_1/Q5_0/Q5_1, Q2_K and Q3_K decode
element by element (Triton). Tests: `tools/gguf_decode_test.py`, `tools/moe_iq_test.py`,
`tools/moe_block_synth_test.py`.

ISTA-DASLab Qwen4-35B-A3B GSQ-RCO builds (mixed IQ1-IQ3 experts, IQ4_XS / BF16 dense) on 2 P100s,
`--ep-size 1`, our IQ4_NL n-gram table as file 2:

| Build | plain decode | MTP prose / code | read | 4 chats (plain) | 8 chats (plain) |
|---|---|---|---|---|---|
| IQ3_S + their n-gram table (BF16 -> Q8_0) | 86.2 | 104.9 / 113.9 | 945 | 151 | 182 |
| IQ3_XXS | 77.7 | 95.9 / 108.7 | 975 | 122 | 184 |
| IQ2_S | 75.6 | 94.4 / 107.7 | 1048 | 120 | 178 |
| UD-Q4_K_XL (reference) | 102.5 | 127.9 / 132.4 | 1150 | | 254 |

The n-gram table they publish is BF16 (41 GB); converted to Q8_0 with `tools/gguf_table_bf16_to_q8.py` (21.7 GB, 0.5% row
error vs 7% for the IQ4_NL table of the UD build) keeps it in host RAM. Loading keeps host memory
flat: each MoE layer is stacked onto the GPU as soon as its experts are in, tensors >= 1 GiB stay
views of the file, and the pinned table is allocated at its exact size.

IQ experts use the per-op lane-8 kernels, not the fused MoE block: the block's lane-8 phases lose end
to end at every row count (IQ3_S plain 84 vs 79 tok/s), `SGLANG_PASCAL_MOE_BLOCK_L8_MAX_ROWS=n` turns
it back on for <= n rows. Ablating the block's gate / up phase (45-49 us a layer at one row): ~24 us
remain with no weight loads at all, grid lookups take ~9 us, the rest is the narrow 2-byte loads.
`SGLANG_PASCAL_IQ3S_REPACK=1` repacks IQ3_S experts to 112-byte super-blocks read with three wide
loads: prefill +6%, decode -2%, so it is off by default. (IQ3_XXS / IQ2_S rows above predate these
changes.)

Numbers at 2026-12-12 (superseded by [BENCHMARKS.md](BENCHMARKS.md); branch head 91a9942; 2 P100s at 150 W, TP2, fp16 KV in VRAM, 32k context,
chunk 4096; decode = total tok/s over N concurrent ~256-token greedy streams, one run a cell; prefill = 8k cold
prompt, best of 3). Plain decode is the mean of prose / code / edit prompts; MTP shows prose and code-and-edit.

| Build | 8k prefill | plain 1 / 2 / 4 / 8 | MTP prose 1 / 2 / 4 / 8 | MTP code+edit 1 / 2 / 4 / 8 | KV tokens plain / MTP |
|---|---|---|---|---|---|
| UD-Q4_K_XL | 1241 | 100 / 162 / 201 / 259 | 120 / 167 / 208 / 268 | 142 / 186 / 238 / 287 | 103k / 50k |
| Q5_K_S | 1212 | 93 / 158 / 195 / 250 | 119 / 155 / 201 / - | 137 / 180 / 230 / - | 48k / 52k |
| GSQ IQ3_S | 1070 | 86 / 134 / 164 / 201 | 101 / 134 / 166 / 162 | 115 / 151 / 189 / 176 | 523k / 428k |
| GSQ IQ3_XXS | 1101 | 85 / 135 / 163 / 203 | 103 / 133 / 168 / 159 | 119 / 154 / 192 / 181 | 568k / 468k |
| GSQ IQ2_S | 1168 | 84 / 136 / 161 / 202 | 104 / 134 / 165 / 151 | 120 / 151 / 186 / 172 | 667k / 559k |

Q5_K_S with MTP fits 4 streams only (`--max-running-requests 4`, 20 mamba slots). On the GSQ builds MTP loses
to plain at 8 streams.

Against the Strata/Scream engine (JahadTK/TK-P100 `qwen4-2x`, UD-Q4_K_XL) on this box, through that repo's own
clients (`bench/bench.py` and a 1/2/4-stream client; SGLang behind a small adapter that adds llama.cpp-style
`timings`). TK is its 12-04 release, measured 12-09; its 12-08 release only loads a Q8_0 or IQ4_NL n-gram table.

| tok/s | SGLang Q4_K_XL + MTP | TK-P100 (12-04 build) |
|---|---|---|
| fresh / code edits / doc edits | 124 / 135 / 136 | 125 / 253 / 275 |
| 38.8k read / writing after it | 1100 / 110 | 1660 / 119 |
| story 1 / 2 / 4 streams | 110 / 146 / 188 | 114 / 142 / 175 |
| code 1 / 2 / 4 streams | 128 / 171 / 220 | 129 / 161 / 197 |
| 2k / 8k read | 1196 / 1156 | 1193 / 1550 |

TK's edit lead is n-gram lookup drafting (up to 4 drafts, ~95% accepted on edits), which Qwen4's PLE blocks in
SGLang's NGRAM path; its long-read lead is prefill that holds up past 8k.

Pascal-specific findings baked into the code:

* `tl.dot` has no tensor cores on sm_60 and big tiles spill: the FLA
  `chunk_o` 128x64 tile spilled 15 KB/thread, reserving 1.7 GB of local
  memory at launch (CUDA OOM on 16 GB) and running 11x slower than 32x32.
  `chunk_delta_h` BV=16 is 3x faster than 32. Check new Triton kernels with
  `ptxas -arch=sm_60 -v`.
* The persistent fused hyper-connection mix kernel is 16x slower than the eager
  cuBLAS chain on Pascal (1.05 vs 0.07 ms, 81 calls per decode step); it is
  skipped below sm_70.
* Without `__dp4a`, int8 -> float through `__byte_perm` into a float's
  mantissa (no I2F, quarter rate on sm_60) is what makes the dequant kernels
  bandwidth-bound; at batch 1 most remaining kernels are latency-bound
  (~10-15 us each in-server whatever the bytes).
* Qwen4's GDN output gate is sigmoid, not SiLU (`output_gate_type`).

## Known gaps

* Batched decode: GGUF MoE expert and LM-head mat-vecs scale linearly with
  batch (integer dot emulation); a dequantize-to-shared + FMA kernel would
  amortize it. llama.cpp on the same 2 cards: 52.7 tok/s single stream,
  150.6 tok/s at 8 streams.
* Decode step at 1 agent is 29 ms (was 41): 83 all-reduces now ~15 us each. MoE expert
  time is equal on both ranks (EP split is balanced); the rest is many small kernels
  (~2000 per step: Q8_0R gemv 3.8 ms, MoE 3.8, HC mix 2.4, HC combine 1.0).
* Cold 16k prefill (Qwen4, 2 cards): 1040 tok/s at --chunked-prefill-size 1024, 1145 at 4096 (same KV, 109.7k tokens); 8192 OOMs in activations at --mem-fraction-static 0.90.
* MTP accepts 80-100% of drafts (accept length 1.75-2.0 of 2), but at 8
  streams verify costs nearly two decode steps (MoE weight reads per token), so
  drafting only pays at low concurrency.

## Earlier tiny-model checks (2026-12-07)

All with a GPU shared with another server (~0.4 GB free), so only tiny models:

* Triton PTX rewrite: eviction-hinted copy exact; contended `atomic_add`
  (acq_rel + relaxed), i32/f32 `atomic_max`, `xchg`, `cas` correct
  (`test/manual/pascal_triton_ptx_test.py`).
* Shim ops vs fp32 torch, fp16 + bf16, hidden up to 8192, strided rows: worst
  rel. err 5.8e-3 (`test/manual/pascal_sgl_kernel_shim_test.py`).
* Engine vs HF transformers fp32 CPU, random-weight Qwen3 (4 layers, GQA):
  teacher-forced top-1 34/35, greedy 120/120 identical, eager and with CUDA
  graphs; TP2 over NCCL 34/35, 119/120 (`test/manual/pascal_engine_tiny_test.py`).
* HTTP server with default flags: chat, top-p/top-k/min-p, streaming.
* RadixAttention with 8 simultaneous agents x 3 turns on a shared ~2k prefix:
  62% of prompt tokens reused on the first (simultaneous) turn, 96% after
  (`test/manual/pascal_multiagent_bench.py`).
