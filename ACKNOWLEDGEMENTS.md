# Acknowledgements

This repository is **SGLang ported to NVIDIA Pascal (Tesla P100, sm_60)**, tuned for
GGUF models on two P100 16 GB cards, Qwen4-35B-A3B first. It is a fork, not a new engine: almost all of
the serving stack is upstream SGLang. What is ours, what came from where, and which ideas
we borrowed are listed below. Results and the run recipe are in
[docs/pascal/README.md](docs/pascal/README.md).

## Base

| Component | What it is here | License |
|---|---|---|
| [SGLang](https://github.com/sgl-project/sglang) (sgl-project) | The whole engine: server, scheduler, RadixAttention prefix cache, speculative decoding (EAGLE/NEXTN), GGUF loader, model code. Forked at upstream commit `ed38c9b`; the `p100` branch is upstream's history plus the port's commits on top. | Apache-2.0, [LICENSE](LICENSE) |

Everything under `python/sglang/srt/pascal/`, the `*_pascal*` kernels under
`python/sglang/kernels/jit/csrc/`, `test/manual/pascal_*`, `tools/`, `docs/pascal/` and the
Pascal-gated changes elsewhere are this port's own work (same Apache-2.0 license). Each
change is gated on `sglang.srt.pascal.is_pascal()`, and the new kernels have
`SGLANG_PASCAL_*=0` off switches. The exceptions, which contain code from other projects, are
listed next.

## Ported code

The files with another project's code carry its licence text.

- **[Project Neo](https://github.com/JahadTK/Project-Neo)** (MIT, (c) 2026 JahadTK):
  - the expert window kernels (`kernels/jit/csrc/moe/gguf_moe_window_neo.cuh`);
  - the mat-vec for 3 to 8 inputs (`q8r_win` in `srt/pascal/sgl_kernel_shim/_q8r_cuda.py`);
  - the prompt attention over selected keys (`spc_kernel` in `srt/pascal/sparse_prefill.py`, from
    `k_qsa_attend_c`);
  - the optional [Neo kernel library](docs/pascal/README.md#neo-kernels-optional-faster): Neo's own
    kernels, cloned and built by `srt/pascal/neo_ops/build.sh` and called through `neo_ops.cu` and
    `neo.py`. Its licence is in `srt/pascal/neo_ops/LICENSE.Neo`.

  The Gated DeltaNet prompt recurrence (`kernels/jit/csrc/attention/gdn_prefill_pascal.cuh`) follows
  Neo's `k_gdn_delta2`.
- **[404 Engine](https://github.com/junkgpulab/404-engine)** (junkgpulab, MIT, (c) 2026 Niko1221 and
  the Strata contributors, (c) 2026 Megla123), read at commit `373bc238`:
  - the streamed expert kernel (`k_moe_z`, in `kernels/jit/csrc/moe/gguf_moe_stream_pascal.cuh`);
  - the joined hyper-connection step (`k_w_mix5`, in `kernels/jit/csrc/gemm/hc_step_pascal.cuh`);
  - what those two kernels share (`kernels/jit/csrc/pascal_flow.cuh`);
  - the rule that weighs the chance of a draft against the price of its row
    (`srt/speculative/lookup_drafter.py`; the idea, not the code).
- **[Scream-P100](https://github.com/Megla123/Scream-P100)** (MIT, (c) 2026 Niko1221 and the
  Strata contributors, (c) 2026 Megla123): the fp16 prompt tiles of `engine-ds4`, in
  `kernels/jit/csrc/gemm/q8_gemm_half.cuh` and `kernels/jit/csrc/moe/gguf_moe_pf_half.cuh`.

The way the cards exchange data and overlap a prompt's work (`pascal_host_ar.cuh`,
`host_exchange.py`, `prefill_overlap.py`) follows Project Neo and Scream-P100; that code is new.

## Components used at run time

- [PyTorch](https://pytorch.org) 2.14 (cu126 wheels, which still ship sm_60), with cuBLAS for
  fp16 GEMMs and NCCL for collectives. `torch.utils.cpp_extension` builds the inline CUDA
  kernels.
- [Triton](https://github.com/triton-lang/triton). Its PTX is rewritten for sm_60 by
  `srt/pascal/triton_ptx.py`.
- [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) (Songlin Yang,
  Yu Zhang et al., MIT). Upstream SGLang vendors its Gated DeltaNet chunk kernels
  (`kernels/ops/attention/fla/`). This port retunes their tile sizes for sm_60, and lever 8
  replaces the decode and verify step with a CUDA kernel.
- `tml-renderers`, which writes Inkling 2 Mini's chat prompts.
- NVIDIA CUDA 12.9 toolkit (`nvcc`, Nsight Systems for profiling). CUDA 13 dropped sm_60.
- Disabled on Pascal, because they need sm_75 or newer: FlashInfer, the `sgl-kernel` AOT
  wheel (replaced by an import-alias shim), DeepGEMM/DeepEP, FA3, FlashMLA, CUTLASS DSL and
  the Inductor backend of `torch.compile`.

## llama.cpp / ggml (MIT, the ggml authors)

- **GGUF:** the file format and the block layouts of the Q4_K, Q5_K, Q6_K, Q8_0 and IQ4_NL
  quants (as in `ggml-common.h` and gguf-py) follow llama.cpp. Our dequant and mat-vec kernels
  read those layouts but are our own code. The GGUF mmvq path inherited from upstream SGLang
  descends from llama.cpp's `vecdotq.cuh`; we added an sm_60 `__dp4a` fallback.
- **Model math:** Qwen4 (`qwen4exp`) follows llama.cpp's `src/models/qwen4exp.cpp`. That
  includes the GGUF tensor naming, the sigmoid GDN output gate and the per-stream `nextn.hnorm`
  of the MTP layer.
- **Other models:** the GGUF loaders for NemoChonk, Inkling 2 and the `mmproj` vision files, and
  the Q2_0 block layout, follow llama.cpp's converter and formats.
- **Validation:** checked layer by layer against `llama-eval-callback` tensor sums.
- **Baseline:** llama.cpp on the same two cards (52.7 tok/s for one stream) is the comparison
  in our results.

## Inspiration and design references

Apart from the ported code listed above, none of the code below was copied. We read it, compared numbers against it, and in places
followed its design.

- **[Scream-P100](https://github.com/Megla123/Scream-P100)** (Megla123, MIT), especially its
  from-scratch `engine-q4e` for Qwen4-35B-A3B on two P100s. It was our performance target
  (writing 155.7 tok/s, reading 1,889 tok/s, 4 chats 220-285 tok/s) and our main design
  reference:
  - The CUDA QSA sparse-attention prefill (`srt/pascal/sparse_prefill.py`) follows the
    per-token tile layout of q4e's `k_pf_qsa`. It is our own code, and the commit says so.
  - Its "both cards on every layer" split (half of every expert, half the GDN heads, one KV
    head per card, two partial-sum exchanges per layer) confirmed our TP2+EP2 layout. We
    measured data-parallel attention as the alternative, and it was 25% slower.
  - Ideas noted but not yet adopted: splitting experts by TP instead of EP, to remove the EP
    load imbalance.
  - Tried and dropped, after measuring: a one-warp-per-row persistent-grid mat-vec in its
    style, and an all-reduce with self-tagged 8-byte words. Both were slower here.

  Scream-P100 itself builds on Strata (Niko1221) and sFNX (John Fink). Its NOTICE.md lists its
  own sources.
- **[TK-P100](https://github.com/JahadTK/TK-P100)** (JahadTK, MIT, a fork of Scream-P100),
  branch `qwen4-2x`. We used its 1-4 card measurements on this hardware to check how far the
  layout scales: 2 cards peak, and 3-4 are slower over the x4 host links.
- **Hardware tricks** that came from earlier P100 work in this lab and in the projects above:
  - int8 to float through `__byte_perm` into a float's mantissa, which avoids the quarter-rate
    I2F instruction (sm_60 has no `__dp4a`);
  - fp32 accumulation instead of tensor cores, which Pascal lacks;
  - keeping every kernel's grid at two or more waves of 56 SMs.

## Models (not included)

- Qwen4-35B-A3B, Qwen3.8 27B and Qwen3.8 Flash Next (Qwen team), Ornith 1.5 35B, Muse Glimmer 1.5 30B,
  GPT-OSS 20B, Gemma 4, Inkling 2 Mini and NemoChonk Nano 95B (Mistral 5 Nano). Each licence is its
  authors'.
- GGUF quantizations: Unsloth's UD files and ISTA-DASLab's GSQ-RCO files, among others. Their
  licences are theirs.

No model weights are in this repository.

## Tooling

Most of the port and the 2026-12-09 kernel round were written with
[Claude Code](https://claude.com/claude-code). That round ran ten parallel agents, one per
optimization idea. Each wrote a measured, same-session before/after report, and only the
changes that measured faster were merged. Commits carry a `Co-Authored-By: Claude` trailer.
