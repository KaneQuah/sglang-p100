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
| FlashInfer, HiCache device kernels, custom all-reduce | platform capabilities off on Pascal: triton attention, pytorch sampling, NCCL all-reduce | `srt/platforms/cuda.py`, shim |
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

## Verified on 4x Tesla P100-PCIE-16GB (2026-12-07)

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

## Not yet verified

* Any real model (needs free GPUs): Qwen3-8B fp16 TP1/2/4 accuracy + throughput,
  Qwen3.8-27B (hybrid GDN) — the engine starts for a tiny hybrid replica, but
  its forward could not be run in the memory left beside the other server.
* TP4, CUDA graphs with TP, long context, fp16 overflow on Qwen-scale activations.
* Quantized weights (GPTQ/AWQ via Triton W4A16, GGUF dp4a kernels) — placeholders today.
