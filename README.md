# SGLang for Pascal (Tesla P100, sm_60)

> **This is a fork of [SGLang](https://github.com/sgl-project/sglang)** that runs on NVIDIA Pascal GPUs, which upstream does not support (it needs sm_75 or newer).
> Qwen4-35B-A3B UD-Q4_K_XL GGUF on two Tesla P100 16 GB cards, one chat: **115 tok/s** writing (**189** with drafting) and **1,435 tok/s** reading a 4k prompt. Eight chats write **317 tok/s** in total. [Results for ten models](#benchmarks-on-two-p100s) are below.
> Run recipe, measurements and the Pascal kernels are in **[docs/pascal/README.md](docs/pascal/README.md)**. Sources, components and inspiration (SGLang, llama.cpp/ggml, flash-linear-attention, Project Neo, 404 Engine, Scream-P100, TK-P100) are in **[ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md)**.
> Everything below this box is upstream SGLang's README.

## Benchmarks on two P100s

Measured on 2026-12-30 at commit `c852047d`, over the OpenAI chat endpoint with streaming, temperature 0 and thinking off where the model allows it. Prompts were slices of real documentation that the cache had not seen. Prompt reading is prompt tokens divided by time to first token. Lengths up to 4k are means of two or three runs, longer ones single runs. Each model also answered a few check questions; they are a smoke test, not an accuracy benchmark.

| Part | Setup |
|---|---|
| GPUs | 2x Tesla P100 PCIe 16 GB, ECC on, 175 W limit each |
| PCIe | GPU 0 on 3.0 x8 to the CPU, GPU 1 on 3.0 x4 through the chipset; no NVLink |
| CPU | AMD Ryzen 5 3400G (4 cores, 8 threads) |
| RAM | 32 GB at 3200 MHz |
| Board | Consumer AM4 (Gigabyte B550M DS3H AC) |
| Software | Ubuntu 24.04, NVIDIA driver 580, PyTorch 2.14 with CUDA 12.6 |

Mixed load, in short:

- With the default settings, writing almost stops while long prompts are being read.
- `--prefill-decode-interval` (writing steps between prompt chunks) is the setting that helps. Try 16 to 32.
- A 1024 chunk size usually shortens the pauses further, at the cost of reading speed.
- `--enable-mixed-chunk` added nothing over the interval setting.

### Qwen4 35B A3B

![Qwen4 35B A3B: reading, writing, first token, batched and mixed-load speeds on two P100s](docs/pascal/benchmarks/2026-12-30/qwen4-35b.png)

### Qwen3.8 Flash Next

![Qwen3.8 Flash Next: reading, writing, first token, batched and mixed-load speeds on two P100s](docs/pascal/benchmarks/2026-12-30/qwen38-flash-next.png)

### Qwen3.8 27B

![Qwen3.8 27B: reading, writing, first token, batched and mixed-load speeds on two P100s](docs/pascal/benchmarks/2026-12-30/qwen38-27b.png)

### Ornith 1.5 35B

![Ornith 1.5 35B: reading, writing, first token, batched and mixed-load speeds on two P100s](docs/pascal/benchmarks/2026-12-30/ornith-35b.png)

### Muse Glimmer 1.5 30B

![Muse Glimmer 1.5 30B: reading, writing, first token, batched and mixed-load speeds on two P100s](docs/pascal/benchmarks/2026-12-30/muse-glimmer-30b.png)

### GPT-OSS 20B

![GPT-OSS 20B: reading, writing, first token, batched and mixed-load speeds on two P100s](docs/pascal/benchmarks/2026-12-30/gpt-oss-20b.png)

### Gemma 4 26B A4B

![Gemma 4 26B A4B: reading, writing, first token, batched and mixed-load speeds on two P100s](docs/pascal/benchmarks/2026-12-30/gemma4-26b.png)

### Gemma 4 E4B

![Gemma 4 E4B: reading, writing, first token, batched and mixed-load speeds on two P100s](docs/pascal/benchmarks/2026-12-30/gemma4-e4b.png)

### Inkling 2 Mini

![Inkling 2 Mini: reading, writing, first token, batched and mixed-load speeds on two P100s](docs/pascal/benchmarks/2026-12-30/inkling2-mini.png)

### Mistral 5 Nano 95B

![Mistral 5 Nano 95B: reading, writing, first token, batched and mixed-load speeds on two P100s](docs/pascal/benchmarks/2026-12-30/mistral5-nano-95b.png)

Launch settings are in [docs/pascal/README.md](docs/pascal/README.md). The graphics are drawn from [data.py](docs/pascal/benchmarks/2026-12-30/data.py) by [plot.py](docs/pascal/benchmarks/2026-12-30/plot.py).

# SGLang: Fast inference for LLMs and multimodal models

<p align="center" id="sglangtop">
<img src="https://raw.githubusercontent.com/sgl-project/sglang/main/assets/logo.png" alt="SGLang" width="400">
</p>

<p align="center">
  <a href="https://pypi.org/project/sglang/"><img src="https://img.shields.io/pypi/v/sglang?style=flat&amp;label=PyPI&amp;labelColor=555555&amp;color=orange" alt="PyPI version"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-green?style=flat&amp;labelColor=555555" alt="License: Apache 2.0"></a>
  <a href="https://pypistats.org/packages/sglang"><img src="https://img.shields.io/pypi/dm/sglang?style=flat&amp;label=Downloads&amp;labelColor=555555&amp;color=blue" alt="PyPI downloads per month"></a>
</p>

<p align="center">
  <a href="https://docs.sglang.io/">Docs</a> |
  <a href="https://cookbook.sglang.io/">Cookbook</a> |
  <a href="https://www.sglang.io/">Website</a> |
  <a href="https://lmsys.org/blog/">Blog</a> |
  <a href="https://slack.sglang.io/">Slack</a>
</p>

SGLang is an open-source inference framework for large language, vision-language, and diffusion models, optimized for agentic workloads, large-scale serving, and RL rollouts. [SGLang Diffusion](https://docs.sglang.io/docs/sglang-diffusion) is its built-in engine for image, video, audio, and action generation, included in this repository and the `sglang` Python package.

👋 Get started below, or meet the community at [SGLang Events](https://www.sglang.io/events), including meetups, developer meetings, workshops, and office hours.

> **[SGLang Summit 2026: Meet the builders of open AI](https://www.sglang.io/summit)**<br>
> **Our flagship annual gathering · November 12–13 · San Francisco**
>
> Go deep on inference, training, and AI hardware through technical talks, live demos, and hands-on workshops. Bring your deployment challenges and meet the engineers and researchers building the stack.

## Get Started

Pull the Docker image, which includes SGLang and its dependencies:

```bash
docker pull lmsysorg/sglang:latest
```

Alternatively, install SGLang in an activated Python environment with uv:

```bash
uv pip install --prerelease=allow sglang
```

This takes PyTorch's CUDA 13.2 build from PyPI, while SGLang is built and tested with CUDA 13.4. See the [install guide](https://docs.sglang.io/docs/get-started/install#method-1-with-pip-or-uv) for the command that installs the tested build.

Next, launch your model:

- [Quickstart](https://docs.sglang.io/docs/get-started/quickstart): Run your first model and send a request.
- [Cookbook](https://cookbook.sglang.io/): Choose your model and hardware to get a ready-to-run launch command.

## Supported Hardware

SGLang supports a wide range of GPUs, TPUs, NPUs, CPUs, and Apple Silicon platforms.

| Platform | Representative hardware |
| --- | --- |
| [NVIDIA](https://docs.sglang.io/docs/hardware-platforms/nvidia-gpus) | B200/B300/GB200/GB300; H100/H200/H800/H20; A100; RTX 30/40/50 series, RTX 6000 Ada / PRO 6000; DGX Spark, Jetson Orin |
| [AMD](https://docs.sglang.io/docs/hardware-platforms/amd_gpu) | Instinct MI300X, MI325X, MI350X, MI355X |
| [Google TPU](https://docs.sglang.io/docs/hardware-platforms/tpu) | v6e, v7; [SGLang-TorchTPU](https://github.com/sgl-project/sglang-torchtpu) / [SGL-JAX](https://github.com/sgl-project/sglang-jax) |
| Intel ([GPU](https://docs.sglang.io/docs/hardware-platforms/xpu) / [CPU](https://docs.sglang.io/docs/hardware-platforms/cpu_server)) | Arc / Arc Pro B-Series GPUs, Xeon CPUs |
| [Apple Silicon](https://docs.sglang.io/docs/hardware-platforms/apple_metal) | Macs via Metal / MLX |
| [Huawei Ascend](https://docs.sglang.io/docs/hardware-platforms/ascend-npus/getting-started/installation) | A2, A3, 950PR/DT NPUs |
| [Moore Threads](https://docs.sglang.io/docs/hardware-platforms/mthreads_gpu) | MTT S5000 GPUs |

Integrations in progress: AWS Trainium, [Alibaba T-Head PPU](https://github.com/sgl-project/sglang/issues/37519), [Cambricon MLU](https://github.com/sgl-project/sglang/pull/26898), Qualcomm QAIC, MetaX, Hygon HCU/DCU, Iluvatar CoreX, and more.

SGLang-TorchTPU brings the SGLang serving engine to Google TPUs through PyTorch, torch_tpu, and Pallas kernels. It supports LLM and vision-language serving on TPU7x (Ironwood), including tensor and expert parallelism across hosts. SGL-JAX provides the JAX-based TPU serving path.

See the [Cookbook](https://cookbook.sglang.io/) and platform guides for model compatibility and setup.

## SGL Ecosystem

| Area | Projects | Purpose |
| --- | --- | --- |
| Diffusion | [SGLang Diffusion](https://docs.sglang.io/docs/sglang-diffusion/installation) | Built into SGLang for image, video, audio, and action generation. |
| Audio | [SGLang Omni](https://github.com/sgl-project/sglang-omni) | Audio model serving for text-to-speech (TTS) and automatic speech recognition (ASR). |
| Speculative Decoding | [SpecForge](https://github.com/sgl-project/SpecForge) | Train draft models for speculative decoding and deploy them with SGLang. |
| RL and Post-Training | [Miles](https://github.com/radixark/miles), [slime](https://github.com/THUDM/slime), [AReaL](https://github.com/inclusionAI/AReaL), [Tunix](https://github.com/google/tunix), [verl](https://github.com/volcengine/verl) | Training frameworks that integrate SGLang for rollout generation. |
| Deployment and Orchestration | [RBG](https://github.com/sgl-project/rbg), [llm-d](https://llm-d.ai/docs/dev/operations/disaggregation/sglang), [Ray Serve](https://docs.ray.io/en/latest/serve/llm/user-guides/sglang.html), [NVIDIA Dynamo](https://docs.nvidia.com/dynamo/backends/sg-lang/reference-guide) | Deploy and scale SGLang inference services with routing, load balancing, and cluster orchestration. |
| Education | [Mini-SGLang](https://github.com/sgl-project/mini-sglang), [zero-to-sglang](https://github.com/datawhalechina/zero-to-sglang), [DeepLearning.AI course](https://www.deeplearning.ai/short-courses/efficient-inference-with-sglang-text-and-image-generation/) | Learn inference engine design and efficient text and image generation through code and hands-on courses. |

## Development and Contributing

Contributions are welcome, from bug fixes and documentation to model support and performance improvements.

### Development setup

Start from the `lmsysorg/sglang:dev` Docker image, which provides development tools and most dependencies. Clone or mount your SGLang checkout inside the container, then install it in editable mode from the repository root so tests use your local Python changes:

```bash
pip install -e "python"
```

In an activated virtual environment, you can use `uv pip install --prerelease=allow -e "python"` instead. See the [development guide](https://docs.sglang.io/docs/developer_guide/development_guide_using_docker) for container setup and testing.

### Contribute

1. Fork the repository and create a branch for your changes. For larger changes, discuss your proposal in a [GitHub issue](https://github.com/sgl-project/sglang/issues) or on [Slack](https://slack.sglang.io/).
2. Make your changes, run the relevant tests, and add regression coverage for fixes or new behavior. Run `pre-commit run --all-files` before submitting.
3. Open a pull request describing the change and how you tested it. Include benchmarks or accuracy evaluations when relevant.

See the [contributor guide](https://docs.sglang.io/docs/developer_guide/contribution_guide) for formatting, testing, and pull request instructions. Documentation contributors can start with the [docs guide](docs/README.md).

## Community and Sponsorship

SGLang is hosted by [LMSYS](https://lmsys.org/about/), a non-profit open-source organization.

- **Community discussions:** Join [Slack](https://slack.sglang.io/) for technical questions and development discussions.
- **Events:** Find meetups, workshops, and office hours on [SGLang Events](https://www.sglang.io/events).
- **Updates:** Follow [X](https://x.com/lmsysorg) and [LinkedIn](https://www.linkedin.com/company/sgl-project/) for project updates, and the [LMSYS Blog](https://lmsys.org/blog/) for release announcements and technical articles.
- **Project resources:** Explore the [documentation](https://docs.sglang.io/), [Cookbook](https://cookbook.sglang.io/), [roadmap](https://roadmap.sglang.io/), [release notes](https://github.com/sgl-project/sglang/releases), [issue tracker](https://github.com/sgl-project/sglang/issues), and [contributor guide](https://docs.sglang.io/docs/developer_guide/contribution_guide).
- **Contact Us:** For enterprise adoption and deployment, technical consulting, sponsorship, or partnership inquiries, please contact [sglang@lmsys.org](mailto:sglang@lmsys.org).
- **Contributor sponsorship:** Long-term active SGLang contributors are eligible for coding agent sponsorship, including Cursor, Claude Code, or OpenAI Codex. To apply, email [sglang@lmsys.org](mailto:sglang@lmsys.org) with links to your key commits or pull requests.

## Trusted by Industry and Research

SGLang serves production workloads across AI labs, cloud platforms, enterprises, and universities.

<img src="assets/adoption.png" alt="Organizations adopting SGLang" width="800">

## Acknowledgment
We learned the design and reused code from the following projects: [Guidance](https://github.com/guidance-ai/guidance), [vLLM](https://github.com/vllm-project/vllm), [LightLLM](https://github.com/ModelTC/lightllm), [FlashInfer](https://github.com/flashinfer-ai/flashinfer), [Outlines](https://github.com/outlines-dev/outlines), and [LMQL](https://github.com/eth-sri/lmql).
