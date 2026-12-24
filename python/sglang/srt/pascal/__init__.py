"""Pascal (sm_60 / sm_61, e.g. Tesla P100 / P40) and Turing (sm_75, Tesla T10) support for SGLang.

Upstream SGLang targets sm_75+. On Pascal the AOT ``sgl_kernel`` wheel,
FlashInfer and CUDA 13 are unavailable, Triton needs a PTX rewrite and torch
Inductor refuses to compile. :func:`install` (called from ``sglang/__init__``)
fixes the process up before any engine module is imported:

* :mod:`.triton_ptx` - lowers sm_70-only PTX that Triton emits.
* :mod:`.sgl_kernel_shim` - an ``sgl_kernel`` stand-in with Triton / torch
  implementations of the ops on the serving hot path.
* ``torch.compile`` becomes a pass-through (eager), unless
  ``SGLANG_PASCAL_TORCH_COMPILE=1``.

Detection uses NVML so the parent process never initialises CUDA.
``SGLANG_PASCAL=1`` / ``=0`` forces it on / off.
"""

from __future__ import annotations

import functools
import logging
import os

logger = logging.getLogger(__name__)

_installed = False


@functools.lru_cache(maxsize=1)
def min_visible_compute_capability() -> tuple[int, int] | None:
    """Lowest compute capability among visible NVIDIA GPUs, via NVML."""
    try:
        import pynvml
    except ImportError:
        return None
    try:
        pynvml.nvmlInit()
    except Exception:
        return None
    try:
        count = pynvml.nvmlDeviceGetCount()
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible is not None and visible.strip() != "":
            indices = []
            for tok in visible.split(","):
                tok = tok.strip()
                if tok.isdigit() and int(tok) < count:
                    indices.append(int(tok))
            # UUID-style lists: fall back to all devices.
            if not indices:
                indices = list(range(count))
        elif visible is not None:
            return None  # CUDA_VISIBLE_DEVICES="" -> no GPU
        else:
            indices = list(range(count))
        all_caps = [
            pynvml.nvmlDeviceGetCudaComputeCapability(pynvml.nvmlDeviceGetHandleByIndex(i))
            for i in range(count)
        ]
        # NVML numbers devices in PCI order; CUDA_VISIBLE_DEVICES indices follow
        # CUDA_DEVICE_ORDER (FASTEST_FIRST by default). On a mixed box they can
        # name different cards, so only trust the indices in PCI order and
        # otherwise decide over every device (Pascal mode on a newer GPU only
        # costs speed, never correctness).
        if len(set(all_caps)) > 1 and os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
            indices = list(range(count))
        caps = [all_caps[i] for i in indices]
        return min(caps) if caps else None
    except Exception:
        return None
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


@functools.lru_cache(maxsize=1)
def is_pascal() -> bool:
    forced = os.environ.get("SGLANG_PASCAL")
    if forced is not None and forced != "":
        return forced.lower() in ("1", "true", "yes", "on")
    cap = min_visible_compute_capability()
    # sm_7x (Tesla T10 = sm_75) runs the same port: there is no sgl_kernel wheel in this
    # setup and the GGUF paths are the port's own. :func:`has_tensor_cores` picks the kernels
    # that differ.
    return cap is not None and cap < (8, 0)


@functools.lru_cache(maxsize=1)
def has_tensor_cores() -> bool:
    """Every visible card is sm_75 or newer (mma / ldmatrix). SGLANG_PASCAL_TENSOR_CORES=0 turns it off."""
    if os.environ.get("SGLANG_PASCAL_TENSOR_CORES", "1") == "0":
        return False
    cap = min_visible_compute_capability()
    return cap is not None and cap >= (7, 5)


@functools.lru_cache(maxsize=1)
def flashinfer_runs() -> bool:
    """FlashInfer builds its kernels for sm_75 (Tesla T10) but not for sm_60/61.
    SGLANG_PASCAL_FLASHINFER=0 turns it off in the port."""
    return not is_pascal() or (
        has_tensor_cores() and os.environ.get("SGLANG_PASCAL_FLASHINFER", "1") != "0"
    )


def port_kernels_serve(hf_config) -> bool:
    """Qwen4 and Qwen3.8-Flash-Next keep Triton attention and PyTorch sampling as their defaults
    in the port: their prompts and decode steps run on its own kernels, and the VRAM settings in
    docs/pascal were measured that way."""
    if not is_pascal():
        return False
    text = getattr(hf_config, "text_config", None) or hf_config
    return str(getattr(text, "model_type", "")).startswith("qwen4_exp")


def _install_torch_compile_passthrough() -> None:
    if os.environ.get("SGLANG_PASCAL_TORCH_COMPILE", "0") == "1":
        return
    import torch

    if getattr(torch.compile, "_sglang_pascal", False):
        return

    def compile_passthrough(model=None, **kwargs):
        # torch.compile(fn) / @torch.compile / @torch.compile(**opts)
        if model is None:
            return lambda fn: fn
        return model

    compile_passthrough._sglang_pascal = True
    compile_passthrough._original = torch.compile
    torch.compile = compile_passthrough


def _cuda_major(home: str) -> int | None:
    import json
    import re

    try:
        with open(os.path.join(home, "version.json")) as f:
            return int(json.load(f)["cuda"]["version"].split(".")[0])
    except Exception:
        pass
    try:
        with open(os.path.join(home, "version.txt")) as f:
            m = re.search(r"(\d+)\.\d+", f.read())
            return int(m.group(1)) if m else None
    except Exception:
        return None


def _fix_jit_toolchain() -> None:
    """JIT kernels build with nvcc + ninja. CUDA 13 cannot target sm_60, and
    ninja lives next to the interpreter when the venv is not activated."""
    import glob
    import shutil
    import sys

    if shutil.which("ninja") is None:
        bindir = os.path.dirname(sys.executable)
        if os.path.exists(os.path.join(bindir, "ninja")):
            os.environ["PATH"] = bindir + os.pathsep + os.environ.get("PATH", "")
    if os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH"):
        return
    nvcc = shutil.which("nvcc")
    home = os.path.dirname(os.path.dirname(os.path.realpath(nvcc))) if nvcc else "/usr/local/cuda"
    major = _cuda_major(home)
    if major is not None and major < 13:
        return
    candidates = sorted(
        (h for h in glob.glob("/usr/local/cuda-12.*") if _cuda_major(h) == 12),
        key=lambda h: [int(x) for x in h.rsplit("-", 1)[1].split(".") if x.isdigit()],
    )
    if candidates:
        os.environ["CUDA_HOME"] = candidates[-1]
        # Builders that call `nvcc` from PATH must find the same toolkit.
        os.environ["PATH"] = os.path.join(candidates[-1], "bin") + os.pathsep + os.environ.get("PATH", "")
        logger.warning("Pascal: CUDA %s cannot target sm_60; JIT uses CUDA_HOME=%s", major, candidates[-1])


def install() -> bool:
    """Apply the Pascal fix-ups if running on Pascal. Returns True if applied."""
    global _installed
    if _installed:
        return True
    if not is_pascal():
        return False
    from sglang.srt.pascal import sgl_kernel_shim

    sgl_kernel_shim.install_alias()
    # The shim is not the sglang-kernel wheel; skip its version gate (inherited
    # by the scheduler / detokenizer subprocesses).
    os.environ.setdefault("SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK", "1")
    _fix_jit_toolchain()
    _install_torch_compile_passthrough()
    try:
        from sglang.srt.pascal import triton_ptx

        triton_ptx.install()
    except ImportError:
        pass
    _installed = True
    logger.info("SGLang Pascal mode: sgl_kernel shim, Triton sm_60 PTX rewrite, eager torch.compile")
    return True
