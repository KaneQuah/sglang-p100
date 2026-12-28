"""The prefill attention kernel, compiled for sm_60, fits a P100's shared memory."""

import inspect
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler import compile as triton_compile

import sglang.kernels.ops.attention.extend_attention as extend_attention
from sglang.kernels.arch._cuda import CudaArch
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=45, suite="base-a-test-cpu")

P100_SHARED_MEMORY = 48 * 1024
TRITON_TYPES = {
    torch.float16: "fp16",
    torch.float32: "fp32",
    torch.int32: "i32",
    torch.int64: "i64",
}


class _RecordedKernel:
    """Stands in for a triton.jit kernel and keeps the arguments of its launch."""

    def __getitem__(self, grid):
        return self._launch

    def _launch(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs


def _compiled_shared_memory(kernel, args, kwargs):
    kwargs = dict(kwargs)
    options = {name: kwargs.pop(name) for name in ("num_warps", "num_stages")}
    parameters = inspect.signature(kernel.fn).parameters
    constexpr = {
        name for name, p in parameters.items() if "constexpr" in str(p.annotation)
    }
    bound = inspect.signature(kernel.fn).bind(*args, **kwargs)
    bound.apply_defaults()
    signature, constants = {}, {}
    for name, value in bound.arguments.items():
        if name in constexpr or value is None:
            signature[name], constants[name] = "constexpr", value
        elif isinstance(value, torch.Tensor):
            signature[name] = f"*{TRITON_TYPES[value.dtype]}"
        else:
            signature[name] = "fp32" if isinstance(value, float) else "i32"
    source = ASTSource(fn=kernel, signature=signature, constexprs=constants)
    target = GPUTarget("cuda", 60, 32)
    return triton_compile(source, target=target, options=options).metadata.shared


class TestExtendAttentionSharedMemory(CustomTestCase):
    def _check(self, head_dim, dtype, window):
        prefix, extend, heads, kv_heads = 6, 5, 4, 2
        kernel, recorded = extend_attention._fwd_kernel, _RecordedKernel()
        arch = CudaArch()
        arch.props = SimpleNamespace(major=6, minor=0)
        with (
            patch.object(extend_attention, "_fwd_kernel", recorded),
            patch.object(extend_attention, "current_arch", lambda: arch),
        ):
            extend_attention.extend_attention_fwd(
                torch.zeros(extend, heads, head_dim, dtype=dtype),
                torch.zeros(extend, kv_heads, head_dim, dtype=dtype),
                torch.zeros(extend, kv_heads, head_dim, dtype=dtype),
                torch.zeros(extend, heads, head_dim, dtype=dtype),
                torch.zeros(prefix, kv_heads, head_dim, dtype=dtype),
                torch.zeros(prefix, kv_heads, head_dim, dtype=dtype),
                torch.tensor([0, extend], dtype=torch.int32),
                torch.tensor([0, prefix], dtype=torch.int32),
                torch.arange(prefix),
                None,
                True,
                None,
                extend,
                1.0,
                1.0,
                sliding_window_size=window,
            )
        shared = _compiled_shared_memory(kernel, recorded.args, recorded.kwargs)
        self.assertLessEqual(shared, P100_SHARED_MEMORY)

    # Gemma 4: head_dim 512 on full-attention layers, 256 on sliding-window ones.
    def test_full_attention_fp16(self):
        self._check(512, torch.float16, -1)

    def test_full_attention_fp32(self):
        self._check(512, torch.float32, -1)

    def test_sliding_window_fp32(self):
        self._check(256, torch.float32, 1024)


if __name__ == "__main__":
    unittest.main()
