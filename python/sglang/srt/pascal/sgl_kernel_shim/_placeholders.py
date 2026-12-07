"""Names imported at module scope on the Pascal serving path but never called there.

Each is backed by a kernel Pascal cannot run (sm_75+ CUDA in the AOT wheel).
Calling one raises PascalUnsupported. Keep this list to what an import of the
serving modules actually requires (``SGLANG_PASCAL_SHIM_DISCOVER=1`` lists it).
"""

PLACEHOLDERS: frozenset[str] = frozenset(
    {
        # W8A8 int8 GEMM (cutlass). Pascal has no int8 tensor cores.
        "int8_scaled_mm",
        # GGUF dp4a/mmq kernels (sm_61+). Candidate for a later port.
        "quantization.ggml_dequantize",
        "quantization.ggml_moe_a8",
        "quantization.ggml_mul_mat_a8",
        "quantization.ggml_mul_mat_vec_a8",
        # HiCache host<->device KV transfer kernels (hierarchical cache off).
        "kvcacheio.transfer_kv_all_layer",
        "kvcacheio.transfer_kv_all_layer_direct_lf_pf",
        "kvcacheio.transfer_kv_all_layer_lf_pf",
        "kvcacheio.transfer_kv_all_layer_lf_ph",
        "kvcacheio.transfer_kv_all_layer_mla",
        "kvcacheio.transfer_kv_all_layer_mla_lf_pf",
        "kvcacheio.transfer_kv_direct",
        "kvcacheio.transfer_kv_per_layer",
        "kvcacheio.transfer_kv_per_layer_direct_pf_lf",
        "kvcacheio.transfer_kv_per_layer_mla",
        "kvcacheio.transfer_kv_per_layer_mla_pf_lf",
        "kvcacheio.transfer_kv_per_layer_pf_lf",
        "kvcacheio.transfer_kv_per_layer_ph_lf",
    }
)

# Submodules synthesised on import (their names resolve through PLACEHOLDERS).
# Not "allreduce": its ImportError is how custom_all_reduce_ops detects that the
# custom all-reduce library is missing, and NCCL must be used instead.
PLACEHOLDER_MODULES: frozenset[str] = frozenset({"quantization", "kvcacheio"})
