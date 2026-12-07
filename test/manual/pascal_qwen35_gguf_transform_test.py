"""Round trip: llama.cpp's qwen35 converter transforms, then qwen35_gguf_weights, gives back the HF tensors.

CPU only:  python -m pytest -q test/manual/pascal_qwen35_gguf_transform_test.py
The forward transforms below restate llama.cpp conversion/qwen.py
(Qwen3NextModel.modify_tensors + _LinearAttentionVReorderBase.modify_tensors).
"""

import numpy as np
import pytest
import torch
from types import SimpleNamespace

import sglang  # noqa: F401

gguf = pytest.importorskip("gguf")
from gguf import GGMLQuantizationType as T  # noqa: E402

from sglang.srt.model_loader.qwen35_gguf import qwen35_gguf_weights  # noqa: E402

NK, NV, DK, DV, HID, CONV = 2, 6, 32, 32, 64, 4
CFG = SimpleNamespace(
    linear_num_key_heads=NK, linear_num_value_heads=NV,
    linear_key_head_dim=DK, linear_value_head_dim=DV,
)


def reorder(t, dim, head_dim):  # llama.cpp _reorder_v_heads (grouped -> tiled)
    shape = list(t.shape)
    dim %= len(shape)
    new = shape[:dim] + [NK, NV // NK, head_dim] + shape[dim + 1:]
    perm = list(range(len(new)))
    perm[dim], perm[dim + 1] = perm[dim + 1], perm[dim]
    return t.reshape(new).permute(*perm).contiguous().reshape(shape)


def q8(t):
    return torch.from_numpy(gguf.quants.quantize(t.numpy().astype(np.float32), T.Q8_0))


def deq(q):
    return torch.from_numpy(gguf.quants.dequantize(q.numpy(), T.Q8_0).astype(np.float32))


def test_round_trip():
    g = torch.Generator().manual_seed(0)
    r = lambda *s: torch.randn(*s, generator=g)
    qk = 2 * NK * DK
    hf = {
        "in_proj_qkv": r(qk + NV * DV, HID),
        "in_proj_z": r(NV * DV, HID),
        "in_proj_a": r(NV, HID),
        "in_proj_b": r(NV, HID),
        "out_proj": r(HID, NV * DV),
        "A_log": r(NV),
        "dt_bias": r(NV),
        "conv1d": r(qk + NV * DV, 1, CONV),
        "input_layernorm": r(HID) * 0.1,
        "lin_norm": r(DV),
    }
    # ---- forward (llama.cpp)
    v = reorder(hf["in_proj_qkv"][qk:], 0, DV)
    qkv = torch.cat([hf["in_proj_qkv"][:qk], v])
    z = reorder(hf["in_proj_z"], 0, DV)
    a = reorder(hf["in_proj_a"], 0, 1)
    b = reorder(hf["in_proj_b"], 0, 1)
    out = reorder(hf["out_proj"], 1, DV)
    alog = -torch.exp(reorder(hf["A_log"].unsqueeze(-1), 0, 1).squeeze(-1))
    dtb = reorder(hf["dt_bias"].unsqueeze(-1), 0, 1).squeeze(-1)
    conv = hf["conv1d"].squeeze()
    conv = torch.cat([conv[:qk], reorder(conv[qk:], 0, DV)])
    p = "model.layers.0."
    stream = [
        (p + "linear_attn.in_proj_qkv_z__gguf.qweight_type", torch.tensor(int(T.Q8_0))),
        (p + "linear_attn.in_proj_b_a__gguf.qweight_type", torch.tensor(int(T.Q8_0))),
        (p + "linear_attn.out_proj.qweight_type", torch.tensor(int(T.Q8_0))),
        (p + "linear_attn.in_proj_qkv_z__gguf.qweight", q8(torch.cat([qkv, z]))),
        (p + "linear_attn.in_proj_b_a__gguf.qweight", q8(torch.cat([b, a]))),
        (p + "linear_attn.out_proj.qweight", q8(out)),
        (p + "linear_attn.A_log", alog),
        (p + "linear_attn.dt_bias", dtb),
        (p + "linear_attn.conv1d.weight", conv),
        (p + "input_layernorm.weight", hf["input_layernorm"] + 1),
        (p + "linear_attn.norm.weight", hf["lin_norm"]),
    ]
    got = dict(qwen35_gguf_weights(CFG, stream))
    L = p + "linear_attn."
    for k in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"):
        assert got[L + k + ".qweight_type"].item() == int(T.Q8_0)
    tol = dict(rtol=0, atol=0.05)
    torch.testing.assert_close(deq(got[L + "in_proj_qkv.qweight"]), hf["in_proj_qkv"], **tol)
    torch.testing.assert_close(deq(got[L + "in_proj_z.qweight"]), hf["in_proj_z"], **tol)
    torch.testing.assert_close(deq(got[L + "in_proj_a.qweight"]), hf["in_proj_a"], **tol)
    torch.testing.assert_close(deq(got[L + "in_proj_b.qweight"]), hf["in_proj_b"], **tol)
    torch.testing.assert_close(deq(got[L + "out_proj.qweight"]), hf["out_proj"], **tol)
    torch.testing.assert_close(got[L + "A_log"], hf["A_log"])
    torch.testing.assert_close(got[L + "dt_bias"], hf["dt_bias"])
    torch.testing.assert_close(got[L + "conv1d.weight"], hf["conv1d"])
    torch.testing.assert_close(got[p + "input_layernorm.weight"], hf["input_layernorm"])
    torch.testing.assert_close(got[L + "norm.weight"], hf["lin_norm"])
