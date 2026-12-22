"""The Pascal sparse-attention kernels take 8 query heads a KV head. Other counts (Qwen3.8-Flash-Next, 24 heads / 2 KV
heads: 12 and 1 a rank on two cards, 6 and 1 on four) run in groups of 8; the last is padded with zero heads, whose
output is cut off."""

import torch


def needs_split(q_heads: int, kv_heads: int) -> bool:
    return q_heads != 8 * kv_heads and q_heads % kv_heads == 0


def by8(fn, q, kv_heads: int):
    """``fn`` maps contiguous [n, 8 G, D] to the same shape (or None); q is [n, G h, D], any h."""
    n, qh, d = q.shape
    h = qh // kv_heads
    q, parts = q.reshape(n, kv_heads, h, d), []
    for s in range(0, h, 8):
        w = min(8, h - s)
        if w == 8:
            p = q[:, :, s : s + 8].contiguous()
        else:
            p = q.new_zeros((n, kv_heads, 8, d))
            p[:, :, :w] = q[:, :, s:]
        o = fn(p.view(n, 8 * kv_heads, d))
        if o is None:
            return None
        parts.append(o.reshape(n, kv_heads, 8, d)[:, :, :w])
    out = parts[0] if len(parts) == 1 else torch.cat(parts, 2)
    return out.reshape(n, qh, d)
