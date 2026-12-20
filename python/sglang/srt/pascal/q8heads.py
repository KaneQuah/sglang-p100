"""The Pascal sparse-attention kernels take 8 query heads a KV head. A rank with fewer (Qwen3.8-Flash-Next on four
cards: 24 heads / 2 KV heads, so 6 and 1) runs them on a query padded with zero heads, and the padding's output is cut off."""


def needs_pad(q_heads: int, kv_heads: int) -> bool:
    return q_heads < 8 * kv_heads and q_heads % kv_heads == 0


def pad8(q, kv_heads: int):
    """[n, G h, D] -> contiguous [n, 8 G, D], h < 8."""
    n, qh, d = q.shape
    h = qh // kv_heads
    out = q.new_zeros((n, kv_heads, 8, d))
    out[:, :, :h] = q.reshape(n, kv_heads, h, d)
    return out.view(n, 8 * kv_heads, d)


def unpad8(out, kv_heads: int, q_heads: int):
    n, _, d = out.shape
    h = q_heads // kv_heads
    return out.view(n, kv_heads, 8, d)[:, :, :h].reshape(n, q_heads, d)
