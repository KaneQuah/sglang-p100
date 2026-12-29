"""The MoE block of a verify window (moe_window) against a dequantized fp32 reference and moe_block, on real weights.

pascal_moe_window_test.py MODEL.gguf [LAYER ...]  (needs a Pascal card)
"""
import sys
import time

import gguf
import numpy as np
import torch

from sglang.srt.pascal import moe_block, moe_window

d = "cuda"
torch.manual_seed(0)


def q8r(raw):  # ggml Q8_0 [rows, blocks * 34] -> [int8 values | fp16 scales]
    b = raw.reshape(raw.shape[0], -1, 34)
    return np.concatenate([b[..., 2:].reshape(raw.shape[0], -1), b[..., :2].reshape(raw.shape[0], -1)], 1)


def layer(tensors, il):
    t = {k: tensors[f"blk.{il}.{k}.weight"] for k in (
        "ffn_gate_inp", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp", "ffn_gate_inp_shexp")}
    t1, t2 = int(t["ffn_gate_exps"].tensor_type), int(t["ffn_down_exps"].tensor_type)
    gate, up, down = (np.asarray(t[k].data) for k in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"))
    gate, up = gate.reshape(256, 512, -1), up.reshape(256, 512, -1)
    sb = {12: 144, 13: 176, 14: 210}[t2]
    dn = down.reshape(256, 2048, -1)[..., :sb]  # this card's half: gate / up rows 0..255, down columns 0..255
    if t2 == 14:
        dn = np.concatenate([dn, np.zeros((256, 2048, 14), np.uint8)], 2)
    f = lambda k: torch.from_numpy(np.asarray(gguf.quants.dequantize(t[k].data, t[k].tensor_type), np.float32)).to(d)  # noqa: E731
    sh = [q8r(np.asarray(t[k].data).reshape(512, -1))[:256] for k in ("ffn_gate_shexp", "ffn_up_shexp")]
    sdn = np.asarray(t["ffn_down_shexp"].data).reshape(2048, -1)[:, : 8 * 34]
    u8 = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(d)  # noqa: E731
    plan = dict(rw=f("ffn_gate_inp").half().view(256, 2048), sgw=f("ffn_gate_inp_shexp").half().reshape(-1),
                sgu=u8(np.concatenate(sh)), sdn=u8(q8r(sdn)), w1=u8(np.concatenate([gate[:, :256], up[:, :256]], 1)), w2=u8(dn),
                t1=t1, t2=114 if t2 == 14 else t2, e0=0)
    deq = lambda a, ty: torch.from_numpy(gguf.quants.dequantize(np.ascontiguousarray(a), gguf.GGMLQuantizationType(ty)).astype(np.float32)).to(d)  # noqa: E731
    ref = dict(expert=lambda e: (deq(gate[e, :256], t1), deq(up[e, :256], t1), deq(down.reshape(256, 2048, -1)[e, :, :sb], t2)),
               sh=(f("ffn_gate_shexp")[:256], f("ffn_up_shexp")[:256], f("ffn_down_shexp")[:, :256]))
    return plan, ref


def reference(x, plan, ref):
    x = x.float()
    silu = torch.nn.functional.silu
    w, ids = torch.softmax((x @ plan["rw"].float().T).half().float(), -1).topk(8)
    w = w / w.sum(-1, keepdim=True)
    out = torch.zeros_like(x)
    for e in ids.unique().tolist():
        g, u, dn = ref["expert"](e)
        t, k = (ids == e).nonzero(as_tuple=True)
        out[t] += w[t, k, None] * ((silu(x[t] @ g.T) * (x[t] @ u.T)) @ dn.T)
    g, u, dn = ref["sh"]
    return out + torch.sigmoid(x @ plan["sgw"].float())[:, None] * ((silu(x @ g.T) * (x @ u.T)) @ dn.T), ids


def err(a, b):
    return float((a.float() - b).norm(dim=1).div(b.norm(dim=1)).max())


def per_call(f, n=200):
    f()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        f()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1e6


MAX_ERROR = 3e-3  # of a row's output; one row through moe_block reaches 1.9e-3 on real weights
MAX_VS_BLOCK = 1.1  # the same rows, four at a time through moe_block


def run_block(x, plan):
    a = [plan[k] for k in ("rw", "sgw", "sgu", "sdn", "w1", "w2", "t1", "t2", "e0")]
    return torch.cat([moe_block.run(part.contiguous(), *a) for part in x.split(4)])


def stream_rows(x, plan, rows, want, il, failed):
    """The streamed kernel: error, padding, and the same bits every time, also after other window sizes."""
    if not moe_window.stream_takes(1, plan, x.device):
        return ""
    got = moe_window.run_stream(x, plan)
    e, win, block = err(got, want), err(moe_window.run(x, plan), want), err(run_block(x, plan), want)
    bad = not (e < MAX_ERROR and e < MAX_VS_BLOCK * max(block, win))
    for n in (1, 3, 8, 2, 5):  # the launches share a list and a buffer of two halves
        moe_window.run_stream(x[:1].expand(n, -1).contiguous(), plan)
        bad |= not torch.equal(moe_window.run_stream(x, plan), got)
    for n in range(rows):
        part = moe_window.run_stream(x, plan, torch.tensor([n], dtype=torch.int32, device=d))
        bad |= bool(part[n:].any()) or not torch.equal(part[:n], got[:n])
        # a row's result does not depend on how many rows run with it
        bad |= n > 0 and not torch.equal(moe_window.run_stream(x[:n].contiguous(), plan), got[:n])
    if bad:
        failed.append((il, rows, e, block))
    return f"; stream error {e:.1e}, {per_call(lambda: moe_window.run_stream(x, plan)):4.0f} us" + (" FAILED" if bad else "")


def soak(X, plan, launches=40000):
    """Launches of changing sizes whose results must repeat bit for bit; the number that did not."""
    if not moe_window.stream_takes(1, plan, X.device):
        return 0
    want = {n: moe_window.run_stream(X[:n].contiguous(), plan) for n in range(1, 9)}
    inputs = {n: X[:n].contiguous() for n in want}
    wrong = torch.zeros((), dtype=torch.int64, device=X.device)
    for i in range(launches):
        n = (i * 5 + i // 8) % 8 + 1
        wrong += (moe_window.run_stream(inputs[n], plan) != want[n]).any()
    return int(wrong)


def main():
    tensors, failed = {t.name: t for t in gguf.GGUFReader(sys.argv[1]).tensors}, []
    for il in [int(a) for a in sys.argv[2:] if a.isdigit()] or [5]:
        plan, ref = layer(tensors, il)
        print(f"layer {il}: gate/up type {plan['t1']}, down type {plan['t2']}")
        base = torch.randn(1, 2048, device=d)
        X = ((base + torch.randn(16, 2048, device=d)) * 0.7).half()  # rows alike, so that they share experts
        for rows in range(1, 17):  # the server sends 3-16 here, 1-2 to moe_block
            x = X[:rows].contiguous()
            want, ids = reference(x, plan, ref)
            got = moe_window.run(x, plan)
            e, block = err(got, want), err(run_block(x, plan), want)
            note = f"{rows:2d} rows, {len(ids.unique()):3d} experts: window error {e:.1e}, {per_call(lambda: moe_window.run(x, plan)):4.0f} us"
            note += f"; block error {block:.1e}, {per_call(lambda: run_block(x, plan)):4.0f} us"
            if rows <= 8:
                note += stream_rows(x, plan, rows, want, il, failed)
            print(note, flush=True)
            if not (e < MAX_ERROR and e < MAX_VS_BLOCK * block):
                failed.append((il, rows, e, block))
                print("   FAILED", flush=True)
        for rows in range(3, 17):
            for n in range(rows):  # n rows, the rest padding
                got = moe_window.run(X[:rows].contiguous(), plan, torch.tensor([n], dtype=torch.int32, device=d))
                e = err(got[:n], want[:n]) if n else 0.0
                block = err(run_block(X[:n], plan), want[:n]) if n else 1.0
                if not (e < MAX_ERROR and e < MAX_VS_BLOCK * block) or got[n:].any():
                    failed.append((il, rows, e, block))
                    print(f"   FAILED with {n} of {rows} rows real", flush=True)
        print("padding done: 3-16 rows, 0 to all but one real")
        wrong = soak(X[:8], plan)
        print(f"soak: {wrong} launches of the streamed kernel gave other bits")
        if wrong:
            failed.append((il, 8, float(wrong), 1.0))
        del plan, ref
        torch.cuda.empty_cache()
    for il, rows, e, block in failed:
        print(f"FAILED layer {il}, {rows} rows: {e:.2e}, block {block:.2e}, {e / block:.2f}x")
    sys.exit(f"{len(failed)} sizes over the limit" if failed else 0)


if __name__ == "__main__":
    main()
