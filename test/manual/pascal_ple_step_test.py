"""One-launch n-gram embedding layer against the same arithmetic in torch (needs a Pascal card)."""
import time
from types import SimpleNamespace as NS

import torch
import torch.nn.functional as F

from sglang.srt.pascal import ple_step

d, H, HC = "cuda", 2048, 4
torch.manual_seed(0)


def rms(x, w, eps):
    g = x.view(x.shape[0], HC, H)
    return (g * torch.rsqrt(g.pow(2).mean(-1, keepdim=True) + eps)).view(x.shape[0], -1) * (1 + w)


def one(R, W, dt, eager_idx):
    T, eps = R * W, 1e-6
    r = lambda *s: torch.randn(s, device=d)  # noqa: E731
    key, val, hid = r(T, HC * H).half(), r(T, H).half(), (3 * r(T, HC * H)).half()
    n = [NS(weight=NS(data=(0.2 * r(HC * H)).half()), eps=eps) for _ in range(3)]
    cw = (0.3 * r(HC * H, 1, 4)).half()
    state, inter = r(R + 3, HC * H, 9).to(dt), r(R + 2, max(8, W), HC * H, 9).to(dt)
    slots = torch.randperm(R + 3, device=d)[:R]
    valid = torch.ones(T, dtype=torch.bool, device=d)
    valid[-1] = W == 1
    idx = torch.randperm(R + 2, device=d)[:R].int() if eager_idx else None
    ple = NS(norm_key=n[0], norm_query=n[1], norm_conv=n[2], conv1d=NS(weight=NS(data=cw)), key_proj=lambda e: (key, None), value_proj=lambda e: (val, None))
    batch = NS(state_indices=slots, valid_tokens=valid, tokens_per_seq=W, intermediate_state_indices=idx)
    got_i = inter.clone()
    f = lambda: ple_step.step(ple, hid, lambda: None, batch, state, got_i)  # noqa: E731
    out = f()
    w = [x.weight.data.float() for x in n]
    k, q = rms(key.float(), w[0], eps), rms(hid.float(), w[1], eps)
    g = (k * q).view(T, HC, H).sum(-1, keepdim=True) / H**0.5
    v = (torch.sigmoid(g.abs().clamp_min(1e-6).sqrt() * g.sign()) * val.float()[:, None]).reshape(T, -1)
    x = rms(v, w[2], eps).view(R, W, -1).transpose(1, 2)
    ci = torch.cat([state[slots].float(), x], -1)
    y = F.silu(F.conv1d(ci, cw.float(), dilation=3, groups=HC * H)).transpose(1, 2).reshape(T, -1)
    ref = hid.float() + torch.where(valid[:, None], v + y, 0)
    want_i = inter.clone()
    win = ci.unfold(2, 9, 1)[:, :, 1 : W + 1].permute(0, 2, 1, 3) * valid.view(R, W, 1, 1)
    want_i[idx.long() if eager_idx else torch.arange(R, device=d), :W] = win.to(dt)
    e = [float((a.float() - b.float()).norm() / b.float().norm()) for a, b in ((out, ref), (got_i, want_i))]
    torch.cuda.synchronize(); t = time.perf_counter(); [f() for _ in range(200)]; torch.cuda.synchronize()
    print(R, W, dt, "rel err out %.1e windows %.1e" % tuple(e), "%.1f us" % ((time.perf_counter() - t) * 5e3), flush=True)
    assert e[0] < 5e-4 and e[1] < (5e-3 if dt == torch.bfloat16 else 5e-4)


if __name__ == "__main__":
    for R, W in ((1, 2), (2, 2), (1, 4), (1, 8), (3, 3), (1, 1), (1, 16)):
        for dt in (torch.float16, torch.bfloat16, torch.float32):
            one(R, W, dt, eager_idx=R > 1)
    print("ok")
