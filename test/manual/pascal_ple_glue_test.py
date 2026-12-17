"""One-launch n-gram state bookkeeping of a verify step against torch (needs a Pascal card)."""
from types import SimpleNamespace as NS

import torch

from sglang.srt.pascal import ple_step

d, EOS = "cuda", 7
torch.manual_seed(0)
ri = lambda a, b, s, t=torch.int64: torch.randint(a, b, s, device=d, dtype=t)  # noqa: E731


def prep(R, W, tt, with_lens, with_loc):
    ng = NS(context=ri(0, 999, (R + 3, 2)), intermediate_context=ri(0, 999, (R + 2, 8, 2)))
    tok, slots = ri(0, 999, (R * W,), tt), ri(-1, R + 3, (R,), torch.int32)
    lens = ri(0, W + 1, (R,), torch.int32) if with_lens else None
    loc = ri(0, 2, (R * W,)) if with_loc else None
    ln = lens.long() if with_lens else torch.full((R,), W, device=d)
    s = slots.long().clamp(min=0)
    rows = ln.ne(0) & s.ne(0)
    if with_loc:
        rows &= loc.view(R, W).ne(0).any(1)
    s = torch.where(rows, s, 0)
    ok = (torch.arange(W, device=d)[None] < ln[:, None]) & rows[:, None]
    ctx = torch.cat([ng.context[s], torch.where(ok, tok.view(R, W).long(), EOS)], 1)
    win = ctx.unfold(1, 3, 1).reshape(-1, 3)
    want_i = ng.intermediate_context.clone()
    want_i[:R, :W] = torch.where(ok[..., None], ctx.unfold(1, 2, 1)[:, 1:], EOS)
    g = ple_step.prep(tok, lens, slots, loc, ng, W, EOS)
    pos = torch.arange(R * W, device=d)
    for a, b in zip(g, (ln, rows, pos // W, pos % W, ok.reshape(-1), s, ctx, win)):
        assert a.dtype == b.dtype and torch.equal(a, b), (R, W, a, b)
    assert torch.equal(ng.intermediate_context, want_i)


def commit(R, L, track, dt):
    S, W = R + 4, 8
    conv = NS(conv_state=torch.randn(L, S, 8192, 9, device=d).to(dt), intermediate_conv_state=torch.randn(L, R + 1, W, 8192, 9, device=d).to(dt))
    ng = NS(context=ri(0, 999, (S, 2)), intermediate_context=ri(0, 999, (R + 1, W, 2)))
    p = torch.randperm(S, device=d)
    dst, st = p[:R].int(), ri(-1, W, (R,), torch.int32)
    d2, s2 = (p[-R:].int() if 2 * R <= S else torch.full((R,), -1, device=d, dtype=torch.int32), ri(-1, W, (R,))) if track else (None, None)
    c, n = conv.conv_state.clone(), ng.context.clone()
    for a, b in ((dst, st), (d2, s2)):
        for r in range(R if a is not None else 0):
            if b[r] >= 0 and a[r] >= 0:
                c[:, a[r]] = conv.intermediate_conv_state[:, r, b[r]]
                n[a[r]] = ng.intermediate_context[r, b[r]]
    assert ple_step.commit(conv, ng, dst, st, d2, s2)
    assert torch.equal(c, conv.conv_state) and torch.equal(n, ng.context)


if __name__ == "__main__":
    for R, W in ((1, 2), (2, 2), (1, 8), (5, 4), (40, 8)):
        for k in range(8):
            prep(R, W, torch.int64 if k & 1 else torch.int32, k & 2, k & 4)
    for R in (1, 2, 4):
        for L in (1, 2):
            for dt in (torch.float16, torch.float32):
                commit(R, L, R & 1, dt)
                commit(R, L, True, dt)
    print("glue ok")
