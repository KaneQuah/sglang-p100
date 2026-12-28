"""One Pascal card: the kernels a sampled (temperature > 0) request reaches while
drafting. FlashInfer's refuse sm_60, so these must resolve to the Triton ones.

python test_pascal_sampling.py
"""

import sys

import pytest
import torch

from sglang.kernels.ops.sampling.renorm import top_k_renorm_prob, top_p_renorm_prob
from sglang.kernels.ops.speculative.verify_sampling import (
    tree_speculative_sampling_target_only,
)
from sglang.srt.layers import sampling_renorm
from sglang.srt.pascal import is_pascal

pytestmark = pytest.mark.skipif(not is_pascal(), reason="needs a Pascal card")

VOCAB = 248320


def _probs(rows, vocab=VOCAB):
    gen = torch.Generator("cuda").manual_seed(rows)
    logits = torch.randn(rows, vocab, device="cuda", generator=gen) * 4
    return torch.softmax(logits, dim=-1)


def _keep_at_least(probs, pivot):
    kept = torch.where(probs >= pivot, probs, 0.0)
    return kept / kept.sum(dim=-1, keepdim=True)


def test_flashinfer_is_not_used():
    assert not sampling_renorm._FI_TOP_P_DETERMINISTIC
    assert not sampling_renorm._FI_TOP_K_DETERMINISTIC


@pytest.mark.parametrize("rows", [1, 5, 40])
def test_top_k(rows):
    probs = _probs(rows)
    ks = torch.randint(1, 100, (rows,), device="cuda")
    ks[-1] = VOCAB
    ordered = probs.sort(dim=-1, descending=True).values
    want = _keep_at_least(probs, ordered.gather(1, (ks.long() - 1)[:, None]))
    torch.testing.assert_close(top_k_renorm_prob(probs, ks), want, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("rows", [1, 5, 40])
def test_top_p(rows):
    probs = _probs(rows)
    ps = torch.linspace(0.5, 0.95, rows, device="cuda")
    ordered = probs.double().sort(dim=-1).values
    first = (ordered.cumsum(dim=-1) >= (1 - ps.double())[:, None]).int().argmax(-1)
    # Rounding may move the cut by a token or two of the 1e-6 mass around it.
    got = top_p_renorm_prob(probs, ps)
    want = _keep_at_least(probs, ordered.gather(1, first[:, None]).float())
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)
    assert torch.equal(got, top_p_renorm_prob(probs, ps))


def test_tree_verify_follows_the_target():
    """A chain of 3 drafts per request over 8 tokens: the first emitted token must be
    distributed as the target's first row, and accepts must be drafts."""
    bs, width, vocab = 20000, 4, 8
    row = torch.tensor([0.3, 0.05, 0.2, 0.0, 0.1, 0.15, 0.15, 0.05], device="cuda")
    target = row.expand(bs, width, vocab).contiguous()
    gen = torch.Generator("cuda").manual_seed(0)
    candidates = torch.randint(0, vocab, (bs, width), device="cuda", generator=gen)
    # Drafts are fixed per position, as with a greedy draft.
    candidates[:, 1:] = torch.tensor([0, 2, 5], device="cuda")
    flat = torch.arange(bs * width, device="cuda").view(bs, width)
    next_token = torch.tensor([1, 2, 3, -1], device="cuda").repeat(bs, 1)
    predicts = torch.full((bs * width,), -1, dtype=torch.int32, device="cuda")
    accept_index = torch.full((bs, width), -1, dtype=torch.int32, device="cuda")
    accepts = torch.zeros(bs, dtype=torch.int32, device="cuda")
    tree_speculative_sampling_target_only(
        predicts=predicts,
        accept_index=accept_index,
        accept_token_num=accepts,
        candidates=candidates,
        retrive_index=flat,
        retrive_next_token=next_token,
        retrive_next_sibling=torch.full_like(flat, -1),
        uniform_samples=torch.rand(bs, width, device="cuda", generator=gen),
        uniform_samples_for_final_sampling=torch.rand(bs, device="cuda", generator=gen),
        target_probs=target,
        draft_probs=torch.zeros_like(target),
        threshold_single=1.0,
        threshold_acc=1.0,
        deterministic=True,
    )
    first = predicts.view(bs, width)[:, 0].long()
    share = torch.bincount(first, minlength=vocab) / bs
    torch.testing.assert_close(share, row, rtol=0, atol=0.015)
    assert share[3] == 0
    torch.testing.assert_close(
        (accepts >= 1).float().mean(), row[0], rtol=0, atol=0.015
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
