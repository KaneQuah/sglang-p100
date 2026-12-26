"""The read-ahead of the n-gram table must ask for the rows the model will look up."""

import types
import unittest
import unittest.mock

import numpy as np
import torch

from sglang.srt.models.qwen4_exp import Qwen4ExpNGramEmbedding
from sglang.srt.pascal.ple_ssd import ReadAhead

EOS, HEADS = 7, 8


def _ngram():
    ngram = types.SimpleNamespace(
        ngram_embedding=types.SimpleNamespace(host_table=None, ssd_vstart=0),
        layer_multipliers=torch.tensor([2**40 + 1, 2**41 + 3, 2**42 + 5]),
        ngram_heads_vocab_sizes=torch.tensor([10007 + 2 * i for i in range(16)]),
        ngram_heads_offsets=torch.arange(16) * 20000,
        ngram_size=3,
        heads_per_ngram=HEADS,
        eos_token_id=EOS,
        enable_ple_fusion=False,
    )
    ngram._shift_right_ignore_eos = types.MethodType(
        Qwen4ExpNGramEmbedding._shift_right_ignore_eos, ngram
    )
    return ngram


class TestPleReadAhead(unittest.TestCase):
    def test_rows_match_the_model(self):
        ngram = _ngram()
        tokens = np.random.default_rng(0).integers(0, 200_000, 500)
        tokens[[40, 41, 90, 499]] = EOS
        contexts = torch.from_numpy(tokens).unfold(0, 3, 1)
        with unittest.mock.patch(
            "sglang.srt.models.qwen4_exp.get_req_to_token_pool",
            return_value=types.SimpleNamespace(ple_window_cache=None),
        ):
            want = Qwen4ExpNGramEmbedding._hash_contexts(ngram, contexts)
        got = ReadAhead(ngram, chunk_tokens=64).row_ids(tokens)
        self.assertTrue(np.array_equal(got, want.numpy()))

    def test_reads_only_the_next_chunk(self):
        ahead = ReadAhead(_ngram(), chunk_tokens=64)
        asked = []
        ahead._pool = types.SimpleNamespace(submit=lambda _, tokens: asked.append(tokens))
        req = types.SimpleNamespace(origin_input_ids=list(range(100, 300)))
        for end in (1, 64, 192, 200):
            ahead.after_chunk(req, end)
        self.assertEqual([t.tolist() for t in asked], [list(range(162, 228)), list(range(290, 300))])


if __name__ == "__main__":
    unittest.main()
