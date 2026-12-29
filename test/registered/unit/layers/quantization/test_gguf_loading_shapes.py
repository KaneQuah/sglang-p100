"""Shapes GGUF layers get at load time: split shards, padded vocabularies, 4-D files."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import gguf
import numpy as np
import torch
from gguf import GGMLQuantizationType
from sglang.srt.layers.quantization import gguf as gguf_runtime
from sglang.srt.layers.quantization.gguf import (
    GGUFConfig,
    GGUFLinearMethod,
    GGUFUninitializedParameter,
)
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.model_loader.weight_utils import gguf_quant_weights_iterator
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

Q5_K = GGMLQuantizationType.Q5_K
Q6_K = GGMLQuantizationType.Q6_K
IQ3_S = GGMLQuantizationType.IQ3_S


def _row_bytes(qtype, cols):
    block, size = gguf.GGML_QUANT_SIZES[qtype]
    return cols // block * size


class TestGgufSplitShards(CustomTestCase):
    def _layer(self, types, cols=512, rows=4):
        layer = torch.nn.Module()
        qweight = GGUFUninitializedParameter(requires_grad=False)
        shards = {
            i: torch.randint(0, 255, (rows, _row_bytes(t, cols)), dtype=torch.uint8)
            for i, t in types.items()
        }
        # The checkpoint's order, not the layer's.
        order = list(types)[::-1]
        set_weight_attrs(
            qweight,
            {
                "data_container": [shards[i] for i in order],
                "shard_id": order,
                "shard_id_map": {i: n for n, i in enumerate(order)},
            },
        )
        qweight.materialize((rows * len(types), 1), dtype=torch.uint8)
        layer.register_parameter("qweight", qweight)
        layer.qweight_type = SimpleNamespace(shard_weight_type=dict(types))
        return layer, shards

    def _run(self, types, pascal=True):
        layer, shards = self._layer(types)
        calls = []

        def matmul(x, weight, qtype):
            calls.append((weight, qtype))
            return x.new_zeros(x.shape[0], weight.shape[0])

        method = GGUFLinearMethod(GGUFConfig())
        with (
            patch.object(gguf_runtime, "_is_pascal_gguf", return_value=pascal),
            patch.object(gguf_runtime, "_pascal_split_repack", None),
            patch.object(gguf_runtime, "fused_mul_mat_gguf", matmul),
        ):
            method._create_padded_weight_param(layer)
            for _ in range(2):
                out = method.apply(layer, torch.zeros(1, 512))
        self.assertEqual(out.shape, (1, 4 * len(types)))
        return layer, shards, calls

    def test_different_widths_are_not_copied_every_step(self):
        types = {0: Q5_K, 1: Q6_K}
        _, shards, calls = self._run(types)
        self.assertEqual([t for _, t in calls], [Q5_K, Q6_K] * 2)
        for (weight, _), i in zip(calls, (0, 1, 0, 1)):
            self.assertTrue(torch.equal(weight, shards[i]))
        self.assertIs(calls[0][0], calls[2][0])
        self.assertIs(calls[1][0], calls[3][0])

    def test_iq_types_keep_the_padded_tensor(self):
        layer, shards, calls = self._run({0: IQ3_S, 1: Q6_K})
        self.assertFalse(hasattr(layer, "_gguf_split"))
        self.assertTrue(torch.equal(calls[0][0], shards[0]))

    def test_neighbours_of_one_type_stay_one_matmul(self):
        _, shards, calls = self._run({"q": Q6_K, "k": Q6_K, "v": Q5_K})
        self.assertEqual([t for _, t in calls], [Q6_K, Q5_K] * 2)
        self.assertTrue(torch.equal(calls[0][0], torch.cat([shards["q"], shards["k"]])))

    def test_one_width_keeps_the_merged_tensor(self):
        layer, _, calls = self._run({0: Q6_K, 1: Q6_K})
        self.assertFalse(hasattr(layer, "_gguf_split"))
        self.assertEqual(len(calls), 2)

    def test_other_cards_keep_the_padded_tensor(self):
        layer, shards, calls = self._run({0: Q5_K, 1: Q6_K}, pascal=False)
        self.assertFalse(hasattr(layer, "_gguf_split"))
        self.assertTrue(torch.equal(calls[0][0], shards[0]))


class TestGgufVocabShard(CustomTestCase):
    def test_vocabulary_that_needs_padding(self):
        # Padded to 256 rows, so the first of two shards holds more than half of them.
        vocab, cols = 200, 256
        table = torch.randint(
            1, 255, (vocab, _row_bytes(Q6_K, cols)), dtype=torch.uint8
        )
        parts = []
        for rank in range(2):
            group = SimpleNamespace(rank_in_group=rank, world_size=2)
            head = ParallelLMHead(
                vocab, cols, quant_config=GGUFConfig(), tp_group=group
            )
            head.weight_loader(head.qweight, table)
            self.assertEqual(head.qweight.shape[0], head.num_embeddings_per_partition)
            parts.append(head.qweight.data)
        merged = torch.cat(parts)
        self.assertEqual(merged.shape[0], 256)
        self.assertTrue(torch.equal(merged[:vocab], table))
        self.assertFalse(merged[vocab:].any())


class TestGgufFourDimensions(CustomTestCase):
    def test_unused_dimensions_are_dropped(self):
        rng = np.random.default_rng(7)
        table = rng.standard_normal((8, 64), dtype=np.float32)
        norm = rng.standard_normal(64, dtype=np.float32)
        packed = gguf.quantize(table, GGMLQuantizationType.Q8_0)
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "model.gguf")
            writer = gguf.GGUFWriter(path, "muse")
            writer.add_tensor(
                "token_embd.weight",
                packed[None, None],
                raw_dtype=GGMLQuantizationType.Q8_0,
            )
            writer.add_tensor("output_norm.weight", norm[None, None, None])
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            loaded = dict(
                gguf_quant_weights_iterator(
                    path,
                    {
                        "token_embd.weight": "embed.weight",
                        "output_norm.weight": "norm.weight",
                    },
                )
            )
        self.assertTrue(
            torch.equal(loaded["embed.qweight"], torch.from_numpy(packed.copy()))
        )
        self.assertTrue(torch.equal(loaded["norm.weight"], torch.from_numpy(norm)))


if __name__ == "__main__":
    unittest.main()
