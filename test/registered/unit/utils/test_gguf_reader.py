"""FastGGUFReader returns the same fields and tensors as gguf's reader."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import gguf
import numpy as np

from sglang.srt.utils.gguf_reader import FastGGUFReader
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestFastGGUFReader(CustomTestCase):
    def test_same_as_gguf(self):
        with TemporaryDirectory() as folder:
            path = str(Path(folder) / "model.gguf")
            writer = gguf.GGUFWriter(path, "llama")
            writer.add_token_list(["a", "é", "", "<|end|>"])
            writer.add_token_scores([0.5, -1.0, 0.0, 2.0])
            writer.add_token_types([1, 1, 1, 3])
            writer.add_array("x.flags", [True, False])
            writer.add_string("x.name", "é")
            writer.add_uint32("x.count", 7)
            writer.add_tensor("a.weight", np.arange(12, dtype=np.float32).reshape(3, 4))
            writer.add_tensor("b.weight", np.ones(5, dtype=np.float16))
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()

            want, got = gguf.GGUFReader(path), FastGGUFReader(path)
            self.assertEqual(list(got.fields), list(want.fields))
            for name, field in want.fields.items():
                other = got.fields[name]
                self.assertEqual(other.contents(), field.contents(), name)
                self.assertEqual(other.types, field.types, name)
                self.assertEqual(other.data, field.data, name)
                self.assertEqual(len(other.parts), len(field.parts), name)
            self.assertEqual(len(got.tensors), 2)
            for a, b in zip(got.tensors, want.tensors):
                self.assertEqual((a.name, a.tensor_type), (b.name, b.tensor_type))
                np.testing.assert_array_equal(a.data, b.data)


if __name__ == "__main__":
    unittest.main()
