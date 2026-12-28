"""Vision towers on Pascal: groups of frames, weights in RAM, media size limits."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image
from torch import nn
from transformers import Qwen2VLImageProcessor

from sglang.srt.pascal import vision
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Tower:
    """Returns one feature a merged token: the mean of its frame."""

    def __init__(self):
        self.patches = []

    def __call__(self, pixels, grid_thw):
        self.patches.append(len(pixels))
        features, start = [], 0
        for frames, height, width in grid_thw.tolist():
            for _ in range(frames):
                frame = pixels[start : start + height * width]
                features.append(frame.mean(0).expand(height * width // 4, -1))
                start += height * width
        assert start == len(pixels)
        return torch.cat(features)


class TestPascalVision(CustomTestCase):
    def test_groups_give_the_same_features(self):
        grid = torch.tensor([[1, 4, 4], [5, 4, 6], [1, 8, 8], [2, 2, 2]])
        pixels = torch.randn(int(grid.prod(-1).sum()), 3)
        whole = _Tower()(pixels, grid)
        for limit in (1000, 64):
            tower = _Tower()
            result = vision.encode_in_groups(tower, pixels, grid, limit)
            self.assertTrue(torch.equal(result, whole))
            self.assertEqual(sum(tower.patches), len(pixels))
            self.assertLessEqual(max(tower.patches), max(limit, 64))

    def test_a_frame_above_the_limit_goes_alone(self):
        grid = torch.tensor([[1, 2, 2], [2, 8, 8]])
        tower = _Tower()
        vision.encode_in_groups(tower, torch.randn(132, 3), grid, 32)
        self.assertEqual(tower.patches, [4, 64, 64])

    def test_a_frame_may_follow_one_above_the_limit(self):
        grid = torch.tensor([[1, 8, 8], [1, 4, 4]])
        pixels = torch.randn(80, 3)
        tower = _Tower()
        result = vision.encode_in_groups(tower, pixels, grid, 32)
        self.assertEqual(tower.patches, [64, 16])
        self.assertTrue(torch.equal(result, _Tower()(pixels, grid)))

    def test_weights_come_from_ram_for_one_forward(self):
        block = nn.Linear(3, 3)
        inputs = torch.randn(2, 3)
        hosted = []

        def pin(tensor):
            hosted.append(tensor.clone())
            return hosted[-1]

        with patch.object(vision, "to_host_mapped", pin):
            vision.stream_from_host([block])
        # Weights that are loaded afterwards go to the copy in RAM.
        block.weight.data.fill_(2.0)
        block.bias.data.fill_(1.0)
        self.assertTrue(bool((hosted[0] == 2.0).all()))
        torch.testing.assert_close(
            block(inputs), 2 * inputs.sum(-1, keepdim=True).expand(-1, 3) + 1
        )
        self.assertEqual(block.weight.data_ptr(), hosted[0].data_ptr())

        with self.assertRaises(RuntimeError):
            block(torch.randn(2, 4))
        self.assertEqual(block.weight.data_ptr(), hosted[0].data_ptr())

    def test_the_stream_of_fp16_blocks_keeps_small_steps(self):
        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = nn.LayerNorm(4)
                self.linear = nn.Linear(4, 4)

            def forward(self, x):
                return x + self.linear(self.norm(x))

        blocks = nn.ModuleList([Block() for _ in range(8)]).half()
        for block in blocks:
            block.linear.weight.data.zero_()
            block.linear.bias.data.fill_(0.1)
        seen = []
        for block in blocks:
            block.linear.register_forward_pre_hook(
                lambda _, args: seen.append(args[0].dtype)
            )
        start = torch.tensor([[700.0, 1.0, 2.0, 3.0]], dtype=torch.float16)
        rounded = nn.Sequential(*blocks)(start)
        self.assertEqual(rounded[0, 0].item(), 700.0)  # 0.1 is lost every time

        vision.keep_stream_in_fp32(blocks, ("norm",))
        result = nn.Sequential(*blocks)(start)
        self.assertEqual(result.dtype, torch.float32)
        torch.testing.assert_close(result, start.float() + 0.8, atol=1e-3, rtol=0)
        self.assertEqual(set(seen), {torch.float16})

    def test_default_limits_yield_to_the_users(self):
        from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor

        image_processor = Qwen2VLImageProcessor(
            patch_size=16, size={"shortest_edge": 65536, "longest_edge": 16777216}
        )

        def limits(image, video):
            processor = object.__new__(QwenVLImageProcessor)
            processor._processor = SimpleNamespace(image_processor=image_processor)
            processor._spatial_merge_size = 2
            processor.image_config, processor.video_config = image, video
            processor._limit_media_size()
            return processor.image_config, processor.video_config

        image, video = limits({}, {})
        self.assertEqual(image, {"max_pixels": 2048 * 32 * 32})
        self.assertEqual(video, {"total_pixels": 8192 * 32 * 32})
        grid = image_processor(
            images=[Image.new("RGB", (3000, 2000))], return_tensors="pt", **image
        )["image_grid_thw"]
        self.assertLessEqual(int(grid.prod()) // 4, 2048)
        self.assertGreater(int(grid.prod()) // 4, 1900)

        own = {"max_pixels": 100000}, {"total_pixels": 200000, "fps": 1}
        self.assertEqual(limits(*own), own)


class TestMemfd(CustomTestCase):
    def test_works_in_a_python_without_memfd_create(self):
        from sglang.srt.layers.moe.paged_experts import store

        with patch.object(store.os, "memfd_create", create=True):
            del store.os.memfd_create
            fd = store._memfd("test")
        os.ftruncate(fd, 4096)
        self.assertEqual(os.fstat(fd).st_size, 4096)
        self.assertFalse(os.get_inheritable(fd))
        os.close(fd)


if __name__ == "__main__":
    unittest.main()
