"""Vision towers on 16 GB cards that a language model already fills."""

from __future__ import annotations

from typing import Any, Dict, Iterable, Iterator, List

import torch
from torch import nn

from sglang.srt.pascal.host_experts import to_host_mapped

# Patches that go through the tower together. Its peak memory grows with them
# (33 KiB a patch for Qwen4's), its attention time with the square of one image's.
MAX_PATCHES = 8192
# Default limits, in tokens, for one image and for all frames of one video. A P100
# reads 2,048 tokens in about 4 s; the models' own limits are 8 and 14 times higher.
IMAGE_TOKENS = 2048
VIDEO_TOKENS = 8192


def stream_from_host(blocks: Iterable[nn.Module]) -> None:
    """Keep each block's weights in pinned RAM, and in VRAM only while it runs.

    Call it on an empty tower: weights loaded later land in RAM. A tower only runs
    for an image, while the text model gains speed from every free MiB."""
    for block in blocks:
        _stream_block(block)
    torch.cuda.empty_cache()


def _stream_block(block: nn.Module) -> None:
    params = list(block.parameters())
    hosted = [to_host_mapped(param.data) for param in params]

    def restore(*_):
        for param, host in zip(params, hosted):
            param.data = host

    def fetch(*_):
        for param, host in zip(params, hosted):
            param.data = host.clone()

    restore()
    block.register_forward_pre_hook(fetch)
    block.register_forward_hook(restore, always_call=True)


def keep_stream_in_fp32(blocks: Iterable[nn.Module], norms: Iterable[str]) -> None:
    """Add up the outputs of fp16 blocks in fp32.

    A few features of a vision tower grow to several hundred, where fp16 steps are 0.25
    to 0.5, and every block rounds them again. ``norms`` names the norms at the entry of
    a block's branches: they read the fp32 stream and hand the branch its own dtype. Call
    this on an empty tower, before ``stream_from_host``."""
    for block in blocks:
        for name in norms:
            read_in_fp32(getattr(block, name))
        block.register_forward_pre_hook(lambda _, args: (args[0].float(), *args[1:]))


def read_in_fp32(norm: nn.Module) -> None:
    """Let ``norm`` take fp32 and return the dtype that it was built in."""
    dtype = next(norm.parameters()).dtype
    norm.float()
    norm.register_forward_hook(lambda _, args, output: output.to(dtype))


def _groups(grid_thw: List[List[int]], max_patches: int) -> Iterator[List[List[int]]]:
    """Split ``(frames, height, width)`` rows into lists of at most ``max_patches``
    patches. A frame is never split: its patches attend to each other."""
    group, room = [], max_patches
    for frames, height, width in grid_thw:
        size = height * width
        while frames:
            fit = min(frames, max(room, 0) // size)  # a frame may exceed the limit
            if not fit and not group:
                fit = 1
            if fit:
                group.append([fit, height, width])
                room -= fit * size
                frames -= fit
            if frames:
                yield group
                group, room = [], max_patches
    if group:
        yield group


def encode_in_groups(
    visual: nn.Module,
    pixel_values: torch.Tensor,
    grid_thw: torch.Tensor,
    max_patches: int = MAX_PATCHES,
) -> torch.Tensor:
    """``visual(pixel_values, grid_thw)`` for a tower whose frames are independent
    of each other, a bounded number of patches at a time."""
    features, start = [], 0
    for group in _groups(grid_thw.tolist(), max_patches):
        grid = torch.tensor(group, dtype=grid_thw.dtype, device=grid_thw.device)
        end = start + sum(t * h * w for t, h, w in group)
        features.append(visual(pixel_values[start:end], grid_thw=grid))
        start = end
    return torch.cat(features)


def encode_without_padding(
    tower: nn.Module,
    pixel_values: torch.Tensor,
    position_ids: torch.Tensor,
    max_patches: int = MAX_PATCHES,
) -> List[torch.Tensor]:
    """The tokens of each row of a Gemma 4 batch, whose processor pads every image to
    the largest size with patches at position -1. Attention time grows with the square
    of the patches, so rows go through the tower at their own size, and rows of one size
    (the frames of a video) go together."""
    sizes = (position_ids[..., 0] >= 0).sum(-1).tolist()
    position_ids = position_ids.to(pixel_values.device)
    tokens, start = [], 0
    while start < len(sizes):
        size, end = sizes[start], start + 1
        while (
            end < len(sizes)
            and sizes[end] == size
            and (end + 1 - start) * size <= max_patches
        ):
            end += 1
        rows = slice(start, end)
        encoded, _ = tower(
            pixel_values[rows, :size], position_ids[rows, :size], padded=False
        )
        tokens.extend(encoded)
        start = end
    return tokens


def media_defaults(token_pixels: int) -> Dict[str, Dict[str, Any]]:
    """Pixel limits for ``--mm-process-config``, given the pixels one token covers."""
    return {
        "image": {"max_pixels": IMAGE_TOKENS * token_pixels},
        "video": {"total_pixels": VIDEO_TOKENS * token_pixels},
    }
