from __future__ import annotations

import logging
from typing import Any

from sglang.srt.arg_groups.model_override_base import model_config_of, resolving_view
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.configs.nemochonk import MODEL_TYPE

logger = logging.getLogger(__name__)


def apply_nemochonk_launch_defaults(server_args: Any) -> None:
    """The backends that run NemoChonk; explicit flags take precedence."""
    if model_config_of(server_args).hf_text_config.model_type != MODEL_TYPE:
        return
    cfg = resolving_view(server_args)
    defaults = {}
    if cfg.moe_runner_backend == "auto":
        # The experts' soft-clamped squared ReLU
        defaults["moe_runner_backend"] = "triton"
    if cfg.attention_backend is None:
        # The token-sparse MQA
        defaults["attention_backend"] = "triton"
    if defaults:
        declare_resolution(server_args, "nemochonk_launch_defaults", **defaults)
        logger.info("NemoChonk launch defaults: %s", defaults)
