from __future__ import annotations

import logging
from typing import Any

from sglang.srt.arg_groups.model_override_base import model_config_of, resolving_view
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.configs.nemochonk import MODEL_TYPE
from sglang.srt.model_executor.cuda_graph_config import Backend, Phase, with_phase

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
    if cfg.speculative_algorithm in ("NEXTN", "EAGLE"):
        defaults.update(_mtp_defaults(cfg))
    if defaults:
        declare_resolution(server_args, "nemochonk_launch_defaults", **defaults)
        logger.info("NemoChonk launch defaults: %s", defaults)


def _mtp_defaults(cfg: Any) -> dict:
    """One draft token a step: the merged kernels take a verify step of two tokens."""
    if cfg.speculative_draft_model_path is None:
        raise ValueError(
            "NemoChonk's MTP head is a GGUF of its own: pass it as "
            "--speculative-draft-model-path."
        )
    defaults = {}
    if cfg.speculative_moe_runner_backend is None:
        defaults["speculative_moe_runner_backend"] = "triton"
    if (
        cfg.speculative_num_steps is None
        and cfg.speculative_eagle_topk is None
        and cfg.speculative_num_draft_tokens is None
    ):
        defaults.update(
            speculative_num_steps=1,
            speculative_eagle_topk=1,
            speculative_num_draft_tokens=2,
        )
    return defaults


def disable_nemochonk_prefill_cuda_graph(server_args: Any) -> None:
    """Without MMQ expert kernels (Pascal), a prompt's experts run one by one over
    the tokens each received, which reads the routes on the host: not capturable."""
    from sglang.srt.pascal import is_pascal

    if not is_pascal():
        return
    if model_config_of(server_args).hf_text_config.model_type != MODEL_TYPE:
        return
    cfg = resolving_view(server_args)
    if cfg.cuda_graph_config.prefill.backend == Backend.DISABLED:
        return
    logger.info("NemoChonk on Pascal: prefill CUDA graph disabled.")
    declare_resolution(
        server_args,
        "disable_nemochonk_prefill_cuda_graph",
        cuda_graph_config=with_phase(
            cfg.cuda_graph_config, Phase.PREFILL, backend=Backend.DISABLED
        ),
    )
