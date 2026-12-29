from __future__ import annotations

import logging
from typing import Any

from sglang.srt.arg_groups.model_override_base import model_config_of, resolving_view
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.configs.inkling2_gguf import MODEL_TYPE
from sglang.srt.model_executor.cuda_graph_config import Backend, Phase, with_phase

logger = logging.getLogger(__name__)


def disable_inkling2_gguf_prefill_cuda_graph(server_args: Any) -> None:
    """The grouped expert kernels size their launches from the routes, which they
    read on the host: not capturable."""
    if model_config_of(server_args).hf_text_config.model_type != MODEL_TYPE:
        return
    cfg = resolving_view(server_args)
    if cfg.cuda_graph_config.prefill.backend == Backend.DISABLED:
        return
    logger.info("Inkling 2 GGUF: prefill CUDA graph disabled.")
    declare_resolution(
        server_args,
        "disable_inkling2_gguf_prefill_cuda_graph",
        cuda_graph_config=with_phase(
            cfg.cuda_graph_config, Phase.PREFILL, backend=Backend.DISABLED
        ),
    )
