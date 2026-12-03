# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""SGLang Diffusion (``sglang serve --model-path <repo>``) over its OpenAI API: openai_engine.EngineBackend with engine
"sglang". Server from its own venv (setup_sglang.py); cache-dit off (SGLANG_CACHE_DIT_ENABLED=0) and
``enable_teacache: false`` per request; batching arm "max1" = ``--batching-max-size 1``, "on" = ``--batching-mode
dynamic --batching-max-size B --batching-delay-ms D``; eager by default (SGLang 0.5.23's own default and its speed
preset), ``--enable-torch-compile`` only for options.engine_compile true (a labelled compiled tier); every component GPU-resident like the other stacks (``--performance-mode speed --offload-during-compile
false``; options.engine_residency "auto" = SGLang's own placement), and a resident launch whose server log still shows
an offloaded / streamed component fails its load (engines.SGLANG_OFFLOAD_RE).
"""

from __future__ import annotations

from .openai_engine import EngineBackend


class SglangDiffusionBackend(EngineBackend):
    name = "sglang_diffusion"
    engine = "sglang"
