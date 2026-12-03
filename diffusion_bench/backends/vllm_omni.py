# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""vLLM-Omni (``vllm serve <repo> --omni``) over its OpenAI API: openai_engine.EngineBackend with engine
"vllm_omni". Server from its own venv (setup_vllm_omni.py); ``--cache-backend none``; batching arm "max1" =
``--max-num-seqs 1``, "on" = ``--max-num-seqs B``; compile unless options.engine_compile is false (``--enforce-eager``).
"""

from __future__ import annotations

from .openai_engine import EngineBackend


class VllmOmniBackend(EngineBackend):
    name = "vllm_omni"
    engine = "vllm_omni"
