#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""vLLM-Omni for the ``vllm_omni`` backend: its own venv (never Studio's or the baseline UI's), built once
and reused. Thin CLI over engines.ensure("vllm_omni"); pins and the server command line live in engines.ENGINES.

  python diffusion_bench/setup_vllm_omni.py [--dry-run] [--python 3.12]     # build or reuse, print JSON
  python diffusion_bench/setup_vllm_omni.py --command --model <repo> [--batching max1|on]

DIFFUSION_BENCH_VLLM_OMNI_PYTHON reuses an existing engine venv (refused when it is another stack's).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import engines as E  # noqa: E402

ENGINE = "vllm_omni"


def ensure(**kw) -> dict:
    return E.ensure(ENGINE, **kw)


def main() -> int:
    ap = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--python", default = None)
    ap.add_argument("--dry-run", action = "store_true", help = "print the venv path and install commands; build nothing")
    ap.add_argument("--command", action = "store_true", help = "print the server command line instead")
    ap.add_argument("--model", default = None)
    ap.add_argument("--batching", choices = E.BATCHING_ARMS, default = "max1")
    ap.add_argument("--batch-max", type = int, default = E.DEFAULT_BATCH_MAX)
    args = ap.parse_args()
    if args.command:
        if not args.model:
            ap.error("--command needs --model")
        info = E.ensure(ENGINE, python = args.python, dry_run = True)
        argv, env, facts = E.server_command(ENGINE, Path(info["python"]).parent, args.model,
                                            {"http": 30000, "aux1": 30005, "aux2": 30007},
                                            {"engine_batching": args.batching, "batch_max": args.batch_max})
        print(json.dumps({"argv": argv, "env": env, "facts": facts}, indent = 1))
        return 0
    print(json.dumps(ensure(python = args.python, dry_run = args.dry_run), indent = 1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
