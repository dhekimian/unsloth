#!/usr/bin/env python3
"""Probe X46: runs x46_bench.py (torch-only SDPA GQA contiguity timing) at one state. Observes only.

Two configurations, separate processes: default env, and TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1.
The bench does not import unsloth; the state only provides a second independent process replicate.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIGS = {"default": {}, "aotriton_experimental": {"TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL": "1"}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--python", default = sys.executable)
    args = ap.parse_args()
    out_dir = args.out.resolve().parent
    obs: dict = {"state": args.state, "runs": {}}
    for name, extra in CONFIGS.items():
        o = out_dir / f"bench_{args.state}_{name}.json"
        log = out_dir / f"bench_{args.state}_{name}.log"
        env = dict(os.environ)
        env.pop("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", None)
        env.update(extra)
        with open(log, "wb") as fh:
            try:
                rc = subprocess.run([args.python, str(HERE / "x46_bench.py"), "--out", str(o)], env = env,
                                    cwd = str(out_dir), stdout = fh, stderr = subprocess.STDOUT,
                                    timeout = 1500).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        rec: dict = {"rc": rc}
        if o.is_file():
            try:
                rec.update(json.loads(o.read_text(encoding = "utf-8")))
            except Exception as e:  # noqa: BLE001
                rec["parse_error"] = repr(e)
        rec["log_tail"] = log.read_text(encoding = "utf-8", errors = "replace")[-3000:]
        obs["runs"][name] = rec
        args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
