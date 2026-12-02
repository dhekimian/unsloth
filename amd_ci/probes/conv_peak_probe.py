#!/usr/bin/env python3
"""zoo #3150 follow-up probe, one state: zoo venv (zoo_venv.build_venv), then conv_peak_cell.py twice, each in its
own process: `auto` (the kernel's own autotune) and `forced` (bwd autotuner pinned to one config). Observes only."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import zoo_venv  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--head-checkout", required = True)
    ap.add_argument("--venv", type = Path, required = True)
    ap.add_argument("--torch", default = "torch==2.11.0+rocm7.13.0")
    ap.add_argument("--force-config", default = "32:4")
    ap.add_argument("--repeats", default = "3")
    args = ap.parse_args()
    args.out = args.out.resolve()
    out_dir = args.out.parent / f"{args.state}_artifacts"
    out_dir.mkdir(parents = True, exist_ok = True)
    obs: dict = {"state": args.state, "checkout": args.checkout, "arms": {}}
    obs["git_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd = args.checkout, capture_output = True,
                                     text = True).stdout.strip()

    def dump():
        args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")

    obs["venv"] = zoo_venv.build_venv(args.venv.resolve(), args.head_checkout, args.torch, "amd", None, out_dir)
    dump()
    if obs["venv"].get("error"):
        return 0
    python = obs["venv"]["python"]
    obs["zoo_import"] = zoo_venv.zoo_import(python, args.checkout)
    dump()
    for arm, extra in (("auto", []), ("forced", ["--force-config", args.force_config])):
        obs["arms"][arm] = zoo_venv.run_cell(python, HERE / "conv_peak_cell.py", ["--repeats", args.repeats, *extra],
                                             args.checkout, out_dir, f"{args.state}_{arm}", timeout = 2400)
        dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
