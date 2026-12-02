#!/usr/bin/env python3
"""Probe (G400 Y2, S19-A-1): GGUF grouped tile GEMM on gfx1151 ROCm, one state. Observes only; JSON via --out.

0. Venv (zoo_venv.build_venv, shared by both states): ROCm torch from AMD's gfx1151 index plus the head's deps.
1. g400y2_a1_cell.py, one process per (orientation fwd / dx) x (variant default / warps4): gguf_grouped_mm vs a
   float64 dequant oracle, E=16, Q4_K and Q8_0, many routings. A HIP fault ends only that cell.
2. pytest of --tests, one process per file.
"""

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
    ap.add_argument("--torch-pin", default = "torch==2.11.0+rocm7.13.0")
    ap.add_argument("--torch-index", default = "amd")
    ap.add_argument("--tests", nargs = "*", default = [])
    ap.add_argument("--timeout", type = int, default = 2400)
    args = ap.parse_args()
    args.out = args.out.resolve()
    out_dir = args.out.parent / f"{args.state}_artifacts"
    out_dir.mkdir(parents = True, exist_ok = True)
    obs: dict = {"state": args.state, "checkout": args.checkout, "tests": args.tests}
    obs["git_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd = args.checkout, capture_output = True,
                                     text = True).stdout.strip()
    src = (Path(args.checkout) / "unsloth_zoo/gguf_kernels/triton_kernels.py").read_text(encoding = "utf-8")
    obs["has_scalar_sched"] = "SCALAR_SCHED" in src

    def dump():
        args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")

    obs["venv"] = zoo_venv.build_venv(args.venv.resolve(), args.head_checkout, args.torch_pin, args.torch_index,
                                      None, out_dir)
    dump()
    if obs["venv"].get("error"):
        return 0
    python = obs["venv"]["python"]
    imp = zoo_venv.zoo_import(python, args.checkout)
    obs["unsloth_zoo_file"], obs["unsloth_zoo_import_error"] = imp["file"], imp["error"]
    dump()
    cells: dict = {}
    for variant in ("default", "warps4"):
        for orient in ("fwd", "dx"):
            tag = f"{variant}_{orient}"
            cells[tag] = zoo_venv.run_cell(python, HERE / "g400y2_a1_cell.py", ["--orient", orient, "--variant", variant],
                                           args.checkout, out_dir, tag, timeout = 1500)
            dump()
    obs["cells"] = cells
    if args.tests:
        obs["pytest"] = zoo_venv.run_pytest_per_file(python, args.checkout, args.tests, out_dir, args.state, args.timeout)
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
