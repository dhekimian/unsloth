#!/usr/bin/env python3
"""Probe for unsloth-zoo PR 3244 (Triton fused-linear entropy with a -inf head bias) on gfx1151 ROCm, one state.
Observes only; JSON via --out. Venv from zoo_venv (ROCm torch + the head's deps); pytest per file; then the
-inf bias cell (zoo3244_arm_probe.py neginf: entropy / logp / grads vs fp64, Triton engagement counted)."""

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
    ap.add_argument("--tests", nargs = "+", required = True)
    ap.add_argument("--timeout", type = int, default = 3600)
    args = ap.parse_args()
    args.out = args.out.resolve()
    out_dir = args.out.parent / f"{args.state}_artifacts"
    out_dir.mkdir(parents = True, exist_ok = True)
    obs: dict = {"state": args.state, "checkout": args.checkout, "tests": args.tests}
    obs["git_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd = args.checkout, capture_output = True,
                                     text = True).stdout.strip()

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
    prefix = out_dir / "neginf"
    log = out_dir / "neginf.log"
    rc = zoo_venv.sh([python, "-u", str(HERE / "zoo3244_arm_probe.py"), args.checkout, "neginf", str(prefix)], log,
                     timeout = 1800, env = zoo_venv.state_env(args.checkout), cwd = args.checkout)
    cell: dict = {"rc": rc}
    f = Path(str(prefix) + ".json")
    if f.is_file():
        cell.update(json.loads(f.read_text(encoding = "utf-8")))
    cell["log_tail"] = log.read_text(encoding = "utf-8", errors = "replace")[-2500:] if log.is_file() else ""
    obs["neginf"] = cell
    dump()
    obs["pytest"] = zoo_venv.run_pytest_per_file(python, args.checkout, args.tests, out_dir, args.state, args.timeout)
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
