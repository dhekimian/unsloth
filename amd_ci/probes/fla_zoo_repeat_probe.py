#!/usr/bin/env python3
"""unsloth-zoo vendored fla probe at one state on gfx1151 ROCm. Observes only; JSON via --out.

0. One venv shared by every state (zoo_venv.build_venv): ROCm torch from AMD's gfx1151 index plus the head
   checkout's deps (no transformers override unless --transformers is given).
1. --borrow FILES: test files the PR adds. Where a file is absent at this state it is copied from the head checkout
   (recorded in `borrowed`), so the base runs the PR's own flip tests against the base kernels.
2. pytest, one process per file (zoo_venv.run_pytest_per_file), skips recorded with their reasons.
"""
from __future__ import annotations

import argparse
import json
import shutil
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
    ap.add_argument("--transformers", default = "")
    ap.add_argument("--borrow", nargs = "*", default = [])
    ap.add_argument("--tests", nargs = "+", required = True)
    ap.add_argument("--timeout", type = int, default = 3600)
    ap.add_argument("--repeat", type = int, default = 1)
    ap.add_argument("--python", default = None)  # differential.py passes the job python; the zoo venv is used
    args = ap.parse_args()
    args.out = args.out.resolve()
    out_dir = args.out.parent / f"{args.state}_artifacts"
    out_dir.mkdir(parents = True, exist_ok = True)
    obs: dict = {"state": args.state, "checkout": args.checkout, "tests": args.tests, "borrowed": []}
    obs["git_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd = args.checkout, capture_output = True,
                                     text = True).stdout.strip()

    def dump():
        args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")

    for rel in args.borrow:
        dst, src = Path(args.checkout) / rel, Path(args.head_checkout) / rel
        if not dst.exists() and src.is_file():
            dst.parent.mkdir(parents = True, exist_ok = True)
            shutil.copy(src, dst)
            obs["borrowed"].append(rel)
    obs["venv"] = zoo_venv.build_venv(args.venv.resolve(), args.head_checkout, args.torch, "amd",
                                      args.transformers or None, out_dir)
    dump()
    if obs["venv"].get("error"):
        return 0
    python = obs["venv"]["python"]
    obs["zoo_import"] = zoo_venv.zoo_import(python, args.checkout)
    dump()
    obs["repeats"] = []
    for i in range(args.repeat):  # one fresh pytest process per file per repeat
        obs["repeats"].append(zoo_venv.run_pytest_per_file(python, args.checkout, args.tests, out_dir,
                                                           f"{args.state}_r{i}", args.timeout))
        dump()
    obs["pytest"] = obs["repeats"][0] if obs["repeats"] else {}
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
