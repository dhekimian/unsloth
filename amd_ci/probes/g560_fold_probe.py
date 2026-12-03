#!/usr/bin/env python3
"""G560 probe: unsloth-zoo tests/test_packed_experts_moe.py at one state on gfx1151, run twice: default policy and
UNSLOTH_MOE_GROUPED_TRITON=1 (Triton grouped GEMM for every class, so the dense arm folds the LoRA into its base GEMM).
Observes only; JSON via --out."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import zoo_venv  # noqa: E402

FOLD_CHECK = (
    "import json, torch\n"
    "import unsloth_zoo.temporary_patches.moe_utils as mu\n"
    "i = torch.cuda.current_device()\n"
    "print('AMDCI' + json.dumps({k: mu._triton_grouped_mm_max_rows(i, k) for k in ('lora', 'many', 'few')}))\n"
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--head-checkout", required = True)
    ap.add_argument("--venv", type = Path, required = True)
    ap.add_argument("--torch", default = "torch==2.11.0+rocm7.13.0")
    ap.add_argument("--tests", nargs = "+", default = ["tests/test_packed_experts_moe.py"])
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

    obs["venv"] = zoo_venv.build_venv(args.venv.resolve(), args.head_checkout, args.torch, "amd", None, out_dir)
    dump()
    if obs["venv"].get("error"):
        return 0
    python = obs["venv"]["python"]
    obs["zoo_import"] = zoo_venv.zoo_import(python, args.checkout)
    dump()
    for arm, extra in (("default", {}), ("forced", {"UNSLOTH_MOE_GROUPED_TRITON": "1"})):
        saved = {k: os.environ.get(k) for k in ("UNSLOTH_MOE_GROUPED_TRITON", "UNSLOTH_MOE_LORA_FOLD")}
        os.environ.pop("UNSLOTH_MOE_LORA_FOLD", None)
        os.environ.pop("UNSLOTH_MOE_GROUPED_TRITON", None)
        os.environ.update(extra)
        try:
            p = subprocess.run([python, "-c", FOLD_CHECK], cwd = args.checkout, env = zoo_venv.state_env(args.checkout),
                               capture_output = True, text = True, timeout = 900)
            line = next((ln for ln in (p.stdout or "").splitlines() if ln.startswith("AMDCI")), None)
            obs[f"policy_{arm}"] = json.loads(line[5:]) if line else {"error": (p.stdout + p.stderr)[-1500:]}
            obs[f"pytest_{arm}"] = zoo_venv.run_pytest_per_file(python, args.checkout, args.tests, out_dir,
                                                                f"{args.state}_{arm}", args.timeout)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
