#!/usr/bin/env python3
"""G543 probe: one unsloth-zoo state on gfx1151 Linux. Observes only; JSON via --out.

0. One venv shared by both states (zoo_venv.build_venv: ROCm torch from AMD's gfx1151 index + head deps).
1. Environment record, unsloth_zoo import location.
2. pytest per file: the strided-bias test, the ROCm route test, the whole GGUF kernel suite of this state, and the
   head's new one-row every-dtype GEMV test (copied into this checkout as tests/test_g543_head_gemv.py, so the base
   runs the same test against its own kernels).
3. g543_gemv_diag.py: the exact failing case vs an fp64 CPU oracle (per-column errors) and a sweep of
   gemv_kernel over format x dtype x shape x {split, flat} layout.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import zoo_venv  # noqa: E402

ENV = ("import json, torch\n"
       "try:\n    import triton; tv = triton.__version__\nexcept Exception as e:\n    tv = None\n"
       "print('AMDCI' + json.dumps({'torch': torch.__version__, 'hip': torch.version.hip, 'cuda_available': torch.cuda.is_available(),"
       " 'device': torch.cuda.get_device_name() if torch.cuda.is_available() else None,"
       " 'arch': getattr(torch.cuda.get_device_properties(0), 'gcnArchName', None) if torch.cuda.is_available() else None,"
       " 'triton': tv}))\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--head-checkout", required = True)
    ap.add_argument("--venv", type = Path, default = None)
    ap.add_argument("--torch", default = "torch==2.11.0+rocm7.13.0")
    ap.add_argument("--transformers", default = "5.22.1")
    ap.add_argument("--tests", nargs = "*", default = [])
    ap.add_argument("--timeout", type = int, default = 3600)
    args = ap.parse_args()
    args.out = args.out.resolve()
    out_dir = args.out.parent / f"{args.state}_artifacts"
    out_dir.mkdir(parents = True, exist_ok = True)
    obs: dict = {"state": args.state, "checkout": args.checkout}
    obs["git_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd = args.checkout, capture_output = True,
                                     text = True).stdout.strip()

    def dump():
        args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")

    venv = args.venv or (args.out.parent / "g543_venv")
    obs["venv"] = zoo_venv.build_venv(venv.resolve(), args.head_checkout, args.torch, "amd", args.transformers, out_dir)
    python = obs["venv"].get("python")
    dump()
    if obs["venv"].get("error"):
        return 0
    p = subprocess.run([python, "-c", ENV], capture_output = True, text = True)
    line = next((ln for ln in (p.stdout or "").splitlines() if ln.startswith("AMDCI")), None)
    obs["env"] = json.loads(line[5:]) if line else {"error": (p.stderr or "")[-1500:]}
    obs["zoo_import"] = zoo_venv.zoo_import(python, args.checkout)
    dump()
    # head's new GEMV test, run against this state's kernels
    src = Path(args.head_checkout) / "tests" / "test_gguf_kernels.py"
    dst = Path(args.checkout) / "tests" / "test_g543_head_gemv.py"
    if src.is_file() and not dst.exists():
        shutil.copyfile(src, dst)
    tests = ["tests/test_gguf_linear_strided_bias.py", "tests/test_gguf_kernels_rocm_routes.py",
             "tests/test_g543_head_gemv.py::test_gemv_vs_fp64_every_dtype", "tests/test_gguf_kernels.py"]
    obs["pytest"] = zoo_venv.run_pytest_per_file(python, args.checkout, tests, out_dir, args.state, args.timeout)
    dump()
    diag_out = out_dir / f"diag_{args.state}.json"
    log = out_dir / f"diag_{args.state}.log"
    rc = zoo_venv.sh([python, "-u", str(HERE / "g543_gemv_diag.py"), args.checkout, str(diag_out)], log,
                     timeout = 2400, env = zoo_venv.state_env(args.checkout), cwd = args.checkout)
    obs["diag_rc"] = rc
    if diag_out.is_file():
        obs["diag"] = json.loads(diag_out.read_text(encoding = "utf-8"))
    obs["diag_log_tail"] = log.read_text(encoding = "utf-8", errors = "replace")[-2500:] if log.is_file() else ""
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
