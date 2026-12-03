#!/usr/bin/env python3
"""Probe: ROCm split-K skinny decode linear LoRA placement (per split vs after the reduction), one state.
Observes only: runs rsl22_cell.py on the state's checkout (edge cases, accuracy vs fp64, decode-step timing)
and pytest tests/test_rocm_skinny_linear.py."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pr13383_probe import run_pytest  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--python", default = sys.executable)
    ap.add_argument("--timeout", type = int, default = 1800)
    args = ap.parse_args()
    args.out = args.out.resolve()
    out_dir = args.out.parent
    obs: dict = {"state": args.state, "checkout": args.checkout}
    obs["git_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd = args.checkout,
                                     capture_output = True, text = True).stdout.strip()
    env = dict(os.environ)
    env["PYTHONPATH"] = args.checkout + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["UNSLOTH_ROCM_SKINNY_LINEAR"] = "1"
    env.pop("UNSLOTH_ROCM_SKINNY_LINEAR_CONFIG", None)
    env["TRITON_CACHE_DIR"] = str(out_dir / f"triton_cache_{args.state}")
    run: dict = {"edge": [], "acc": [], "step": [], "proj": [], "eager": []}
    try:
        p = subprocess.run([args.python, str(HERE / "rsl22_cell.py"), args.checkout], cwd = str(out_dir),
                           env = env, capture_output = True, text = True, timeout = 2400)
        run["rc"], out, err = p.returncode, p.stdout or "", p.stderr or ""
    except subprocess.TimeoutExpired as e:
        run["rc"], err = "timeout", "TimeoutExpired"
        out = e.stdout.decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
    (out_dir / f"cell_{args.state}.log").write_text(out + "\n--- stderr ---\n" + err, encoding = "utf-8")
    for line in out.splitlines():
        for tag, key in (("EDGE ", "edge"), ("ACC ", "acc"), ("STEP ", "step"), ("PROJ ", "proj"), ("EAGER ", "eager")):
            if line.startswith(tag):
                run[key].append(json.loads(line[len(tag):]))
        if line.startswith("HEADER "):
            run["header"] = json.loads(line[len("HEADER "):])
        if line.strip() == "DONE":
            run["done"] = True
    run["stderr_tail"] = err[-3000:]
    obs["run"] = run
    args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    obs["pytest"] = run_pytest(args.checkout, ["tests/test_rocm_skinny_linear.py"], out_dir, args.state,
                               args.python, args.timeout)
    args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
