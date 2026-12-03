#!/usr/bin/env python3
"""Probe: gfx1151 NF4 2-16 row decode. One state: nf4r_cell.py (kernel arms, accuracy, timing, config sweep)
then nf4r_gen.py twice (A/A, Qwen3-1.7B bnb-4bit generate batch 4 / 8 / 16). Observes only."""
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
TAGS = ("HEADER", "ACC", "ONEHOT", "TIME", "SWEEP", "GEN")


def run_one(args, env, script, extra, tag, out_dir, timeout):
    rec: dict = {"script": script, "tag": tag, "lines": {}}
    try:
        p = subprocess.run([args.python, str(HERE / script), args.checkout, *extra], cwd = str(out_dir),
                           env = env, capture_output = True, text = True, timeout = timeout)
        rec["rc"], out, err = p.returncode, p.stdout or "", p.stderr or ""
    except subprocess.TimeoutExpired as e:
        rec["rc"], err = "timeout", "TimeoutExpired"
        out = e.stdout.decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
    (out_dir / f"{tag}_{args.state}.log").write_text(out + "\n--- stderr ---\n" + err, encoding = "utf-8")
    for line in out.splitlines():
        for t in TAGS:
            if line.startswith(t + " "):
                try:
                    rec["lines"].setdefault(t, []).append(json.loads(line[len(t) + 1:]))
                except Exception:  # noqa: BLE001
                    pass
        if line.strip() == "DONE":
            rec["done"] = True
    rec["stderr_tail"] = err[-3000:]
    return rec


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
    obs: dict = {"state": args.state, "checkout": args.checkout, "runs": []}
    obs["git_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd = args.checkout, capture_output = True,
                                     text = True).stdout.strip()
    env = dict(os.environ)
    env["PYTHONPATH"] = args.checkout + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    for k in ("UNSLOTH_ROCM_NF4_ROWS", "UNSLOTH_ROCM_NF4_ROWS_MIN", "UNSLOTH_DECODE_CUDA_GRAPHS"):
        env.pop(k, None)
    env["NF4R_SWEEP"] = os.environ.get("NF4R_SWEEP", "0")
    env["UNSLOTH_COMPILE_LOCATION"] = str(out_dir / f"compiled_{args.state}")
    obs["runs"].append(run_one(args, env, "nf4r_cell.py", [], "cell", out_dir, 2400))
    args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    for rep in ("a", "b"):
        obs["runs"].append(run_one(args, env, "nf4r_gen.py", ["unsloth/Qwen3-1.7B-bnb-4bit"], f"gen{rep}",
                                   out_dir, 1800))
        args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    obs["pytest"] = run_pytest(args.checkout, ["tests/test_bnb_integration_compile.py", "tests/test_bnb_gemm_4bit_rocm_gate.py", "tests/test_gemv_rows_cap_table.py"], out_dir, args.state,
                               args.python, args.timeout)
    args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
