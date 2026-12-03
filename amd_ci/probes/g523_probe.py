#!/usr/bin/env python3
"""Probe: PR 21130 post-merge check at one state. g523_cell.py (oracle, edge, variants, int32 boundary), then on
Linux g523_train.py at ranks 64 and 128, twice each (A/A, opposite order), then pytest
tests/test_rocm_skinny_linear.py. Observes only; writes JSON to --out."""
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

TAGS = ("HEADER", "ORACLE", "NEG", "EDGE", "VAR", "BIGN", "TRAIN", "GEN")


def run_one(args, env, script, extra, tag, out_dir, timeout):
    rec: dict = {"script": script, "tag": tag, "lines": {}}
    try:
        p = subprocess.run([args.python, str(HERE / script), args.checkout, *extra], cwd = str(out_dir),
                           env = env, capture_output = True, text = True, timeout = timeout,
                           encoding = "utf-8", errors = "replace")
        rec["rc"], out, err = p.returncode, p.stdout or "", p.stderr or ""
    except subprocess.TimeoutExpired as e:
        rec["rc"], err = "timeout", "TimeoutExpired"
        out = e.stdout.decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
    (out_dir / f"{script[:-3]}_{args.state}_{tag}.log").write_text(out + "\n--- stderr ---\n" + err, encoding = "utf-8")
    for line in out.splitlines():
        for t in TAGS:
            if line.startswith(t + " "):
                rec["lines"].setdefault(t, []).append(json.loads(line[len(t) + 1:]))
        if line.strip() == "DONE":
            rec["done"] = True
    rec["stderr_tail"] = err[-2500:]
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--python", default = sys.executable)
    ap.add_argument("--timeout", type = int, default = 1800)
    ap.add_argument("--use-current", action = "store_true", help = "Windows: build the stack into this python")
    ap.add_argument("--zoo-sha", default = None, help = "with --use-current: unsloth-zoo commit first on PYTHONPATH")
    args = ap.parse_args()
    args.out = args.out.resolve()
    out_dir = args.out.parent
    obs: dict = {"state": args.state, "checkout": args.checkout, "os": os.name, "runs": []}
    env = dict(os.environ)
    paths = [args.checkout]
    if args.use_current:
        import argparse as _ap
        from train5_probe import build_env, companion
        b = _ap.Namespace(use_current = True, venv = None, torch_spec = "", torch_index = "",
                          transformers = "5.17.0", trl = "1.15.0", peft = "0.21.3", extra_pip = [],
                          companion_repo = "https://github.com/unslothai/unsloth-zoo",
                          companion_base = args.zoo_sha, companion_head = args.zoo_sha)
        obs["env"] = build_env(b, out_dir)
        args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
        if obs["env"].get("error"):
            return 0
        args.python = obs["env"]["python"]
        paths.append(companion(b, out_dir, "head"))
        env["PYTHONUTF8"] = "1"
        env["UNSLOTH_DISABLE_AUTO_UPDATES"] = "1"
    env["PYTHONPATH"] = os.pathsep.join(paths + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    env["UNSLOTH_ROCM_SKINNY_LINEAR"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env.pop("UNSLOTH_ROCM_SKINNY_LINEAR_CONFIG", None)
    env["UNSLOTH_COMPILE_LOCATION"] = str(out_dir / f"compiled_{args.state}")
    obs["runs"].append(run_one(args, env, "g523_cell.py", [], "cell", out_dir, 2400))
    args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    if os.name != "nt":
        for rep, order in (("a", (64, 128)), ("b", (128, 64))):
            for R in order:
                obs["runs"].append(run_one(args, env, "g523_train.py", [str(R)], f"r{R}{rep}", out_dir, 1500))
                args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    obs["pytest"] = run_pytest(args.checkout, ["tests/test_rocm_skinny_linear.py"], out_dir, args.state,
                               args.python, args.timeout)
    args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
