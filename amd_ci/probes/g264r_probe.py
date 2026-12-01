#!/usr/bin/env python3
"""G264 restore: after a default hipBLASLt switch for LoRA, a later full-finetune prepare in the same process must get
rocBLAS back (base = PR head 737467b, head = + restore fix). Observes only; JSON via --out."""
from __future__ import annotations
import argparse, json, os, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import g264_probe as g

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True); ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path); ap.add_argument("--venv", type = Path, required = True)
    ap.add_argument("--torch-spec", default = "torch==2.11.0+rocm7.13.0")
    ap.add_argument("--torch-index", default = "https://repo.amd.com/rocm/whl/gfx1151/")
    ap.add_argument("--transformers", default = "5.24.0"); ap.add_argument("--trl", default = "1.18.0")
    ap.add_argument("--peft", default = "0.21.3")
    args = ap.parse_args()
    args.out = args.out.resolve()
    d = args.out.parent / f"g264r_{args.state}"; d.mkdir(parents = True, exist_ok = True)
    obs = {"state": args.state, "checkout": args.checkout}
    dump = lambda: args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    obs["git_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd = args.checkout, capture_output = True, text = True).stdout.strip()
    if args.state not in ("base", "head"):
        obs["_skipped"] = ["only base and head are compared"]; dump(); return 0
    obs["env"] = g.build_env(args.venv, args.torch_spec, args.torch_index, args, d / "env_build.log"); dump()
    if obs["env"].get("error"):
        return 0
    env = {k: v for k, v in os.environ.items() if k not in g.CLEAR}
    env.update({"PYTHONPATH": args.checkout, "UNSLOTH_IS_PRESENT": "1", "PYTHONIOENCODING": "utf-8",
                "HF_HUB_OFFLINE": "1", "UNSLOTH_DISABLE_AUTO_UPDATES": "1"})
    o = d / "child.json"
    rc = g.sh([obs["env"]["python"], "-u", str(HERE / "g264r_child.py"), "--out", str(o)], d / "child.log", timeout = 1800,
              env = env, cwd = str(d))
    obs["child"] = g.load(o) if o.is_file() else {"missing_output": True, "log_tail": g.tail(d / "child.log")}
    obs["child"]["rc"] = rc
    dump(); return 0

if __name__ == "__main__":
    sys.exit(main())
