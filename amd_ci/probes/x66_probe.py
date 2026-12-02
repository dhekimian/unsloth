#!/usr/bin/env python3
"""X66: copy share of the unsloth_triton MoE block on gfx1151 (Qwen3-VL-30B-A3B layer dims). Observes only.
Environment as g342_probe (train5_probe.build_env); one pinned unsloth-zoo commit. Runs x66_cell.py twice (A/A) at
the head state only (nothing differs between states: main is measured); the base call builds the environment."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train5_probe import build_env, companion, sh, state_env, tail  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--venv", type = Path, default = None)
    ap.add_argument("--use-current", action = "store_true")
    ap.add_argument("--torch-spec", default = "torch==2.11.0+rocm7.13.0 torchvision==0.26.0+rocm7.13.0")
    ap.add_argument("--torch-index", default = "https://repo.amd.com/rocm/whl/gfx1151/")
    ap.add_argument("--transformers", default = "5.17.0")
    ap.add_argument("--trl", default = "1.15.0")
    ap.add_argument("--peft", default = "0.21.3")
    ap.add_argument("--extra-pip", nargs = "*", default = [])
    ap.add_argument("--companion-repo", default = "https://github.com/unslothai/unsloth-zoo")
    ap.add_argument("--zoo-sha", required = True)
    args = ap.parse_args()
    args.companion_base = args.companion_head = args.zoo_sha
    args.out = args.out.resolve()
    work = args.out.parent
    obs: dict = {"state": args.state, "checkout": args.checkout, "platform": sys.platform}

    def dump():
        args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")

    obs["env"] = build_env(args, work)
    dump()
    if obs["env"].get("error") or args.state != "head":
        obs["note"] = "environment only"
        dump()
        return 0
    py = obs["env"]["python"]
    zoo = companion(args, work, "head")
    out_dir = work / "x66_cells"
    out_dir.mkdir(parents = True, exist_ok = True)
    obs["runs"] = {}
    for name in ("R1", "R2"):
        o, log = out_dir / f"cell_{name}.json", out_dir / f"cell_{name}.log"
        cdir = out_dir / f"run_{name}"
        cdir.mkdir(parents = True, exist_ok = True)
        env = state_env([args.checkout, zoo], {"UNSLOTH_COMPILE_LOCATION": str(cdir / "cc"),
                                              "TORCHINDUCTOR_CACHE_DIR": str(cdir / "inductor")})
        rc = sh([py, "-u", str(HERE / "x66_cell.py"), "--out", str(o)], log, timeout = 2400, env = env, cwd = str(cdir))
        rec: dict = {"rc": rc}
        if o.is_file():
            rec.update(json.loads(o.read_text(encoding = "utf-8")))
        rec["log_tail"] = tail(log, 2500)
        obs["runs"][name] = rec
        dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
