#!/usr/bin/env python3
"""G348 X66: Triton expert-bank transpose on gfx1151, unsloth-zoo base vs head (Linux or Windows). Observes only.

Environment: train5_probe.build_env. unsloth: one pinned companion commit, the same at both states.
At the base state only the environment is built. At the head state every arm runs, interleaved, one process each:
  A1 B1 A2 B2 A3 B3 K1   A* = base zoo checkout, B* = head zoo checkout, K = head with UNSLOTH_MOE_TRITON_TRANSPOSE=0
                         (kill switch). A1..A3 spread = the A/A noise.
Each arm: g348_cell.py (block + e2e; B1 also the tile sweep). Then, head only: gate.py (fp64 oracle, bitwise, int64,
compile) and pytest tests/test_moe_weight_transpose.py.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train5_probe import build_env, companion, sh, state_env, tail  # noqa: E402

ARMS = {"A1": ("base", {}), "B1": ("head", {}), "A2": ("base", {}), "B2": ("head", {}), "A3": ("base", {}),
        "B3": ("head", {}), "K1": ("head", {"UNSLOTH_MOE_TRITON_TRANSPOSE": "0"})}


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
    ap.add_argument("--companion-repo", default = "https://github.com/unslothai/unsloth")
    ap.add_argument("--unsloth-sha", required = True)
    ap.add_argument("--arms", default = "A1,B1,A2,B2,A3,B3,K1")
    ap.add_argument("--cell-args", default = "")
    ap.add_argument("--cell-timeout", type = int, default = 2400)
    args = ap.parse_args()
    if bool(args.venv) == bool(args.use_current):
        raise SystemExit("exactly one of --venv / --use-current")
    args.companion_base = args.companion_head = args.unsloth_sha
    args.out = args.out.resolve()
    work = args.out.parent
    obs: dict = {"state": args.state, "checkout": args.checkout, "platform": sys.platform}

    def dump():
        args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")

    def git_head(path):
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd = path, capture_output = True, text = True,
                              encoding = "utf-8").stdout.strip()

    obs["git_head"] = git_head(args.checkout)
    obs["env"] = build_env(args, work)
    dump()
    if obs["env"].get("error") or args.state != "head":
        obs["note"] = "environment only: every arm runs at the head state, interleaved"
        dump()
        return 0
    py = obs["env"]["python"]
    uns = companion(args, work, "head")
    ck = {"head": args.checkout, "base": str(Path(args.checkout).parent / "base")}
    obs["checkouts"] = {**ck, "unsloth": uns}
    obs["base_git_head"] = git_head(ck["base"])
    obs["unsloth_git_head"] = git_head(uns)
    out_dir = work / "g348_cells"
    out_dir.mkdir(parents = True, exist_ok = True)
    obs["arms"] = {}
    for name in [a for a in args.arms.split(",") if a in ARMS]:
        state, extra = ARMS[name]
        o, log = out_dir / f"cell_{name}.json", out_dir / f"cell_{name}.log"
        cdir = out_dir / f"run_{name}"
        cdir.mkdir(parents = True, exist_ok = True)
        env = state_env([ck[state], uns], {"UNSLOTH_COMPILE_LOCATION": str(cdir / "unsloth_compiled_cache"),
                                           "TORCHINDUCTOR_CACHE_DIR": str(cdir / "inductor_cache"), **extra})
        sections = "block,sweep,e2e" if name == "B1" else "block,e2e"
        rc = sh([py, "-u", str(HERE / "g348_cell.py"), "--out", str(o), "--sections", sections,
                 *args.cell_args.split()], log, timeout = args.cell_timeout, env = env, cwd = str(cdir))
        rec: dict = {"rc": rc, "state": state, "extra_env": extra}
        if o.is_file():
            try:
                rec.update(json.loads(o.read_text(encoding = "utf-8")))
            except Exception as e:  # noqa: BLE001
                rec["parse_error"] = repr(e)
        rec["log_tail"] = tail(log, 2500)
        obs["arms"][name] = rec
        dump()
    # Head-only correctness on this GPU: fp64 oracle gate and the unit tests.
    gdir = out_dir / "gate"
    gdir.mkdir(parents = True, exist_ok = True)
    env = state_env([ck["head"], uns], {"UNSLOTH_COMPILE_LOCATION": str(gdir / "unsloth_compiled_cache"),
                                        "TORCHINDUCTOR_CACHE_DIR": str(gdir / "inductor_cache")})
    # Each stage its own process: real dims first (nothing else launched before it), then the kernel checks, then the
    # small dims with the kill switch alone (no new code runs in that process) and with the helper.
    obs["gate_stages"] = {}
    for tag, extra in (("real", ["--parts", "moe", "--dims", "real"]), ("kernel", ["--parts", "kernel,int64,compile"]),
                       ("small_off", ["--parts", "moe", "--dims", "small", "--arms", "0"]),
                       ("small_on", ["--parts", "moe", "--dims", "small", "--arms", "1"])):
        gj, gl = gdir / f"gate_{tag}.json", gdir / f"gate_{tag}.log"
        rc = sh([py, "-u", str(HERE / "g348_gate.py"), "--out", str(gj), *extra], gl, timeout = 1800, env = env,
                cwd = str(gdir))
        g = {"rc": rc, "log_tail": tail(gl, 1500)}
        if gj.is_file():
            g.update(json.loads(gj.read_text(encoding = "utf-8")))
        obs["gate_stages"][tag] = g
        dump()
    junit = gdir / "pytest.xml"
    rc = sh([py, "-m", "pytest", "-q", "-o", "addopts=", "-p", "no:cacheprovider", f"--junitxml={junit}",
             "tests/test_moe_weight_transpose.py"], gdir / "pytest.log", timeout = 900, env = env, cwd = ck["head"])
    obs["pytest"] = {"rc": rc, "log_tail": tail(gdir / "pytest.log", 2500)}
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
