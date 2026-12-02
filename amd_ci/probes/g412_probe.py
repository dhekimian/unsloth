#!/usr/bin/env python3
"""G412: ROCm MoE fallback LDS fitter made arch aware (gfx950 / gfx1250 async copy). On gfx1151 nothing may change:
base (main) vs head (main + fix) must pick the same fallback / disable-autotune configs, run them through the plain
launchers vs fp64 with every compiled kernel inside the card's LDS, and pass the ROCm MoE tests. Observes only.

Per state, each case in its own process with its own HOME (no autotune cache): g412_run.py --configs disable|default at
small (E16 H512 I256 top-4 / top-8) and real (E128 H2048 I768 top-8: gate_up is N 1536 K 2048) dims; then pytest.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train5_probe import build_env, companion, sh, state_env, tail  # noqa: E402

SMALL, REAL = "16,512,256,4", "128,2048,768,8"
CASES = [
    ("disable_small", ["--configs", "disable", "--shape", SMALL]),
    ("default_small", ["--configs", "default", "--shape", SMALL]),
    ("disable_small_k8", ["--configs", "disable", "--shape", "16,512,256,8"]),
    ("disable_real", ["--configs", "disable", "--shape", REAL]),
    ("default_real", ["--configs", "default", "--shape", REAL]),
]
TESTS = ["tests/test_moe_rocm_lds_fit.py", "tests/test_moe_dw_rocm_scalar_row_range.py",
         "tests/test_moe_dw_rocm_lds_fallback.py", "tests/test_moe_rocm_fallback_dw_warps.py",
         "tests/test_moe_fallback_smem.py", "tests/test_moe_fallback_tile_dims.py"]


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
    if bool(args.venv) == bool(args.use_current):
        raise SystemExit("exactly one of --venv / --use-current")
    args.companion_base = args.companion_head = args.zoo_sha
    args.out = args.out.resolve()
    work = args.out.parent
    obs: dict = {"state": args.state, "checkout": args.checkout, "platform": sys.platform}

    def dump():
        args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")

    obs["env"] = build_env(args, work)
    dump()
    if obs["env"].get("error"):
        return 0
    if args.state not in ("base", "head"):
        obs["_skipped"] = ["cases", "pytest"]
        obs["note"] = "only base and head are compared"
        dump()
        return 0
    py = obs["env"]["python"]
    zoo = companion(args, work, args.state)
    obs["zoo"] = zoo
    out_dir = work / f"g412_{args.state}"
    out_dir.mkdir(parents = True, exist_ok = True)
    scratch = work.parent / f"g412_scratch_{args.state}"  # caches stay out of the uploaded artifact
    scratch.mkdir(parents = True, exist_ok = True)

    def run(tag, rargs, timeout = 2400):
        o, log = out_dir / f"{tag}.json", out_dir / f"{tag}.log"
        home = scratch / f"home_{tag}"
        home.mkdir(parents = True, exist_ok = True)
        env = state_env([args.checkout, zoo], {"HOME": str(home), "UNSLOTH_COMPILE_LOCATION": str(home / "ucc"),
                                               "TRITON_CACHE_DIR": str(scratch / "triton_cache")})
        env.pop("UNSLOTH_MOE_DISABLE_AUTOTUNE", None)
        rc = sh([py, "-u", str(HERE / "g412_run.py"), "--out", str(o), *rargs], log, timeout = timeout, env = env,
                cwd = str(home))
        rec: dict = {"rc": rc}
        if o.is_file():
            try:
                rec.update(json.loads(o.read_text(encoding = "utf-8")))
            except Exception as e:  # noqa: BLE001
                rec["parse_error"] = repr(e)
        rec["log_tail"] = tail(log, 2000)
        return rec

    obs["cases"] = {}
    for tag, rargs in CASES:
        obs["cases"][tag] = run(tag, rargs)
        dump()
    junit = out_dir / "pytest.xml"
    (scratch / "home_test").mkdir(parents = True, exist_ok = True)
    env = state_env([args.checkout, zoo], {"HOME": str(scratch / "home_test"),
                                           "TRITON_CACHE_DIR": str(scratch / "triton_cache")})
    present = [t for t in TESTS if (Path(args.checkout) / t).is_file()]
    rc = sh([py, "-m", "pytest", "-q", "-rfEs", "-o", "addopts=", "-p", "no:cacheprovider", f"--junitxml={junit}",
             *present], out_dir / "pytest.log", timeout = 2400, env = env, cwd = args.checkout)
    obs["pytest"] = {"rc": rc, "tests": present, "log_tail": tail(out_dir / "pytest.log", 4000)}
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
