#!/usr/bin/env python3
"""G385: MoE fallback / UNSLOTH_MOE_DISABLE_AUTOTUNE dW num_warps on gfx1151, base vs head. Observes only; JSON to --out.

Per state, each case in its own process with its own HOME (no autotune cache):
  g377_run.py --configs disable|default at small dims (correctness, compiled LDS) and real dims (E128 H2048 I768,
  --time, 2 rounds): the state's own picks through the plain launchers vs fp64;
  g385_sweep.py: the state's fallback tiles at num_warps 8 vs 4 for fwd / dX / dW (A/A w8a vs w8b, fp64 parity).
Head only: pytest of the MoE fallback tests.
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
]
TIMED = [
    ("disable_real", ["--configs", "disable", "--shape", REAL, "--time"]),
    ("default_real", ["--configs", "default", "--shape", REAL, "--time"]),
]
TESTS = ["tests/test_moe_rocm_lds_fit.py", "tests/test_moe_fallback_smem.py", "tests/test_moe_fallback_tile_dims.py",
         "tests/test_moe_dw_rocm_lds_fallback.py", "tests/test_moe_rocm_fallback_dw_warps.py",
         "tests/test_moe_autotune_operand_device.py"]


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
    ap.add_argument("--rounds", type = int, default = 2)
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
        obs["_skipped"] = ["cases", "timed"]
        obs["note"] = "only base and head are compared"
        dump()
        return 0
    py = obs["env"]["python"]
    zoo = companion(args, work, args.state)
    obs["zoo"] = zoo
    out_dir = work / f"g385_{args.state}"
    out_dir.mkdir(parents = True, exist_ok = True)
    scratch = work.parent / f"g385_scratch_{args.state}"  # caches stay out of the uploaded artifact
    scratch.mkdir(parents = True, exist_ok = True)

    def run(tag, rargs, timeout = 2400, script = "g377_run.py", extra = None):
        o, log = out_dir / f"{tag}.json", out_dir / f"{tag}.log"
        home = scratch / f"home_{tag}"
        home.mkdir(parents = True, exist_ok = True)
        env = state_env([args.checkout, zoo], {"HOME": str(home), "UNSLOTH_COMPILE_LOCATION": str(home / "ucc"),
                                               "TRITON_CACHE_DIR": str(scratch / "triton_cache"), **(extra or {})})
        env.pop("UNSLOTH_MOE_DISABLE_AUTOTUNE", None)
        rc = sh([py, "-u", str(HERE / script), "--out", str(o), *rargs], log, timeout = timeout, env = env,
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
    obs["timed"] = {}
    for rnd in range(1, args.rounds + 1):
        for tag, rargs in TIMED:
            obs["timed"][f"{tag}_{rnd}"] = run(f"{tag}_{rnd}", rargs, timeout = 3600)
            dump()
    # One process per (shape, source, kinds): a fault in one cannot poison the next measurement.
    obs["sweep"] = {"runs": [], "parts": {}}
    for shape in ("16,512,256,4", "128,2048,768,8", "32,2880,2880,4"):
        for source in ("heuristic", "default"):
            for kinds in (("dW", "fwd", "dX") if shape == REAL else ("dW",)):
                tag = f"sweep_{shape.replace(',', '_')}_{source}_{kinds}"
                r = run(tag, ["--shapes", shape, "--sources", source, "--kinds", kinds], timeout = 2400,
                        script = "g385_sweep.py")
                obs["sweep"]["runs"] += r.pop("runs", None) or []
                obs["sweep"]["parts"][tag] = {k: r.get(k) for k in ("rc", "phase", "error", "log_tail")}
                obs["sweep"].setdefault("env", r.get("env"))
                dump()
    parts = obs["sweep"]["parts"].values()
    obs["sweep"]["phase"] = "done" if all(p.get("phase") == "done" for p in parts) else "part_failed"
    # Launch replays, every output vs fp64: the base default dW tile at 8 warps faulted inside a long mixed sequence.
    G, D8, D4, H4 = "16,512,256,4", "dW:64,128,64,3,8", "dW:64,128,64,3,4", "dW:64,64,128,3,4"
    seq = ";".join(["fwd:64,64,128,3,8:3:bench", "fwd:64,64,128,3,4:3:bench", "dX:64,64,128,3,8:3:bench",
                    "dX:64,64,128,3,4:3:bench", "dW:64,64,128,3,8:3:bench", "dW:64,64,128,3,4:3:bench",
                    "fwd:128,128,64,3,8:3:bench", "fwd:128,128,64,3,4:3:bench", "dX:64,128,64,3,8:3:bench",
                    "dX:64,128,64,3,4:3:bench", f"{D8}:20:bench", f"{D4}:20:bench"])
    replays = [
        ("default_dw_w8_alone", ["--shape", G, "--steps", f"{D8}:50;{D8}:5:bench"], {}),
        ("default_dw_w4_alone", ["--shape", G, "--steps", f"{D4}:50;{D4}:5:bench"], {}),
        ("heur_dw_w4_then_default_dw_w8", ["--shape", G, "--steps", f"{H4}:20:bench;{D8}:20:bench"], {}),
        ("sweep_sequence", ["--shape", G, "--steps", seq], {}),
        ("sweep_sequence_serialized", ["--shape", G, "--steps", seq], {"AMD_SERIALIZE_KERNEL": "3"}),
        ("default_dw_w8_real", ["--shape", REAL, "--steps", f"{D8}:10;{D8}:3:bench"], {}),
        ("default_dw_w4_real", ["--shape", REAL, "--steps", f"{D4}:10;{D4}:3:bench"], {}),
        ("default_dw_w8_down_small", ["--shape", G, "--gemm", "down", "--steps", f"{D8}:30;{D8}:3:bench"], {}),
    ]
    obs["replay"] = {}
    for tag, rargs, extra in replays:
        obs["replay"][tag] = run(f"replay_{tag}", rargs, timeout = 1800, script = "g385_dwrepro.py", extra = extra)
        dump()
    if args.state == "head":
        junit = out_dir / "pytest.xml"
        (scratch / "home_test").mkdir(parents = True, exist_ok = True)
        env = state_env([args.checkout, zoo], {"HOME": str(scratch / "home_test"),
                                               "TRITON_CACHE_DIR": str(scratch / "triton_cache")})
        rc = sh([py, "-m", "pytest", "-q", "-o", "addopts=", "-p", "no:cacheprovider", f"--junitxml={junit}", *TESTS],
                out_dir / "pytest.log", timeout = 1800, env = env, cwd = args.checkout)
        obs["pytest"] = {"rc": rc, "log_tail": tail(out_dir / "pytest.log", 3000)}
        dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
