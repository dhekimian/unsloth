#!/usr/bin/env python3
"""G356: unsloth MoE kernel auto-tuning crash on gfx1151 (illegal memory access at small dims), base vs head of an
unsloth change. Observes only; JSON to --out.

Environment: train5_probe.build_env (ROCm torch from AMD's gfx1151 index); unsloth-zoo pinned (companion), the same
at both states. Per state, each in its own process (a crash poisons the HIP context), with its own HOME so the
on-disk autotune cache never answers:
  repro_<tag>: g356_repro.py, i.e. autotune_cache._run_moe_autotuning at one shape, then the picked configs vs fp64.
  stress_<tag>: (--stress-states, in parallel) g356_dwstress.py, the per-expert and legacy dW kernels at every config
               (stages 1-5) over many routings vs fp64; a context-killing launch is recorded as a crash.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train5_probe import build_env, companion, sh, state_env, tail  # noqa: E402

REPROS = {
    "small_k4": (["--shape", "16,512,256,4"], {}),
    "small_k4_r2": (["--shape", "16,512,256,4"], {}),
    "small_k8": (["--shape", "16,512,256,8"], {}),
    "e128_small": (["--shape", "128,512,256,8"], {}),
    "real": (["--shape", "128,2048,768,8"], {}),
}
# dW stress (g356_dwstress.py), head only: the per-expert dW kernel with the head's ROCm flag, small dims.
SMALL = ["--kernels", "dW", "--reps", "5", "--seeds", "6", "--scalar-row-range"]
STRESS = {
    "x_head": (["--permute", "x", *SMALL], {}),
    "y_head": (["--permute", "y", *SMALL], {}),
    "none_head": (["--permute", "none", *SMALL], {}),
}
# dW time, real dims, both states: (tag, kernels, extra args, env)
TIMES = [
    ("per_expert", "per_expert", [], {}),
]
TESTS = ["tests/test_moe_dw_rocm_scalar_row_range.py", "tests/test_moe_dw_per_expert.py",
         "tests/test_moe_dw_rocm_lds_fallback.py"]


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
    ap.add_argument("--repros", default = ",".join(REPROS))
    ap.add_argument("--stress", default = ",".join(STRESS))
    ap.add_argument("--stress-states", default = "head")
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
        obs["_skipped"] = ["repro", "stress"]
        obs["note"] = "only base and head are compared"
        dump()
        return 0
    py = obs["env"]["python"]
    zoo = companion(args, work, args.state)
    obs["zoo"] = zoo
    out_dir = work / f"g356_{args.state}"
    out_dir.mkdir(parents = True, exist_ok = True)
    scratch = work.parent / f"g356_scratch_{args.state}"  # caches stay out of the uploaded artifact
    scratch.mkdir(parents = True, exist_ok = True)
    obs["repro"] = {}
    for tag in [t for t in args.repros.split(",") if t in REPROS]:
        o, log = out_dir / f"repro_{tag}.json", out_dir / f"repro_{tag}.log"
        home = scratch / f"home_{tag}"
        home.mkdir(parents = True, exist_ok = True)
        rargs, renv = REPROS[tag]
        env = state_env([args.checkout, zoo], {"HOME": str(home), "UNSLOTH_COMPILE_LOCATION": str(home / "ucc"),
                                               "TRITON_CACHE_DIR": str(scratch / "triton_cache"), **renv})
        rc = sh([py, "-u", str(HERE / "g356_repro.py"), "--out", str(o), *rargs], log, timeout = 2400,
                env = env, cwd = str(home))
        rec: dict = {"rc": rc}
        if o.is_file():
            try:
                rec.update(json.loads(o.read_text(encoding = "utf-8")))
            except Exception as e:  # noqa: BLE001
                rec["parse_error"] = repr(e)
        rec["log_tail"] = tail(log, 2500)
        obs["repro"][tag] = rec
        dump()
    if True:
        # dW kernel time, real dims: one process per kernel and round set (a faulting kernel cannot take the other's
        # numbers with it), alternating legacy / per-expert.
        (scratch / "home_time").mkdir(parents = True, exist_ok = True)
        env = state_env([args.checkout, zoo], {"HOME": str(scratch / "home_time"),
                                               "TRITON_CACHE_DIR": str(scratch / "triton_cache")})
        obs["dwtime"] = {}
        for rnd in (1, 2, 3):
            for name, kern, targs, tenv in TIMES:
                tag = f"{name}_{rnd}"
                o, log = out_dir / f"dwtime_{tag}.json", out_dir / f"dwtime_{tag}.log"
                env = state_env([args.checkout, zoo], {"HOME": str(scratch / "home_time"),
                                                       "TRITON_CACHE_DIR": str(scratch / "triton_cache"), **tenv})
                rc = sh([py, "-u", str(HERE / "g356_dwtime.py"), "--out", str(o), "--kernels", kern, "--rounds", "3",
                         "--repo", args.checkout, *targs], log, timeout = 3600, env = env, cwd = str(out_dir))
                rec = {"rc": rc, "log_tail": tail(log, 800)}
                if o.is_file():
                    rec.update(json.loads(o.read_text(encoding = "utf-8")))
                obs["dwtime"][tag] = rec
                dump()
    if args.state == "head":
        junit = out_dir / "pytest.xml"
        env = state_env([args.checkout, zoo], {"HOME": str(scratch / "home_test"),
                                               "TRITON_CACHE_DIR": str(scratch / "triton_cache")})
        (scratch / "home_test").mkdir(parents = True, exist_ok = True)
        rc = sh([py, "-m", "pytest", "-q", "-o", "addopts=", "-p", "no:cacheprovider", f"--junitxml={junit}", *TESTS],
                out_dir / "pytest.log", timeout = 1800, env = env, cwd = args.checkout)
        obs["pytest"] = {"rc": rc, "log_tail": tail(out_dir / "pytest.log", 3000)}
        dump()
    if args.state in args.stress_states.split(","):
        import subprocess
        obs["stress"] = {}
        procs = {}
        for tag in [t for t in args.stress.split(",") if t in STRESS]:
            sargs, senv = STRESS[tag]
            o, log = out_dir / f"stress_{tag}.jsonl", out_dir / f"stress_{tag}.log"
            env = state_env([], {"TRITON_CACHE_DIR": str(scratch / f"triton_cache_{tag}"), **senv})
            fh = open(log, "ab")
            procs[tag] = (subprocess.Popen([py, "-u", str(HERE / "g356_dwstress.py"), "--repo", args.checkout,
                                            "--out", str(o), *sargs, "--max-restarts", "400"], stdout = fh, stderr = subprocess.STDOUT,
                                           env = env, cwd = str(out_dir)), fh, o, log)
        for tag, (p, fh, o, log) in procs.items():
            try:
                rc = p.wait(timeout = 7200)
            except subprocess.TimeoutExpired:
                p.kill()
                rc = "timeout"
            fh.close()
            rows = []
            if o.is_file():
                rows = [json.loads(line) for line in o.read_text(encoding = "utf-8").splitlines() if line.strip()]
            obs["stress"][tag] = {"rc": rc, "rows": rows, "env": STRESS[tag][1], "log_tail": tail(log, 1500)}
            dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
