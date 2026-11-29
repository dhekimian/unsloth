#!/usr/bin/env python3
"""D15-P1 (gfx1151 Linux): TunableOp headroom over the default rocBLAS route for Core bf16 LoRA training GEMMs.

A measurement, not a PR differential: the whole comparison (default route vs TunableOp-tuned picks) runs inside ONE
state (head = unsloth origin/main, with unsloth-zoo --zoo-sha on PYTHONPATH). Other states are recorded and skipped.
Observes only; JSON via --out. Per model, each step a fresh process, same seed / data:
  record   ENABLED=1 TUNING=0 RECORD_UNTUNED=1: the GEMM signatures one training step dispatches through TunableOp
  tune     offline: tune every recorded signature (TUNING=1, NUMERICAL_CHECK=1), torch writes the table at exit;
           the table is then made read-only and hashed (proves no later process wrote it)
  bench    per signature: default route vs tuned pick, CUDA-event median, both vs fp32 reference
  prof     torch.profiler of 2 steps, default and tuned: GEMM share, per-op-shape device time
  time     B T B T ... fresh processes: median step time per process (A/A spread from the B runs), losses, step-1 grads
           vs the first B run; tuned runs record any signature missing from the table (RECORD_UNTUNED)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PYPI = "https://pypi.org/simple"
STACK = ["accelerate", "datasets>=3.4.1,!=4.0.*,!=4.1.0,!=4.4.*,!=4.5.0,<5.0.0", "sentencepiece>=0.2.0", "protobuf",
         "huggingface_hub>=0.34.0", "bitsandbytes", "einops", "msgspec", "psutil", "tqdm", "regex", "pillow",
         "packaging", "numpy", "wheel", "requests", "filelock", "typing_extensions", "typer>=0.19.0,<0.29", "rich",
         "pydantic", "pyyaml", "json5>=0.9.25", "nest-asyncio", "structlog>=24.1.0", "click>=8.0", "tyro",
         "diffusers", "certifi"]
CLEAR = ("UNSLOTH_COMPILE_DISABLE", "UNSLOTH_MOE_BACKEND", "UNSLOTH_FORCE_FLOAT32", "TORCHDYNAMO_DISABLE",
         "TORCH_BLAS_PREFER_HIPBLASLT", "TORCH_BLAS_PREFER_CUBLASLT", "DISABLE_ADDMM_HIP_LT", "UNSLOTH_ROCM_PREFER_ROCBLAS",
         "HIPBLASLT_WORKSPACE_SIZE", "CUBLASLT_WORKSPACE_SIZE")


def sh(cmd, log: Path, timeout = 3600, env = None, cwd = None):
    with open(log, "ab") as fh:
        fh.write(("\n$ " + " ".join(map(str, cmd)) + "\n").encode("utf-8"))
        fh.flush()
        try:
            return subprocess.run(cmd, stdout = fh, stderr = subprocess.STDOUT, timeout = timeout, env = env,
                                  cwd = cwd).returncode
        except subprocess.TimeoutExpired:
            return "timeout"
        except FileNotFoundError as e:
            fh.write(f"{e!r}\n".encode("utf-8"))
            return "not_found"


def tail(p: Path, n = 3000):
    return p.read_text(encoding = "utf-8", errors = "replace")[-n:] if p.is_file() else ""


def pip_cmd(py: str):
    uv = shutil.which("uv")
    if uv:
        return [uv, "pip", "install", "--python", py, "--index-strategy", "unsafe-best-match"]
    return [py, "-m", "pip", "install", "-q", "--disable-pip-version-check"]


def sha(p: Path):
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def load(p: Path):
    try:
        return json.loads(p.read_text(encoding = "utf-8"))
    except Exception as e:  # noqa: BLE001
        return {"parse_error": repr(e)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--venv", required = True, type = Path)
    ap.add_argument("--torch-spec", default = "torch==2.11.0+rocm7.13.0")
    ap.add_argument("--torch-index", default = "https://repo.amd.com/rocm/whl/gfx1151/")
    ap.add_argument("--transformers", default = "5.24.0")
    ap.add_argument("--trl", default = "1.18.0")
    ap.add_argument("--peft", default = "0.21.3")
    ap.add_argument("--zoo-repo", default = "https://github.com/unslothai/unsloth-zoo")
    ap.add_argument("--zoo-sha", required = True)
    ap.add_argument("--models", default = "unsloth/Qwen3-0.6B,unsloth/Qwen3-1.7B")
    ap.add_argument("--bs", type = int, default = 4)
    ap.add_argument("--seq", type = int, default = 1024)
    ap.add_argument("--warmup", type = int, default = 3)
    ap.add_argument("--steps", type = int, default = 10)
    ap.add_argument("--base-reps", type = int, default = 4)
    ap.add_argument("--tuned-reps", type = int, default = 3)
    ap.add_argument("--max-sigs", type = int, default = 0)
    ap.add_argument("--lt-reps", type = int, default = 0, help = "UNSLOTH_ROCM_PREFER_ROCBLAS=0 arm (torch default BLAS)")
    ap.add_argument("--offshape-seq", type = int, default = 0, help = "one base + one tuned run at this seq length")
    ap.add_argument("--tune-timeout", type = int, default = 5400)
    args = ap.parse_args()
    args.out = args.out.resolve()
    out_dir = args.out.parent / "d15p1"
    out_dir.mkdir(parents = True, exist_ok = True)
    scratch = args.out.parent.parent.parent / "d15p1_scratch"   # $AMD_CI_WORK/d15p1_scratch: not uploaded
    scratch.mkdir(parents = True, exist_ok = True)
    obs: dict = {"state": args.state, "checkout": args.checkout, "args": {k: str(v) for k, v in vars(args).items()}}

    def dump():
        args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")

    obs["git_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd = args.checkout, capture_output = True,
                                     text = True, encoding = "utf-8").stdout.strip()
    if args.state != "head":
        obs["_skipped"] = ["everything: the default-vs-tuned comparison runs inside the head state only"]
        dump()
        return 0

    # ---- environment
    log = out_dir / "env_build.log"
    venv = args.venv.resolve()
    py = str(venv / "bin" / "python")
    info: dict = {"python": py}
    if not (venv / ".d15p1_ready").is_file():
        uv = shutil.which("uv")
        steps = [("venv", [uv, "venv", "-q", "--seed", "--python", sys.executable, str(venv)] if uv else
                  [sys.executable, "-m", "venv", str(venv)]),
                 ("torch", pip_cmd(py) + ["--index-url", args.torch_index, "--extra-index-url", PYPI, *args.torch_spec.split()]),
                 ("stack", pip_cmd(py) + ["--extra-index-url", PYPI, f"transformers=={args.transformers}", f"trl=={args.trl}",
                                          f"peft=={args.peft}", *STACK]),
                 ("unsloth_meta", pip_cmd(py) + ["--extra-index-url", PYPI, "--no-deps", "unsloth", "unsloth_zoo"])]
        info["steps"] = {}
        for name, cmd in steps:
            rc = sh(cmd, log, timeout = 3000)
            info["steps"][name] = rc
            if rc != 0:
                info["error"] = f"step {name} rc={rc}"
                info["log_tail"] = tail(log)
                obs["env"] = info
                dump()
                return 0
        (venv / ".d15p1_ready").write_text("ok", encoding = "utf-8")
    obs["env"] = info
    zoo = scratch / "zoo"
    if not zoo.exists():
        rc = sh(["git", "clone", "-q", "--filter=blob:none", args.zoo_repo, str(zoo)], log, timeout = 900)
        rc2 = sh(["git", "checkout", "-q", "--detach", args.zoo_sha], log, cwd = str(zoo))
        obs["zoo_clone"] = [rc, rc2]
    obs["zoo_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd = zoo, capture_output = True, text = True).stdout.strip()
    base_env = dict(os.environ)
    for k in list(base_env):
        if k.startswith("PYTORCH_TUNABLEOP_") or k in CLEAR:
            base_env.pop(k)
    base_env.update({"PYTHONPATH": os.pathsep.join([args.checkout, str(zoo)]), "PYTHONIOENCODING": "utf-8",
                     "PYTHONUTF8": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "UNSLOTH_DISABLE_AUTO_UPDATES": "1",
                     "HF_HOME": str(scratch / "hf"), "TORCHINDUCTOR_CACHE_DIR": str(scratch / "inductor"),
                     "TRITON_CACHE_DIR": str(scratch / "triton"), "TOKENIZERS_PARALLELISM": "false"})
    dump()

    # ---- models
    obs["models"] = {}
    mdirs = {}
    for name in [m for m in args.models.split(",") if m]:
        d = scratch / "models" / name.replace("/", "__")
        code = ("import sys; from huggingface_hub import snapshot_download as s; "
                "s(sys.argv[1], local_dir=sys.argv[2], allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja'])")
        rc = sh([py, "-c", code, name, str(d)], out_dir / "download.log", timeout = 1800, env = base_env)
        mdirs[name] = d
        obs["models"][name] = {"download_rc": rc, "dir": str(d)}
    dump()
    base_env["HF_HUB_OFFLINE"] = "1"

    def run(tag, cmd_args, env_extra, cwd, timeout, script = "d15p1_cell.py"):
        o, lg = out_dir / f"{tag}.json", out_dir / f"{tag}.log"
        env = dict(base_env)
        env.update(env_extra)
        cwd.mkdir(parents = True, exist_ok = True)
        rc = sh([py, "-u", str(HERE / script), *cmd_args, "--out", str(o)], lg, timeout = timeout, env = env, cwd = str(cwd))
        rec = load(o) if o.is_file() else {"missing_output": True}
        rec["rc"] = rc
        if rc != 0 or rec.get("error") or rec.get("missing_output"):
            rec["log_tail"] = tail(lg, 4000)
        return rec

    for name, d in mdirs.items():
        short = name.split("/")[-1]
        M = obs["models"][name]
        if M["download_rc"] != 0:
            M["error"] = "download failed"
            M["log_tail"] = tail(out_dir / "download.log")
            dump()
            continue
        ms = scratch / short
        ms.mkdir(parents = True, exist_ok = True)
        uc = {"UNSLOTH_COMPILE_LOCATION": str(ms / "unsloth_compiled_cache")}
        cell = ["--model", str(d), "--bs", str(args.bs), "--seq", str(args.seq)]
        # record
        M["record"] = run(f"{short}_record", cell + ["--mode", "record", "--warmup", "2"],
                          {**uc, "PYTORCH_TUNABLEOP_ENABLED": "1", "PYTORCH_TUNABLEOP_TUNING": "0",
                           "PYTORCH_TUNABLEOP_RECORD_UNTUNED": "1",
                           "PYTORCH_TUNABLEOP_UNTUNED_FILENAME": str(ms / "untuned.csv"),  # torch appends the ordinal
                           "PYTORCH_TUNABLEOP_FILENAME": str(ms / "none_record%d.csv")}, ms / "run_record", 1800)
        untuned = ms / "untuned0.csv"
        M["untuned_files"] = sorted(p.name for p in ms.glob("untuned*.csv"))
        if not untuned.is_file():
            cands = sorted(ms.glob("untuned*.csv"))
            untuned = cands[0] if cands else untuned
        if untuned.is_file():
            shutil.copy2(untuned, out_dir / f"{short}_untuned.csv")
            M["n_untuned_lines"] = sum(1 for ln in untuned.read_text(encoding = "utf-8").splitlines() if ln.startswith("Gemm"))
        dump()
        if not untuned.is_file():
            M["error"] = "no untuned signature file"
            continue
        # tune (offline, fresh process)
        tuned = ms / "tuned0.csv"
        M["tune"] = run(f"{short}_tune", ["tune", "--untuned", str(untuned), "--results", str(tuned),
                                          "--max-sigs", str(args.max_sigs)],
                        {"PYTORCH_TUNABLEOP_ENABLED": "1", "PYTORCH_TUNABLEOP_TUNING": "1",
                         "PYTORCH_TUNABLEOP_NUMERICAL_CHECK": "1e-2_1e-2",  # atol_rtol vs the default pick
                         "PYTORCH_TUNABLEOP_FILENAME": str(ms / "torch_tuned%d.csv")}, ms / "run_tune", args.tune_timeout,
                        script = "d15p1_gemm.py")
        M["tuned_files"] = sorted(p.name for p in ms.glob("*tuned*.csv"))
        if not tuned.is_file():
            M["error"] = "tuning wrote no table"
            dump()
            continue
        shutil.copy2(tuned, out_dir / f"{short}_tuned.csv")
        os.chmod(tuned, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        M["table_sha256"] = sha(tuned)
        M["table_lines"] = tuned.read_text(encoding = "utf-8").splitlines()
        dump()
        replay = {"PYTORCH_TUNABLEOP_ENABLED": "1", "PYTORCH_TUNABLEOP_TUNING": "0",
                  # %d: torch inserts the device ordinal into a name without it, so name it explicitly
                  "PYTORCH_TUNABLEOP_FILENAME": str(ms / "tuned%d.csv"), "D15P1_TABLE": str(tuned)}
        # bench (no TunableOp env: the Python switch decides per arm)
        M["bench"] = run(f"{short}_bench", ["bench", "--untuned", str(untuned), "--results", str(tuned),
                                            "--max-sigs", str(args.max_sigs)], {}, ms / "run_bench", 1800,
                         script = "d15p1_gemm.py")
        dump()
        # profiles
        M["prof_default"] = run(f"{short}_prof_default", cell + ["--mode", "prof", "--warmup", str(args.warmup),
                                                                 "--trace", str(out_dir / f"{short}_prof_default.trace.json")],
                                uc, ms / "run_prof_default", 1800)
        M["prof_tuned"] = run(f"{short}_prof_tuned", cell + ["--mode", "prof", "--warmup", str(args.warmup),
                                                             "--trace", str(out_dir / f"{short}_prof_tuned.trace.json")],
                              {**uc, **replay, "PYTORCH_TUNABLEOP_RECORD_UNTUNED": "1",
                               "PYTORCH_TUNABLEOP_UNTUNED_FILENAME": str(ms / "miss_prof.csv")}, ms / "run_prof_tuned", 1800)
        M["prof_tuned"]["missed_sigs"] = [ln for p in ms.glob("miss_prof*.csv")
                                          for ln in p.read_text(encoding = "utf-8").splitlines() if ln.startswith("Gemm")]
        for t in ("default", "tuned"):
            tr = out_dir / f"{short}_prof_{t}.trace.json"
            if tr.is_file():
                subprocess.run(["gzip", "-f", str(tr)])
        dump()
        # timing, interleaved, fresh processes
        order = []
        left = {"base": args.base_reps, "tuned": args.tuned_reps, "lt": args.lt_reps}
        while any(left.values()):
            for arm in ("base", "tuned", "lt"):
                if left[arm]:
                    order.append(arm)
                    left[arm] -= 1
        # Off-shape: the same table at a different token count (M), i.e. a shape the table was not tuned for.
        if args.offshape_seq:
            order += ["base@off", "tuned@off"] + (["lt@off"] if args.lt_reps else [])
        M["order"] = order
        M["time"] = []
        ref = ms / "grads_ref.pt"
        for i, arm in enumerate(order):
            env = dict(uc)
            if arm.startswith("tuned"):
                env.update(replay)  # no RECORD_UNTUNED in timed runs: misses are counted in prof_tuned
            if arm.startswith("lt"):
                # Run 46311202790: UNSLOTH_ROCM_PREFER_ROCBLAS=0 alone left torch on rocBLAS (gfx1151 default), bitwise
                # equal to base. Pin hipBLASLt explicitly; zoo honours a user pin (no addmm Lt disable, no setter).
                env["TORCH_BLAS_PREFER_HIPBLASLT"] = "1"
            c = list(cell)
            gref = ref
            if arm.endswith("@off"):
                c[c.index("--seq") + 1] = str(args.offshape_seq)
                gref = ms / "grads_ref_off.pt"
            r = run(f"{short}_time{i}_{arm.replace('@', '_')}", c + ["--mode", "time", "--warmup", str(args.warmup), "--steps",
                                                      str(args.steps), "--grads-ref", str(gref)], env, ms / f"run_t{i}", 1800)
            r["cwd_files"] = sorted(p.name for p in (ms / f"run_t{i}").iterdir() if p.is_file())
            r["arm"] = arm
            if arm == "tuned":
                r["missed_sigs"] = [ln for p in ms.glob(f"miss_t{i}_*.csv")
                                    for ln in p.read_text(encoding = "utf-8").splitlines() if ln.startswith("Gemm")]
            r["table_sha256_after"] = sha(tuned)
            M["time"].append(r)
            dump()
        M["table_unchanged"] = sha(tuned) == M["table_sha256"]
        dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
