#!/usr/bin/env python3
"""G264 (gfx1151, Linux or Windows): rocBLAS vs hipBLASLt for Core training, and the UNSLOTH_ROCM_PREFER_ROCBLAS
route at an unsloth-zoo state (base = zoo main, head = zoo main + the fix), with unsloth pinned to --unsloth-sha.
Observes only; JSON via --out. Every cell is a fresh process, same seed / data.

Both states:
  routes  0.6B LoRA, one profiled step per env case: preferred_blas_library() after import and after prepare,
          GEMM kernel names. Cases: default, UNSLOTH_ROCM_PREFER_ROCBLAS=0 / =1, TORCH_BLAS_PREFER_HIPBLASLT=1 / =0.
Head state only (the zoo state does not change what a forced route does):
  gemm    bf16 GEMM correctness per route at training shapes (NaN-prefilled outputs), default and capped workspace
  matrix  per cell: fp32 reference (1 step), then R P x reps, then one L: R = UNSLOTH_ROCM_PREFER_ROCBLAS=1 (rocBLAS, the
          kill switch), L = head default, P = TORCH_BLAS_PREFER_HIPBLASLT=1 (hipBLASLt pinned before torch import)
  decode  0.6B greedy decode tok/s, R P R P R P (hipBLASLt as it is after training in the same process)
  alt     (Linux, --alt-torch-spec, comma list) other torch / ROCm builds: routes, gemm, --alt-cells R P x reps + L
Base state: routes, plus one base-default timing run per --base-cells cell (ties R to the base behaviour).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PYPI = "https://pypi.org/simple"
WIN = sys.platform == "win32"
STACK = ["accelerate", "datasets>=3.4.1,!=4.0.*,!=4.1.0,!=4.4.*,!=4.5.0,<5.0.0", "sentencepiece>=0.2.0", "protobuf",
         "huggingface_hub>=0.34.0", "bitsandbytes", "einops", "msgspec", "psutil", "tqdm", "regex", "pillow",
         "packaging", "numpy", "wheel", "requests", "filelock", "typing_extensions", "typer>=0.19.0,<0.29", "rich",
         "pydantic", "pyyaml", "json5>=0.9.25", "nest-asyncio", "structlog>=24.1.0", "click>=8.0", "tyro",
         "diffusers", "certifi"]
CLEAR = ("UNSLOTH_COMPILE_DISABLE", "UNSLOTH_MOE_BACKEND", "UNSLOTH_FORCE_FLOAT32", "TORCHDYNAMO_DISABLE",
         "TORCH_BLAS_PREFER_HIPBLASLT", "TORCH_BLAS_PREFER_CUBLASLT", "DISABLE_ADDMM_HIP_LT", "DISABLE_ADDMM_CUDA_LT",
         "UNSLOTH_ROCM_PREFER_ROCBLAS", "HIPBLASLT_WORKSPACE_SIZE", "CUBLASLT_WORKSPACE_SIZE")
ROUTE_CASES = {"default": {}, "pr0": {"UNSLOTH_ROCM_PREFER_ROCBLAS": "0"}, "pr1": {"UNSLOTH_ROCM_PREFER_ROCBLAS": "1"},
               "pin1": {"TORCH_BLAS_PREFER_HIPBLASLT": "1"}, "pin0": {"TORCH_BLAS_PREFER_HIPBLASLT": "0"}}
ARMS = {"R": {"UNSLOTH_ROCM_PREFER_ROCBLAS": "1"}, "L": {}, "P": {"TORCH_BLAS_PREFER_HIPBLASLT": "1"}, "B": {}}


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


def count_in(p: Path, needle: str):
    return p.read_text(encoding = "utf-8", errors = "replace").count(needle) if p.is_file() else 0


def pip_cmd(py: str):
    uv = shutil.which("uv")
    if uv and not WIN:
        return [uv, "pip", "install", "--python", py, "--index-strategy", "unsafe-best-match"]
    return [py, "-m", "pip", "install", "-q", "--disable-pip-version-check"]


def load(p: Path):
    try:
        return json.loads(p.read_text(encoding = "utf-8"))
    except Exception as e:  # noqa: BLE001
        return {"parse_error": repr(e)}


def build_env(venv: Path | None, torch_spec: str, torch_index: str, args, log: Path) -> dict:
    if venv is None:
        py = sys.executable
        marker = Path(py).resolve().parent.parent / ".g264_ready"
    else:
        venv = venv.resolve()
        py = str(venv / ("Scripts/python.exe" if WIN else "bin/python"))
        marker = venv / ".g264_ready"
    info: dict = {"python": py, "torch_spec": torch_spec}
    if not marker.is_file():
        steps = []
        if venv is not None:
            uv = shutil.which("uv")
            steps.append(("venv", [uv, "venv", "-q", "--seed", "--python", sys.executable, str(venv)] if uv and not WIN
                          else [sys.executable, "-m", "venv", str(venv)]))
            steps.append(("torch", pip_cmd(py) + ["--index-url", torch_index, "--extra-index-url", PYPI, *torch_spec.split()]))
        steps.append(("stack", pip_cmd(py) + ["--extra-index-url", PYPI, f"transformers=={args.transformers}",
                                              f"trl=={args.trl}", f"peft=={args.peft}", *STACK,
                                              *(["triton-windows<3.7"] if WIN else [])]))
        steps.append(("unsloth_meta", pip_cmd(py) + ["--extra-index-url", PYPI, "--no-deps", "unsloth", "unsloth_zoo"]))
        info["steps"] = {}
        for name, cmd in steps:
            rc = sh(cmd, log, timeout = 3000)
            info["steps"][name] = rc
            if rc != 0:
                info["error"] = f"step {name} rc={rc}"
                info["log_tail"] = tail(log)
                return info
        marker.write_text("ok", encoding = "utf-8")
    code = ("import json, torch, importlib.metadata as m\n"
            "ok = torch.cuda.is_available(); p = torch.cuda.get_device_properties(0) if ok else None\n"
            "d = {'torch': torch.__version__, 'hip': torch.version.hip, 'cuda_available': ok,\n"
            "     'arch': getattr(p, 'gcnArchName', None) if p else None, 'device': p.name if p else None,\n"
            "     'default_pref': str(torch.backends.cuda.preferred_blas_library())}\n"
            "for k in ('transformers', 'trl', 'peft', 'triton', 'triton-windows', 'pytorch-triton-rocm', 'unsloth', 'unsloth_zoo'):\n"
            "    try: d[k] = m.version(k)\n"
            "    except Exception: d[k] = None\n"
            "print('AMDCI' + json.dumps(d))\n")
    p = subprocess.run([py, "-c", code], capture_output = True, text = True, encoding = "utf-8", errors = "replace")
    line = next((ln for ln in (p.stdout or "").splitlines() if ln.startswith("AMDCI")), None)
    info["env"] = json.loads(line[5:]) if line else {"error": (p.stderr or "")[-1500:]}
    return info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--venv", type = Path, default = None)
    ap.add_argument("--use-current", action = "store_true")
    ap.add_argument("--torch-spec", default = "torch==2.11.0+rocm7.13.0")
    ap.add_argument("--torch-index", default = "https://repo.amd.com/rocm/whl/gfx1151/")
    ap.add_argument("--alt-torch-spec", default = "")
    ap.add_argument("--transformers", default = "5.24.0")
    ap.add_argument("--trl", default = "1.18.0")
    ap.add_argument("--peft", default = "0.21.3")
    ap.add_argument("--unsloth-repo", default = "https://github.com/unslothai/unsloth")
    ap.add_argument("--unsloth-sha", required = True)
    ap.add_argument("--cells", default = "Qwen3-0.6B:lora:512,Qwen3-0.6B:lora:1000,Qwen3-0.6B:lora:2048,"
                                         "Qwen3-1.7B:lora:512,Qwen3-1.7B:lora:1000,Qwen3-1.7B:lora:2048,Qwen3-0.6B:full:1000")
    ap.add_argument("--p-cells", default = "Qwen3-1.7B:lora:1000", help = "cells that also run the P arm")
    ap.add_argument("--base-cells", default = "Qwen3-0.6B:lora:1000,Qwen3-1.7B:lora:1000")
    ap.add_argument("--reps", type = int, default = 3)
    ap.add_argument("--bs", type = int, default = 4)
    ap.add_argument("--warmup", type = int, default = 3)
    ap.add_argument("--steps", type = int, default = 8)
    ap.add_argument("--no-decode", action = "store_true")
    ap.add_argument("--alt-cells", default = "Qwen3-1.7B:lora:1000")
    args = ap.parse_args()
    if bool(args.venv) == bool(args.use_current):
        raise SystemExit("exactly one of --venv / --use-current")
    args.out = args.out.resolve()
    out_dir = args.out.parent / f"g264_{args.state}"
    out_dir.mkdir(parents = True, exist_ok = True)
    scratch = args.out.parent.parent.parent / "g264_scratch"   # $AMD_CI_WORK/g264_scratch: not uploaded
    scratch.mkdir(parents = True, exist_ok = True)
    obs: dict = {"state": args.state, "checkout": args.checkout, "platform": sys.platform,
                 "args": {k: str(v) for k, v in vars(args).items()}}

    def dump():
        args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")

    obs["git_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd = args.checkout, capture_output = True,
                                     text = True, encoding = "utf-8").stdout.strip()
    if args.state not in ("base", "head"):
        obs["_skipped"] = ["everything: only base and head are compared"]
        dump()
        return 0
    obs["env"] = build_env(None if args.use_current else args.venv, args.torch_spec, args.torch_index, args,
                           out_dir / "env_build.log")
    dump()
    if obs["env"].get("error"):
        return 0
    py = obs["env"]["python"]
    uns = scratch / "unsloth"
    if not uns.exists():
        rc = sh(["git", "clone", "-q", "--filter=blob:none", args.unsloth_repo, str(uns)], out_dir / "clone.log", timeout = 900)
        rc2 = sh(["git", "checkout", "-q", "--detach", args.unsloth_sha], out_dir / "clone.log", cwd = str(uns))
        obs["unsloth_clone"] = [rc, rc2]
    obs["unsloth_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd = uns, capture_output = True, text = True).stdout.strip()
    base_env = dict(os.environ)
    for k in list(base_env):
        if k.startswith("PYTORCH_TUNABLEOP_") or k in CLEAR:
            base_env.pop(k)
    base_env.update({"PYTHONPATH": os.pathsep.join([str(uns), args.checkout]), "PYTHONIOENCODING": "utf-8",
                     "PYTHONUTF8": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "UNSLOTH_DISABLE_AUTO_UPDATES": "1",
                     "HF_HOME": str(scratch / "hf"), "TOKENIZERS_PARALLELISM": "false"})
    dump()
    mdirs = {}
    obs["models"] = {}
    for short in sorted({c.split(":")[0] for c in (args.cells + "," + args.base_cells).split(",") if c}):
        d = scratch / "models" / short
        code = ("import sys; from huggingface_hub import snapshot_download as s; "
                "s(sys.argv[1], local_dir=sys.argv[2], allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja'])")
        rc = sh([py, "-c", code, "unsloth/" + short, str(d)], out_dir / "download.log", timeout = 1800, env = base_env)
        mdirs[short] = d
        obs["models"][short] = {"download_rc": rc}
    dump()
    base_env["HF_HUB_OFFLINE"] = "1"
    counter = [0]

    def run(tag, script, cmd_args, env_extra, timeout = 1800, python = None, ckey = "main"):
        counter[0] += 1
        tag = f"{counter[0]:03d}_{tag}"
        o, lg = out_dir / f"{tag}.json", out_dir / f"{tag}.log"
        env = dict(base_env)
        # one compile cache per python stack, shared by every arm (each arm must hit the same compiled graphs)
        env.update({"UNSLOTH_COMPILE_LOCATION": str(scratch / f"ucc_{args.state}_{ckey}"),
                    "TORCHINDUCTOR_CACHE_DIR": str(scratch / f"inductor_{ckey}"), "TRITON_CACHE_DIR": str(scratch / f"triton_{ckey}")})
        env.update(env_extra)
        cwd = scratch / "cwd" / tag
        cwd.mkdir(parents = True, exist_ok = True)
        rc = sh([python or py, "-u", str(HERE / script), *cmd_args, "--out", str(o)], lg, timeout = timeout, env = env,
                cwd = str(cwd))
        rec = load(o) if o.is_file() else {"missing_output": True}
        rec["rc"], rec["tag"] = rc, tag
        rec["ck_jit_lines"] = count_in(lg, "a_grid_desc")
        if rc != 0 or rec.get("error") or rec.get("missing_output"):
            rec["log_tail"] = tail(lg, 4000)
        return rec

    def cell_args(spec, mode, extra = ()):
        short, kind, seq = spec.split(":")
        a = ["--model", str(mdirs[short]), "--mode", mode, "--bs", str(args.bs), "--seq", seq,
             "--warmup", str(args.warmup), "--steps", str(args.steps), *extra]
        return a + (["--full"] if kind == "full" else [])

    def compare_grads(paths):
        code = ("import json, sys, torch\n"
                "fs = [torch.load(p) for p in sys.argv[1:]]\n"
                "r = fs[0]; out = []\n"
                "for f in fs[1:]:\n"
                "    d = (f - r)\n"
                "    out.append({'rel_l2': float(d.norm() / r.norm().clamp_min(1e-30)), 'max_abs': float(d.abs().max()),\n"
                "                'bitwise': bool(torch.equal(f, r))})\n"
                "print('AMDCI' + json.dumps(out))\n")
        p = subprocess.run([py, "-c", code, *map(str, paths)], capture_output = True, text = True, encoding = "utf-8",
                           errors = "replace", env = base_env)
        line = next((ln for ln in (p.stdout or "").splitlines() if ln.startswith("AMDCI")), None)
        return json.loads(line[5:]) if line else {"error": (p.stderr or "")[-800:]}

    def routes(python = None, ckey = "main", label = "routes"):
        out = {}
        for case, env in ROUTE_CASES.items():
            out[case] = run(f"{label}_{case}", "g264_cell.py",
                            ["--model", str(mdirs["Qwen3-0.6B"]), "--mode", "kern", "--bs", "2", "--seq", "256",
                             "--warmup", "1"], env, 1200, python, ckey)
            dump()
        return out

    obs["routes"] = routes()
    dump()
    if args.state == "base":
        obs["base_time"] = {}
        for spec in [c for c in args.base_cells.split(",") if c]:
            obs["base_time"][spec] = run(f"base_{spec.replace(':', '_')}", "g264_cell.py", cell_args(spec, "time"), ARMS["B"])
            dump()
        return 0

    # ---- head only
    obs["gemm"] = {"default": run("gemm", "g264_gemm.py", [], {}, 1800),
                   "ws_capped": run("gemm_ws1", "g264_gemm.py", [], {"HIPBLASLT_WORKSPACE_SIZE": "1"}, 1800)}
    dump()

    def matrix(specs, reps, p_specs, python = None, ckey = "main"):
        res = {}
        for spec in specs:
            C = res[spec] = {"runs": []}
            ref = scratch / f"ref_{ckey}_{spec.replace(':', '_')}.pt"
            C["ref"] = run(f"ref_{spec.replace(':', '_')}", "g264_cell.py", cell_args(spec, "ref", ["--grads-ref", str(ref)]),
                           ARMS["R"], 1800, python, ckey)
            dump()
            # R / P carry the A/B (forced rocBLAS / forced hipBLASLt); one L run proves the head default's route
            order = ["R", "P"] * reps + ["L"]
            for arm in order:
                r = run(f"{arm}_{spec.replace(':', '_')}", "g264_cell.py", cell_args(spec, "time", ["--grads-ref", str(ref)]),
                        ARMS[arm], 1800, python, ckey)
                r["arm"] = arm
                C["runs"].append(r)
                dump()
            firsts = {}
            for r in C["runs"]:
                gp = out_dir / f"{r['tag']}.json.grads.pt"
                if r["arm"] not in firsts and gp.is_file():
                    firsts[r["arm"]] = gp
            if "R" in firsts:
                others = [a for a in ("L", "P") if a in firsts]
                cmp = compare_grads([firsts["R"]] + [firsts[a] for a in others])
                C["grads_vs_R"] = dict(zip(others, cmp)) if isinstance(cmp, list) else cmp
            if "P" in firsts and "L" in firsts:
                C["grads_L_vs_P"] = compare_grads([firsts["P"], firsts["L"]])
            # a second R run vs the first: run-to-run determinism of the rocBLAS route
            rr = [out_dir / f"{r['tag']}.json.grads.pt" for r in C["runs"] if r["arm"] == "R"]
            rr = [p for p in rr if p.is_file()]
            if len(rr) >= 2:
                C["grads_R_vs_R"] = compare_grads(rr[:2])
            for p in out_dir.glob("*.grads.pt"):
                p.unlink()
            dump()
        return res

    specs = [c for c in args.cells.split(",") if c]
    obs["matrix"] = matrix(specs, args.reps, set())
    dump()
    if not args.no_decode:
        obs["decode"] = []
        # inference never calls prepare_model_for_training, so L = R there; P is the post-training route
        for arm in ["R", "P"] * 3:
            r = run(f"decode_{arm}", "g264_cell.py", ["--model", str(mdirs["Qwen3-0.6B"]), "--mode", "decode", "--seq", "512"],
                    ARMS[arm], 1200)
            r["arm"] = arm
            obs["decode"].append(r)
            dump()
    if args.alt_torch_spec and not WIN:
        obs["alt"] = {}
        for i, spec in enumerate([x.strip() for x in args.alt_torch_spec.split(",") if x.strip()]):
            alt = obs["alt"][spec] = {"env": build_env(scratch / f"alt_venv{i}", spec, args.torch_index, args,
                                                         out_dir / f"alt{i}_env_build.log")}
            dump()
            if alt["env"].get("error"):
                continue
            apy = alt["env"]["python"]
            alt["routes"] = routes(apy, f"alt{i}", f"alt{i}_routes")
            alt["gemm"] = run(f"alt{i}_gemm", "g264_gemm.py", [], {}, 1800, apy, f"alt{i}")
            acells = [c for c in args.alt_cells.split(",") if c]
            alt["matrix"] = matrix(acells, args.reps, set(), apy, f"alt{i}")
            dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
