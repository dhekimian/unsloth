#!/usr/bin/env python3
"""Probe (round 17 batch C, gfx1151; observes only, judged by criteria/r17amd_measure.py). Head state only (the base
state records the environment and nothing else: this run measures one tree, it is not a before / after).

Small first, each step in its own process with a timeout, JSON written after every step:
  env     torch / HIP / Triton (dist + import) / flash_attn of the fresh Studio install, and the installer's own
          torch / triton lines (out/studio_install.log, when the workflow saved it)
  w8a8    r17amd/w8a8_spills.py: Studio's RDNA W8A8 int8 GEMM tiles at klein / Qwen-Image-2.1 GEMM shapes:
          n_regs / n_spills / AMDGCN spill + scratch metadata, op time, torch.equal vs today's tile
  rocke   sparse fetch of ROCm/rocm-libraries at --rocke-sha (rocKE platform/python + library only)
  attn    r17amd/attn_bench.py: Studio's attention vs torch SDPA vs flash_attn (Linux) vs rocKE bind_torch at the
          FLUX.2 klein / FLUX.3 klein / Qwen-Image-2.1 / Z-Image 1024^2 joint sequences (bf16, D128, non-causal)
  klein   FLUX.3 klein (unsloth/flux-3-image-klein, token-free) through Studio at its defaults, 1024^2: one warm-up
          render, one timed, then one render with denoiser call --prof-step under torch.profiler (f3win/arm.py)
No token is used (every HF token variable is dropped).

  python r17amd_probe.py --state head --checkout states/head --out obs_head.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
TOOLS = HERE / "r17amd"
TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_HUB_TOKEN")
ROCKE_URL = "https://github.com/ROCm/rocm-libraries.git"
ROCKE_SUB = "dnn-providers/hip-kernel-provider/rocke"
KLEIN = {"repo": "unsloth/flux-3-image-klein", "ignore": ["*.png", "*.jpg", "variants/*"]}


def env_facts() -> dict:
    code = r"""
import json, sys, importlib.metadata as md
out = {"python": sys.version.split()[0]}
for d in ("torch", "triton", "triton-windows", "pytorch-triton-rocm", "flash-attn", "flash_attn", "diffusers",
          "numpy", "rocm-sdk-core", "_rocm_sdk_core"):
    try:
        out["dist:" + d] = md.version(d)
    except Exception:
        pass
try:
    import torch
    out["torch"] = torch.__version__
    out["hip"] = getattr(torch.version, "hip", None)
    out["gpu"] = torch.cuda.get_device_name(0)
    out["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)
    import os, glob
    lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    out["torch_lib_aotriton"] = sorted(os.path.basename(p) for p in glob.glob(os.path.join(lib, "*aotriton*")))[:6]
except Exception as e:
    out["torch_error"] = repr(e)[:300]
try:
    import triton
    out["triton_import"] = triton.__version__
    out["triton_file"] = str(triton.__file__)[-140:]
except Exception as e:
    out["triton_error"] = repr(e)[:300]
print("ENVJSON" + json.dumps(out))
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output = True, text = True, encoding = "utf-8",
                       errors = "replace", timeout = 600)
    for line in r.stdout.splitlines():
        if line.startswith("ENVJSON"):
            return json.loads(line[7:])
    return {"error": (r.stdout + r.stderr)[-1500:]}


def install_lines() -> dict:
    work = Path(os.environ.get("AMD_CI_WORK") or ".")
    log = work / "out" / "studio_install.log"
    if not log.is_file():
        return {"log": "missing"}
    raw = log.read_bytes()
    text = raw.decode("utf-16", "replace") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8", "replace")
    keep = [x.strip()[:300] for x in text.splitlines() if any(k in x.lower() for k in ("triton", "torch==", "torch ",
                                                                                       "rocm7", "flash"))]
    return {"log": str(log), "bytes": len(raw), "lines": keep[:120]}


def run_step(cmd: list, log: Path, timeout: int, env: dict | None = None, cwd: str | None = None) -> dict:
    t0 = time.time()
    try:
        with open(log, "w", encoding = "utf-8") as fh:
            rc = subprocess.run(cmd, stdout = fh, stderr = subprocess.STDOUT, timeout = timeout, env = env,
                                cwd = cwd).returncode
    except subprocess.TimeoutExpired:
        rc = "timeout"
    text = log.read_text(encoding = "utf-8", errors = "replace") if log.is_file() else ""
    return {"rc": rc, "seconds": round(time.time() - t0, 1), "tail": text[-2500:]}


def fetch_rocke(root: Path, sha: str, log: list) -> dict:
    if (root / ROCKE_SUB / "library" / "dispatch").is_dir():
        return {"rc": 0, "cached": True}
    shutil.rmtree(root, ignore_errors = True)
    root.mkdir(parents = True, exist_ok = True)
    steps = [
        ["git", "init", "-q", str(root)],
        ["git", "-C", str(root), "config", "core.longpaths", "true"],
        ["git", "-C", str(root), "config", "core.autocrlf", "false"],
        ["git", "-C", str(root), "remote", "add", "origin", ROCKE_URL],
        ["git", "-C", str(root), "sparse-checkout", "set", "--no-cone", f"/{ROCKE_SUB}/platform/python/",
         f"/{ROCKE_SUB}/library/"],
        ["git", "-C", str(root), "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", sha],
        ["git", "-C", str(root), "checkout", "-q", "FETCH_HEAD"],
    ]
    t0 = time.time()
    for cmd in steps:
        r = subprocess.run(cmd, capture_output = True, text = True, encoding = "utf-8", errors = "replace",
                           timeout = 1800)
        log.append({"cmd": " ".join(cmd[3:] if len(cmd) > 3 else cmd)[:200], "rc": r.returncode,
                    "err": r.stderr[-600:]})
        if r.returncode != 0:
            return {"rc": r.returncode, "seconds": round(time.time() - t0, 1)}
    return {"rc": 0, "seconds": round(time.time() - t0, 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--rocke-sha", default = "16d430b49e32e0a0c323f80d4e787d7f9a048909")
    ap.add_argument("--steps", default = "w8a8,attn,klein")
    ap.add_argument("--prof-step", type = int, default = 1)
    a = ap.parse_args()
    for k in TOKEN_VARS:
        os.environ.pop(k, None)
    out = Path(a.out).resolve()
    checkout = Path(a.checkout).resolve()
    backend = checkout / "studio" / "backend"
    obs: dict = {"state": a.state, "platform": sys.platform, "python": sys.executable, "checkout": str(checkout)}

    def save():
        out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")

    try:
        obs["rev"] = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"], capture_output = True,
                                    text = True).stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    obs["env"] = env_facts()
    obs["install"] = install_lines()
    save()
    if a.state != "head":
        obs["_note"] = "base: environment only; the run measures the head tree"
        save()
        return 0
    steps = set(a.steps.split(","))
    work = Path(os.environ.get("AMD_CI_WORK") or out.parent) / "r17"
    work.mkdir(parents = True, exist_ok = True)
    logs = out.parent / "r17_logs"
    logs.mkdir(parents = True, exist_ok = True)

    if "w8a8" in steps:
        js = logs / "w8a8.json"
        obs["w8a8_run"] = run_step([sys.executable, "-u", str(TOOLS / "w8a8_spills.py"), "--backend", str(backend),
                                    "--out", str(js)], logs / "w8a8.log", 1800, cwd = str(backend))
        try:
            obs["w8a8"] = json.loads(js.read_text(encoding = "utf-8"))
        except Exception as exc:  # noqa: BLE001
            obs["w8a8"] = {"error": f"no output: {exc}"[:300]}
        save()

    if "attn" in steps:
        rk_root = work / "rk"
        fl: list = []
        obs["rocke_fetch"] = fetch_rocke(rk_root, a.rocke_sha, fl)
        obs["rocke_fetch_log"] = fl
        obs["rocke_sha"] = a.rocke_sha
        save()
        js = logs / "attn.json"
        cmd = [sys.executable, "-u", str(TOOLS / "attn_bench.py"), "--backend", str(backend), "--out", str(js)]
        if obs["rocke_fetch"].get("rc") == 0:
            cmd += ["--rocke-root", str(rk_root / ROCKE_SUB)]
        obs["attn_run"] = run_step(cmd, logs / "attn.log", 3000, cwd = str(backend))
        try:
            obs["attn"] = json.loads(js.read_text(encoding = "utf-8"))
        except Exception as exc:  # noqa: BLE001
            obs["attn"] = {"error": f"no output: {exc}"[:300]}
        save()

    if "klein" in steps:
        from i8auto_probe import arm_env, fetch

        hf_home = work / "hf"
        obs["klein_fetch"] = []
        got = fetch(KLEIN["repo"], KLEIN["ignore"], hf_home, obs["klein_fetch"])
        save()
        if got["rc"] == 0:
            arms = out.parent / "r17_arms"
            arms.mkdir(parents = True, exist_ok = True)
            cmd = [sys.executable, "-u", str(HERE / "f3win" / "arm.py"), "--root", str(backend), "--kind", "image",
                   "--model", KLEIN["repo"], "--tag", "klein_default", "--out", str(arms), "--load", "{}",
                   "--gen", json.dumps({"width": 1024, "height": 1024}), "--prompts", "1", "--warmup", "1",
                   "--tf", "none", "--prof-step", str(a.prof_step)]
            obs["klein_run"] = run_step(cmd, logs / "klein.log", 5400, env = arm_env(hf_home, {}), cwd = str(backend))
            try:
                rec = json.loads((arms / "klein_default" / "record.json").read_text(encoding = "utf-8"))
                for k in ("proc_load", "proc_end"):
                    rec.pop(k, None)
                obs["klein"] = rec
            except Exception as exc:  # noqa: BLE001
                obs["klein"] = {"error": f"no record: {exc}"[:300]}
            save()
        shutil.rmtree(hf_home / "hub", ignore_errors = True)
    obs["done"] = True
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
