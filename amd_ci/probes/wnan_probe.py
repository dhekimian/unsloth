#!/usr/bin/env python3
"""Probe (Windows gfx1151 Qwen-Image-2.1 NaN latents): fresh-process arms (wnan/arm.py) that each load
Qwen/Qwen-Image-2.1 through Studio at Auto and render the fixed prompt list (the sweep's warm-up prompts and seeds),
one variable per arm (environment, load kwargs, resolution). Every render's outcome is kept (an error does not stop
the arm): ok / NaN, sha256 of the pixels, and with WNAN_TRACE=1 the amax |x| of every denoiser block output,
attention output and the text encoder's embeddings (first non-finite site). Observes only; criteria judge.

  python wnan_probe.py --state head --checkout states/head --out obs_head.json --plan smoke [--trees head|base,head]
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
ARM = HERE / "wnan" / "arm.py"
SECRET = ("TOKEN", "SECRET", "PASSWORD", "WANDB_API_KEY")
REPO = "Qwen/Qwen-Image-2.1"
GEN = {"width": 1024, "height": 1024, "steps": 8}
STUDIO_ENV = {"PAL_DISABLE_SDMA": "1", "AMD_SERIALIZE_COPY": "3"}
# name -> (env overrides, load overrides, gen overrides); "-" value = remove the variable
ARMS = {
    "ctl": ({}, {}, {}),
    "trace": ({"WNAN_TRACE": "1"}, {}, {}),
    "studio_env": (STUDIO_ENV, {}, {}),
    "sdma_only": ({"PAL_DISABLE_SDMA": "1"}, {}, {}),
    "sercopy_only": ({"AMD_SERIALIZE_COPY": "3"}, {}, {}),
    "serkernel": ({"AMD_SERIALIZE_KERNEL": "3"}, {}, {}),
    "ctl512": ({}, {}, {"width": 512, "height": 512}),
    "trace512": ({"WNAN_TRACE": "1"}, {}, {"width": 512, "height": 512}),
    "attn_native": ({"UNSLOTH_DIFFUSION_INT8_ATTENTION_KERNEL": "0"}, {}, {}),
    "gemm_intmm": ({"UNSLOTH_NATIVE_INT8_RDNA_TRITON": "0"}, {}, {}),
    "no_fp16acc": ({"UNSLOTH_DISABLE_FP16_ACCUM": "1"}, {}, {}),
    "te_bf16": ({}, {"text_encoder_quant": "bf16"}, {}),
    "dit_bf16": ({}, {"transformer_quant": "bf16"}, {}),
}
PLANS = {
    "smoke": ["ctl", "trace", "studio_env"],
}


def child_env(hf_home: Path, extra: dict) -> dict:
    env = {k: v for k, v in os.environ.items()
           if not any(s in k.upper() for s in SECRET) and k not in ("CI", "PYTHONPATH")}
    # the sweep's process had neither Windows ROCm default; arms add them explicitly
    for k in ("PAL_DISABLE_SDMA", "AMD_SERIALIZE_COPY", "AMD_SERIALIZE_KERNEL", "WNAN_TRACE"):
        env.pop(k, None)
    env.update({"HF_HOME": str(hf_home), "PYTHONUNBUFFERED": "1", "UNSLOTH_DISABLE_AUTO_UPDATES": "1",
                "HF_HUB_DISABLE_TELEMETRY": "1", "HF_HUB_ETAG_TIMEOUT": "60", "HF_HUB_DOWNLOAD_TIMEOUT": "120",
                "HF_XET_HIGH_PERFORMANCE": "1", "PYTHONIOENCODING": "utf-8"})
    for k, v in extra.items():
        if v == "-":
            env.pop(k, None)
        else:
            env[k] = v
    return env


def run_arm(tree: Path, tag: str, name: str, outdir: Path, hf_home: Path, timeout: int, renders: int) -> dict:
    envx, load, gen = ARMS[name]
    backend = tree / "studio" / "backend"
    load = dict({"model_kind": "pipeline"}, **load)
    gen = dict(GEN, **gen)
    cmd = [sys.executable, "-u", str(ARM), "--root", str(backend), "--kind", "image", "--model", REPO,
           "--tag", tag, "--out", str(outdir), "--load", json.dumps(load), "--gen", json.dumps(gen),
           "--prompts", "0", "--warmup", str(renders), "--tf", "none", "--prof-step", "-1"]
    log = outdir / f"{tag}.log"
    t0 = time.time()
    try:
        with open(log, "w", encoding = "utf-8") as fh:
            rc = subprocess.run(cmd, cwd = backend, stdout = fh, stderr = subprocess.STDOUT,
                                env = child_env(hf_home, envx), timeout = timeout).returncode
    except subprocess.TimeoutExpired:
        rc = "timeout"
    try:
        rec = json.loads((outdir / tag / "record.json").read_text(encoding = "utf-8"))
    except Exception as exc:  # noqa: BLE001
        rec = {"verdict": "error", "error": f"no record: {exc}"[:300]}
    rec.update({"rc": rc, "arm_seconds": round(time.time() - t0, 1), "tree": tree.name, "arm": name,
                "arm_env": envx, "arm_load": load, "arm_gen": gen})
    text = log.read_text(encoding = "utf-8", errors = "replace") if log.is_file() else ""
    rec["log_tail"] = text[-3000:]
    rec["engage_lines"] = [x[:600] for x in text.splitlines()
                           if any(k in x for k in ("diffusion.loaded", "Traceback", "Error", "NaN", "fallback",
                                                   "rdna", "int8", "attention", "fp16"))][:120]
    for k in ("proc_load", "proc_end", "shapes", "i8_log", "flags_load", "flags_end", "status_all"):
        rec.pop(k, None)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--plan", default = "smoke", help = "a PLANS key, or a comma list of arm names")
    ap.add_argument("--trees", default = "head", help = "comma list of base / head: the trees every arm runs on")
    ap.add_argument("--renders", type = int, default = 4)
    ap.add_argument("--arm-timeout", type = int, default = 3600)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    obs: dict = {"state": a.state, "platform": sys.platform, "args": vars(a)}

    def save():
        out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
    try:
        import torch
        obs["env"] = {"torch": torch.__version__, "hip": getattr(torch.version, "hip", None),
                      "arch": getattr(torch.cuda.get_device_properties(0), "gcnArchName", None),
                      "python": sys.version.split()[0]}
    except Exception as exc:  # noqa: BLE001
        obs["env_error"] = repr(exc)[:500]
    head = Path(a.checkout).resolve()
    for nm, p in (("tree_sha", head), ("base_tree_sha", head.parent / "base")):
        try:
            obs[nm] = subprocess.run(["git", "-C", str(p), "rev-parse", "HEAD"], capture_output = True,
                                     text = True, timeout = 60).stdout.strip()
        except Exception as exc:  # noqa: BLE001
            obs[nm] = repr(exc)[:200]
    if a.state != "head":
        obs["skipped"] = "measured from the head step only (base-tree arms run from there, same process tree)"
        save()
        return 0
    work = out.parent / "wnwork"
    work.mkdir(parents = True, exist_ok = True)
    hf_home = Path(os.environ.get("AMD_CI_WORK") or work) / "hf_wnan"
    trees = {"head": head, "base": head.parent / "base"}
    names = PLANS.get(a.plan) or [x for x in a.plan.split(",") if x]
    obs["trees_exist"] = {k: v.is_dir() for k, v in trees.items()}
    obs["arms"] = {}
    save()
    for tname in [t for t in a.trees.split(",") if t]:
        for name in names:
            tag = f"{tname}_{name}"
            obs["arms"][tag] = run_arm(trees[tname], tag, name, work, hf_home, a.arm_timeout, a.renders)
            save()
    shutil.rmtree(hf_home / "xet", ignore_errors = True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
