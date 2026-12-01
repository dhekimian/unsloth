#!/usr/bin/env python3
"""LTX-2.5 VAE decode through Studio's ROCm Triton conv3d router (prebuild path), one arm per process.

  ltx_pb_worker.py --backend <tree>/studio/backend --arm stock|prebuild|default|fp32cpu --vae-dir D --out J --save T.pt

stock     bf16, UNSLOTH_DIFFUSION_ROCM_TRITON_CONV3D=0 (every Conv3d on MIOpen).
prebuild  bf16, env=1, shipped prebuild path (PREBUILD unset): install(), prebuild(vae), decode at once (cold: MIOpen),
          wait until the prebuild child and timers are quiet, then --repeats warm decodes.
default   as prebuild with the env UNSET (what a gfx1151 user gets when the class is in DEFAULT_ON_VAES).
fp32cpu   fp32 weights + latent on the CPU (reference), router not installed.
Latent: randn seed 7 on cuda, fp32 -> bf16. Records times, per-decode router counts, peak allocated memory, manifest
keys / refused. JSON to --out only; never reads or passes a token."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
import traceback

ENV = "UNSLOTH_DIFFUSION_ROCM_TRITON_CONV3D"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required = True)
    ap.add_argument("--arm", required = True, choices = ("stock", "prebuild", "default", "fp32cpu"))
    ap.add_argument("--vae-dir", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--save", required = True)
    ap.add_argument("--latent", default = "1,128,16,16,24")
    ap.add_argument("--repeats", type = int, default = 3)
    a = ap.parse_args()
    for k in [k for k in os.environ if "TOKEN" in k]:
        os.environ.pop(k, None)
    for k in (ENV, "UNSLOTH_DIFFUSION_ROCM_AITER_CONV3D", "UNSLOTH_DIFFUSION_VAE_PREBUILD",
              "UNSLOTH_DIFFUSION_ROCM_TRITON_CONV3D_PREBUILD", "UNSLOTH_DIFFUSION_ROCM_TRITON_CONV3D_LTX2"):
        os.environ.pop(k, None)
    if a.arm == "stock":
        os.environ[ENV] = "0"
    elif a.arm == "prebuild":
        os.environ[ENV] = "1"
    tc = os.environ.get("TRITON_CACHE_DIR")
    sys.path.insert(0, os.path.abspath(a.backend))
    obs: dict = {"arm": a.arm, "backend": a.backend, "env_flag": os.environ.get(ENV), "triton_cache_dir": tc,
                 "cache_files_at_start": sum(len(f) for _r, _d, f in os.walk(tc)) if tc else None}
    t0 = time.time()
    try:
        import torch
        import diffusers
        from core.inference import diffusion_rocm_triton_conv3d as R
        obs.update(torch = torch.__version__, hip = torch.version.hip, diffusers = diffusers.__version__,
                   arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None),
                   router_file_sha = hashlib.sha256(open(R.__file__, "rb").read()).hexdigest()[:16],
                   default_on_vaes = list(getattr(R, "DEFAULT_ON_VAES", ())))
        mi = getattr(torch.backends, "miopen", None)
        if mi is not None and hasattr(mi, "immediate") and not os.environ.get("MIOPEN_FIND_MODE"):
            mi.immediate = True
        fp32 = a.arm == "fp32cpu"
        dev = "cpu" if fp32 else "cuda"
        dt = torch.float32 if fp32 else torch.bfloat16
        vae = diffusers.AutoencoderKLLTX2Video.from_pretrained(a.vae_dir, subfolder = "vae", torch_dtype = dt)
        vae = vae.to(dev).eval()
        total = {"n": 0}

        def pre(_m, _args):
            total["n"] += 1
        obs["conv3d_modules"] = sum(1 for m in vae.modules() if isinstance(m, torch.nn.Conv3d))
        for m in vae.modules():
            if isinstance(m, torch.nn.Conv3d):
                m.register_forward_pre_hook(pre)
        logging.basicConfig(level = logging.INFO, stream = sys.stderr)
        log = logging.getLogger("rpb_ltx")
        obs["wrapped"] = 0 if dev == "cpu" else R.install(vae, log)
        tq = time.perf_counter()
        if a.arm in ("prebuild", "default"):
            obs["prebuild_enabled"] = R.prebuild_enabled()
            obs["prebuild_queued"] = R.prebuild(vae, log)
            obs["prebuild_call_s"] = time.perf_counter() - tq
        latent = tuple(int(v) for v in a.latent.split(","))
        g = torch.Generator(device = "cuda").manual_seed(7)
        zb = torch.randn(latent, generator = g, device = "cuda", dtype = torch.float32).to(torch.bfloat16)
        obs["latent_sha"] = hashlib.sha256(zb.float().cpu().numpy().tobytes()).hexdigest()[:16]
        z = zb.to(dev).to(dt)

        def dec():
            R.reset_counts()
            total["n"] = 0
            if dev == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            t = time.perf_counter()
            y = vae.decode(z).sample
            if dev == "cuda":
                torch.cuda.synchronize()
            s = time.perf_counter() - t
            peak = torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else None
            y = y.float().cpu()
            return y, {"s": round(s, 4), "peak_gib": peak, "counts": dict(R.COUNTS, conv3d_calls = total["n"]),
                       "sha": hashlib.sha256(y.numpy().tobytes()).hexdigest()[:16]}
        decodes = []
        with torch.no_grad():
            y, d = dec()
            decodes.append(dict(d, phase = "first"))
            first = y
            if a.arm in ("prebuild", "default"):
                quiet, deadline = 0, time.perf_counter() + 1800
                while time.perf_counter() < deadline:
                    busy = bool(R._PB.get("live") or R._PENDING or R._PB.get("timer"))
                    quiet = 0 if busy else quiet + 1
                    if quiet >= 5:
                        break
                    time.sleep(1)
                obs["ready_after_load_s"] = round(time.perf_counter() - tq, 2)
                obs["ready_timed_out"] = quiet < 5
                path = R._manifest_path()
                obs["manifest"] = path
                data = R._read_manifest(path) if path else {}
                obs["manifest_keys"] = len(data.get("keys", []))
                obs["manifest_refused"] = data.get("refused", {})
                obs["attempts_left"] = {k[:80]: v for k, v in R._ATTEMPTS.items() if v}
            if dev == "cuda":
                for _ in range(a.repeats):
                    y, d = dec()
                    decodes.append(dict(d, phase = "warm"))
        obs["decodes"] = decodes
        obs["first_out_sha"] = hashlib.sha256(first.numpy().tobytes()).hexdigest()[:16]
        obs["out_shape"] = list(y.shape)
        obs["nonfinite"] = int((~torch.isfinite(y)).sum())
        obs["out_sha"] = hashlib.sha256(y.numpy().tobytes()).hexdigest()[:16]
        torch.save(y, a.save)
    except Exception as exc:  # noqa: BLE001
        obs["error"] = repr(exc)[:400]
        obs["tb"] = traceback.format_exc()[-2500:]
    obs["seconds"] = round(time.time() - t0, 1)
    with open(a.out, "w", encoding = "utf-8") as fh:
        fh.write(json.dumps(obs, default = str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
