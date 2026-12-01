#!/usr/bin/env python3
"""r15-neon4#1: one fresh process of the LTX-2.5 VAE decode on gfx1151, Studio's Conv3d router off vs on.

  ltx_c3d_worker.py --backend <tree>/studio/backend --arm stock|triton --vae-dir D --out J
                    [--latent 1,128,16,16,24] [--reps 3] [--save T.pt]

stock   UNSLOTH_DIFFUSION_ROCM_TRITON_CONV3D unset: Studio's shipped default (LTX2 is not in DEFAULT_ON_VAES, so
        install() wraps nothing and every Conv3d stays on MIOpen; asserted via wrapped == 0).
triton  UNSLOTH_DIFFUSION_ROCM_TRITON_CONV3D=1 (the env flip under test). PREBUILD=0 so the first decode compiles the
        variants inline instead of falling back cold; the timed decodes must then route every call.
1 cold decode + 1 warm-up + --reps timed decodes, bf16, fixed-seed latent, MIOpen immediate mode (as Studio sets it).
Records wall, torch.cuda.max_memory_allocated / reserved over the timed decodes, router COUNTS, total Conv3d calls.
JSON to --out only; never reads or passes a token."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import statistics as st
import sys
import time
import traceback

ENV = "UNSLOTH_DIFFUSION_ROCM_TRITON_CONV3D"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required = True)
    ap.add_argument("--arm", required = True, choices = ("stock", "triton"))
    ap.add_argument("--vae-dir", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--latent", default = "1,128,16,16,24")
    ap.add_argument("--reps", type = int, default = 3)
    ap.add_argument("--save")
    a = ap.parse_args()
    for k in [k for k in os.environ if "TOKEN" in k]:
        os.environ.pop(k, None)
    os.environ.pop(ENV, None)
    os.environ.pop("UNSLOTH_DIFFUSION_ROCM_AITER_CONV3D", None)
    if a.arm == "triton":
        os.environ[ENV] = "1"
    os.environ["UNSLOTH_DIFFUSION_ROCM_TRITON_CONV3D_PREBUILD"] = "0"
    sys.path.insert(0, os.path.abspath(a.backend))
    obs: dict = {"arm": a.arm, "backend": os.path.abspath(a.backend), "env_flag": os.environ.get(ENV)}
    t0 = time.time()
    try:
        import torch
        import diffusers
        from core.inference import diffusion_rocm_triton_conv3d as R
        obs.update(torch = torch.__version__, hip = torch.version.hip, diffusers = diffusers.__version__,
                   arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None),
                   router_file = R.__file__, default_on_vaes = list(R.DEFAULT_ON_VAES))
        try:
            import triton
            obs["triton"] = triton.__version__
        except Exception as exc:  # noqa: BLE001
            obs["triton"] = repr(exc)[:100]
        mi = getattr(torch.backends, "miopen", None)
        if mi is not None and hasattr(mi, "immediate") and not os.environ.get("MIOPEN_FIND_MODE"):
            mi.immediate = True
        obs["miopen_immediate"] = bool(getattr(mi, "immediate", False))
        vae = diffusers.AutoencoderKLLTX2Video.from_pretrained(a.vae_dir, subfolder = "vae",
                                                               torch_dtype = torch.bfloat16).to("cuda").eval()
        total = {"n": 0}

        def pre(_m, _args):
            total["n"] += 1
        n_conv = 0
        for m in vae.modules():
            if isinstance(m, torch.nn.Conv3d):
                m.register_forward_pre_hook(pre)
                n_conv += 1
        obs["conv3d_modules"] = n_conv
        logging.basicConfig(level = logging.INFO, stream = sys.stderr)
        obs["wrapped"] = R.install(vae, logging.getLogger("r15_ltx"))
        latent = tuple(int(v) for v in a.latent.split(","))
        obs["latent"] = list(latent)
        g = torch.Generator(device = "cuda").manual_seed(7)
        z = torch.randn(latent, generator = g, device = "cuda", dtype = torch.float32).to(torch.bfloat16)

        def dec():
            R.reset_counts()
            total["n"] = 0
            torch.cuda.synchronize()
            t = time.perf_counter()
            y = vae.decode(z).sample
            torch.cuda.synchronize()
            return y, time.perf_counter() - t
        with torch.no_grad():
            _, obs["cold_s"] = dec()
            obs["counts_cold"] = dict(R.COUNTS, conv3d_calls = total["n"])
            _, obs["warm_s"] = dec()
            torch.cuda.reset_peak_memory_stats()
            ts = []
            for _ in range(a.reps):
                y, s = dec()
                ts.append(s)
        obs["s"], obs["med_s"] = ts, st.median(ts)
        obs["peak_alloc_gib"] = torch.cuda.max_memory_allocated() / 2**30
        obs["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
        obs["counts"] = dict(R.COUNTS, conv3d_calls = total["n"])
        obs["coverage"] = R.COUNTS["routed"] / total["n"] if total["n"] else None
        obs["router_state"] = {str(k): str(v)[:80] for k, v in R._STATE.items() if k != "mod"}
        obs["out_shape"] = list(y.shape)
        obs["out_sha"] = hashlib.sha256(y.float().cpu().numpy().tobytes()).hexdigest()[:16]
        if a.save:
            torch.save(y.float().clamp(-1, 1).cpu(), a.save)
    except Exception as exc:  # noqa: BLE001
        obs["error"] = repr(exc)[:400]
        obs["tb"] = traceback.format_exc()[-2500:]
    obs["seconds"] = round(time.time() - t0, 1)
    with open(a.out, "w", encoding = "utf-8") as fh:
        fh.write(json.dumps(obs, default = str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
