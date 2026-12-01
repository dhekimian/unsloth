#!/usr/bin/env python3
"""r15-neon4#1 follow-up: LTX-2.5 VAE decode of one fixed latent, saved for comparison against an fp32 reference.

  ltx_fp32ref_worker.py --backend <tree>/studio/backend --arm stock|triton|fp32gpu|fp32cpu --vae-dir D
                        --out J --save T.pt [--latent 1,128,16,16,24]

stock    bf16 on GPU, UNSLOTH_DIFFUSION_ROCM_TRITON_CONV3D unset (shipped: every Conv3d on MIOpen, wrapped == 0).
triton   bf16 on GPU, UNSLOTH_DIFFUSION_ROCM_TRITON_CONV3D=1 (PREBUILD=0: first decode compiles inline).
fp32gpu  fp32 weights + fp32 latent on GPU, router unset (MIOpen fp32).
fp32cpu  fp32 weights + fp32 latent on CPU (oneDNN / ATen fp32), router not installed.
prebuild bf16, env=1 with the shipped prebuild path (PREBUILD unset) on an empty TRITON_CACHE_DIR: install() then
         prebuild() as the video load does, decode at once (expect fallback_cold = MIOpen), wait for the child to finish,
         decode again (expect routed); records time-to-ready and both decodes. Saves the routed decode.
Latent: randn seed 7 on cuda, fp32 -> bf16 (identical bf16 values for every arm; fp32 arms upcast the bf16 latent).
GPU arms: decode twice in-process, save the second; record whether the two are bit-equal (in-process determinism).
Saves the unclamped fp32 output. JSON to --out only; never reads or passes a token."""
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
    ap.add_argument("--arm", required = True, choices = ("stock", "triton", "fp32gpu", "fp32cpu", "prebuild"))
    ap.add_argument("--vae-dir", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--save", required = True)
    ap.add_argument("--latent", default = "1,128,16,16,24")
    a = ap.parse_args()
    for k in [k for k in os.environ if "TOKEN" in k]:
        os.environ.pop(k, None)
    os.environ.pop(ENV, None)
    os.environ.pop("UNSLOTH_DIFFUSION_ROCM_AITER_CONV3D", None)
    if a.arm in ("triton", "prebuild"):
        os.environ[ENV] = "1"
    os.environ.pop("UNSLOTH_DIFFUSION_VAE_PREBUILD", None)
    if a.arm == "prebuild":
        os.environ.pop("UNSLOTH_DIFFUSION_ROCM_TRITON_CONV3D_PREBUILD", None)
    else:
        os.environ["UNSLOTH_DIFFUSION_ROCM_TRITON_CONV3D_PREBUILD"] = "0"
    obs_tc = os.environ.get("TRITON_CACHE_DIR")
    sys.path.insert(0, os.path.abspath(a.backend))
    obs: dict = {"arm": a.arm, "env_flag": os.environ.get(ENV), "triton_cache_dir": obs_tc,
                 "cache_files_at_start": sum(len(f) for _r, _d, f in os.walk(obs_tc)) if obs_tc else None}
    t0 = time.time()
    try:
        import torch
        import diffusers
        from core.inference import diffusion_rocm_triton_conv3d as R
        obs.update(torch = torch.__version__, hip = torch.version.hip, diffusers = diffusers.__version__,
                   arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None),
                   threads = torch.get_num_threads(),
                   allow_tf32_matmul = torch.backends.cuda.matmul.allow_tf32,
                   allow_tf32_cudnn = torch.backends.cudnn.allow_tf32,
                   hipblaslt_allow_tf32 = os.environ.get("HIPBLASLT_ALLOW_TF32"))
        mi = getattr(torch.backends, "miopen", None)
        if mi is not None and hasattr(mi, "immediate") and not os.environ.get("MIOPEN_FIND_MODE"):
            mi.immediate = True
        obs["miopen_immediate"] = bool(getattr(mi, "immediate", False))
        fp32 = a.arm.startswith("fp32")
        dev = "cpu" if a.arm == "fp32cpu" else "cuda"
        dt = torch.float32 if fp32 else torch.bfloat16
        vae = diffusers.AutoencoderKLLTX2Video.from_pretrained(a.vae_dir, subfolder = "vae", torch_dtype = dt)
        vae = vae.to(dev).eval()
        obs["param_dtype"] = str(next(vae.parameters()).dtype)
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
        obs["wrapped"] = 0 if dev == "cpu" else R.install(vae, logging.getLogger("r15_ltx"))
        if a.arm == "prebuild":
            obs["prebuild_enabled"] = R.prebuild_enabled()
            tq = time.perf_counter()
            obs["prebuild_queued"] = R.prebuild(vae, logging.getLogger("r15_ltx"))
            obs["prebuild_call_s"] = time.perf_counter() - tq
        latent = tuple(int(v) for v in a.latent.split(","))
        obs["latent"] = list(latent)
        g = torch.Generator(device = "cuda").manual_seed(7)
        zb = torch.randn(latent, generator = g, device = "cuda", dtype = torch.float32).to(torch.bfloat16)
        obs["latent_sha"] = hashlib.sha256(zb.float().cpu().numpy().tobytes()).hexdigest()[:16]
        z = zb.to(dev).to(dt)

        def dec():
            R.reset_counts()
            total["n"] = 0
            if dev == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter()
            y = vae.decode(z).sample
            if dev == "cuda":
                torch.cuda.synchronize()
            return y.float().cpu(), time.perf_counter() - t
        with torch.no_grad():
            y1, obs["decode1_s"] = dec()
            obs["counts1"] = dict(R.COUNTS, conv3d_calls = total["n"])
            if a.arm == "prebuild":
                y_cold = y1
                quiet, deadline = 0, time.perf_counter() + 1800
                while time.perf_counter() < deadline:
                    busy = bool(R._PB.get("live") or R._PENDING or R._PB.get("timer"))
                    quiet = 0 if busy else quiet + 1
                    if quiet >= 5:
                        break
                    time.sleep(1)
                obs["ready_after_load_s"] = time.perf_counter() - tq
                obs["ready_timed_out"] = quiet < 5
                obs["manifest"] = R._manifest_path()
                y1, obs["decode_warm1_s"] = dec()
                obs["counts_warm1"] = dict(R.COUNTS, conv3d_calls = total["n"])
            if dev == "cuda":
                y, obs["decode2_s"] = dec()
                obs["counts2"] = dict(R.COUNTS, conv3d_calls = total["n"])
                obs["inproc_bit_equal"] = bool(torch.equal(y1, y))
                obs["inproc_max_abs"] = float((y1 - y).abs().max())
            else:
                y = y1
        if a.arm == "prebuild":
            obs["cold_out_sha"] = hashlib.sha256(y_cold.numpy().tobytes()).hexdigest()[:16]
        obs["out_shape"] = list(y.shape)
        obs["out_dtype_native"] = str(dt)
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
