#!/usr/bin/env python3
"""H3 video VAE decoder, real config (studio/backend/tests/fixtures/vae_tile_configs.json, family minimax-h3), seeded
random weights (std 0.02 on every matrix, biases 0), built on the GPU. Observes only.

  1. fp32 reference: stock decode, fp32 weights, no autocast, TF32 off.
  2. Studio recipe: trim_h3_video_vae (decoder Linear/Conv pre-cast to fp16), apply_h3_vae_speedups(speed_mode="max",
     workflow="i2v", consumer_gpu=None -> Studio's own detection), decode under fp16 autocast (the diffusers H3 recipe).
     A forward pre-hook on decoder.proj_in samples torch.backends.cuda.matmul.allow_fp16_accumulation DURING decode.
  3. error vs the fp32 reference, sha256 of the output, decode times (CUDA events, warm-up + reps), and the output is
     saved beside the observation so the second state can diff against the first.

  python h3_vae.py --checkout <tree> --out obs.json --state base|head
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import traceback
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--state", required = True)
    ap.add_argument("--latent", default = "5,30,52", help = "T,H,W of the [1, 24, T, H, W] latent")
    ap.add_argument("--reps", type = int, default = 3)
    args = ap.parse_args()
    backend = args.checkout / "studio" / "backend"
    sys.path.insert(0, str(backend))
    os.chdir(backend)
    obs: dict = {}
    try:
        run(args, backend, obs)
    except BaseException as exc:  # noqa: BLE001
        obs["fatal"] = f"{type(exc).__name__}: {exc}"
        obs["fatal_tb"] = traceback.format_exc()[-3000:]
    args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    return 0


def timed(torch, fn, reps):
    out = fn()
    torch.cuda.synchronize()
    ms = []
    for _ in range(reps):
        e0, e1 = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
        e0.record()
        out = fn()
        e1.record()
        e1.synchronize()
        ms.append(round(e0.elapsed_time(e1), 2))
    return out, {"times_ms": ms, "median_ms": statistics.median(ms)}


def run(args, backend: Path, obs: dict) -> None:
    import torch
    from diffusers import AutoencoderKLMiniMaxH3

    from core.inference import video_minimax_h3_vae as H
    from core.inference.video_minimax_h3 import trim_h3_video_vae

    obs["module_file"] = H.__file__
    obs["hip_skipped_levers"] = sorted(H._HIP_SKIPPED_LEVERS)
    obs["torch"], obs["hip"] = torch.__version__, getattr(torch.version, "hip", None)
    obs["device"] = torch.cuda.get_device_name(0)
    matmul = torch.backends.cuda.matmul
    obs["has_allow_fp16_accumulation"] = hasattr(matmul, "allow_fp16_accumulation")
    try:
        from core.inference.diffusion_transformer_quant import _is_consumer_gpu
        obs["is_consumer_gpu"] = bool(_is_consumer_gpu())
    except Exception as exc:  # noqa: BLE001
        obs["is_consumer_gpu"] = f"error: {exc}"
    obs["on_rocm"] = bool(H._on_rocm())
    obs["cuda_fast_path_available"] = bool(H.cuda_fast_path_available())
    obs["planned_max_i2v_consumer"] = list(H.plan_h3_vae_levers("max", workflow = "i2v", consumer_gpu = True))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg = json.loads((backend / "tests" / "fixtures" / "vae_tile_configs.json").read_text(encoding = "utf-8"))
    cfg = cfg["families"]["minimax-h3"]["config"]
    dev = torch.device("cuda", 0)
    with torch.device(dev):
        vae = AutoencoderKLMiniMaxH3.from_config(cfg)
    vae = vae.to(dev, torch.float32).eval()
    g = torch.Generator(device = dev).manual_seed(1234)
    with torch.no_grad():
        for name, p in vae.named_parameters():
            if p.dim() >= 2:
                p.normal_(0.0, 0.02, generator = g)
            elif name.endswith("bias"):
                p.zero_()
    obs["params_m"] = round(sum(p.numel() for p in vae.parameters()) / 1e6, 1)
    obs["decoder_params_m"] = round(sum(p.numel() for p in vae.decoder.parameters()) / 1e6, 1)
    with torch.no_grad():
        obs["weight_checksum"] = float(sum(p.double().sum() for p in vae.decoder.parameters()))
    t, h, w = (int(v) for v in args.latent.split(","))
    z = torch.randn(1, cfg["latent_channels"], t, h, w, generator = g, device = dev, dtype = torch.float32)
    obs["latent"] = list(z.shape)

    def dec():
        with torch.no_grad():
            return vae.decode(z, return_dict = False)[0]

    obs["flag_before"] = bool(getattr(matmul, "allow_fp16_accumulation", False))
    ref, obs["fp32_ref_time"] = timed(torch, dec, 1)
    ref = ref.float()
    obs["out_shape"] = list(ref.shape)
    obs["ref_finite"] = bool(torch.isfinite(ref).all())
    obs["ref_abs_mean"] = float(ref.abs().mean())

    obs["trim"] = trim_h3_video_vae(vae, workflow = "i2v")
    import logging
    logging.basicConfig(level = logging.INFO)
    # Studio's own detection when it imports; else the Radeon 8060S is consumer by that same name heuristic
    consumer = obs["is_consumer_gpu"] if isinstance(obs["is_consumer_gpu"], bool) else True
    obs["consumer_gpu_passed"] = consumer
    obs["engaged"] = list(H.apply_h3_vae_speedups(vae, speed_mode = "max", workflow = "i2v", consumer_gpu = consumer,
                                                  logger = logging.getLogger("h3probe")))
    obs["fp16_accum_engaged"] = H.LEVER_FP16_ACCUM in obs["engaged"]
    samples: list = []
    hook = vae.decoder.proj_in.register_forward_pre_hook(
        lambda mod, inp: samples.append(bool(getattr(matmul, "allow_fp16_accumulation", False))))

    def dec16():
        with torch.no_grad(), torch.autocast(device_type = "cuda", dtype = torch.float16):
            return vae.decode(z, return_dict = False)[0]

    out, obs["decode_time"] = timed(torch, dec16, args.reps)
    hook.remove()
    obs["flag_during_decode"] = {"n": len(samples), "true": sum(samples)}
    obs["flag_after"] = bool(getattr(matmul, "allow_fp16_accumulation", False))
    try:
        obs["lever_calls"] = H.h3_vae_lever_calls(vae)
    except Exception as exc:  # noqa: BLE001
        obs["lever_calls"] = f"error: {exc}"
    out = out.float()
    obs["out_finite"] = bool(torch.isfinite(out).all())
    d = (out - ref)
    obs["vs_fp32"] = {"max_abs": float(d.abs().max()), "mean_abs": float(d.abs().mean()),
                      "rel_l2": float(d.norm() / ref.norm().clamp_min(1e-30))}
    obs["sha256"] = hashlib.sha256(out.cpu().numpy().tobytes()).hexdigest()
    mine = args.out.with_name(f"h3_decode_{args.state}.pt")
    torch.save(out.cpu(), mine)
    obs["cross"] = {}
    for other in args.out.parent.glob("h3_decode_*.pt"):
        if other == mine:
            continue
        o = torch.load(other)
        if o.shape == out.shape:
            dd = (o - out.cpu())
            obs["cross"][other.stem] = {"max_abs": float(dd.abs().max()), "mean_abs": float(dd.abs().mean()),
                                        "bitwise_equal": bool(torch.equal(o, out.cpu()))}


if __name__ == "__main__":
    sys.exit(main())
