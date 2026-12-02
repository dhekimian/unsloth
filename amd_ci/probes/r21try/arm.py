#!/usr/bin/env python3
"""One timing arm in a fresh process (driven by probes/r21try_probe.py).

LTX-2.5 DiT: the real Studio LTX25_TRANSFORMER_CONFIG at full width with --layers of its 48 blocks, synthetic bf16
weights (seeded, no download, no token). The item's production install runs exactly as a video load calls it:
  rms  diffusion_autoopt.install_patches(STAGE_LOAD, backend="video", speed_mode="default")
  qk   video_ltx25_qk_rope.install_ltx2_fused_qk_rope(pipe)
Then warm + timed eager forwards (one denoise step of one guidance branch at --layers blocks). Writes JSON to --out and
the output latent (float32) to --save."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import traceback
import types
from pathlib import Path

for _k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
    os.environ.pop(_k, None)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required = True, type = Path)
    ap.add_argument("--item", required = True, choices = ("rms", "qk", "none"))
    ap.add_argument("--layers", type = int, default = 6)
    ap.add_argument("--frames", type = int, default = 121)
    ap.add_argument("--height", type = int, default = 512)
    ap.add_argument("--width", type = int, default = 768)
    ap.add_argument("--text", type = int, default = 256)
    ap.add_argument("--warm", type = int, default = 2)
    ap.add_argument("--iters", type = int, default = 5)
    ap.add_argument("--tiny", action = "store_true")
    ap.add_argument("--device", default = "cuda")
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--save", type = Path, default = None)
    a = ap.parse_args()
    obs: dict = {"tree": str(a.tree), "item": a.item, "layers": a.layers, "tiny": a.tiny}
    try:
        run(a, obs)
    except Exception:  # noqa: BLE001
        obs["error"] = traceback.format_exc()[-4000:]
    a.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    return 0


def run(a, obs: dict) -> None:
    backend = a.tree / "studio" / "backend"
    sys.path.insert(0, str(backend))
    import core.inference  # noqa: F401  (Windows ROCm copy-ordering defaults before torch starts HIP)
    import torch

    from core.inference import video_ltx25 as V

    obs["module_file"] = V.__file__
    dev = torch.device(a.device)
    obs["torch"] = torch.__version__
    obs["hip"] = getattr(torch.version, "hip", None)
    if dev.type == "cuda":
        props = torch.cuda.get_device_properties(dev)
        obs["arch"] = str(getattr(props, "gcnArchName", "")).split(":")[0] or f"sm{props.major}{props.minor}"
        obs["device_name"] = props.name
    import diffusers

    obs["diffusers"] = diffusers.__version__
    try:
        import triton

        obs["triton"] = triton.__version__
    except Exception as exc:  # noqa: BLE001
        obs["triton"] = repr(exc)[:200]
    from diffusers import LTX2VideoTransformer3DModel

    cfg = dict(V.LTX25_TRANSFORMER_CONFIG)
    cfg["num_layers"] = a.layers
    if a.tiny:
        cfg.update(num_attention_heads = 4, attention_head_dim = 32, cross_attention_dim = 128,
                   audio_num_attention_heads = 4, audio_attention_head_dim = 16, audio_cross_attention_dim = 64,
                   caption_channels = 96)
    t0 = time.time()
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device(dev):
            model = LTX2VideoTransformer3DModel(**cfg).eval()
    finally:
        torch.set_default_dtype(prev)
    g = torch.Generator(device = dev).manual_seed(0)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name and name.endswith("weight"):
                p.fill_(1.0)
            elif name.endswith("bias"):
                p.zero_()
            else:
                p.copy_((torch.randn(p.shape, generator = g, device = dev, dtype = torch.float32) * 0.02).to(p.dtype))
    obs["build_s"] = round(time.time() - t0, 1)
    obs["params_b"] = sum(p.numel() for p in model.parameters()) / 1e9
    pipe = types.SimpleNamespace(transformer = model)

    from diffusers.models.normalization import RMSNorm

    norms = [m for m in model.modules() if type(m) is RMSNorm]
    obs["rmsnorm_modules"] = len(norms)
    obs["rmsnorm_weightless"] = sum(m.weight is None for m in norms)
    if a.item == "rms":
        from core.inference import diffusion_autoopt as autoopt

        audit = autoopt.new_audit(backend = "video", family = None)
        res = autoopt.install_patches(autoopt.STAGE_LOAD, pipe = pipe, target = None, family = None,
                                      dtype = torch.bfloat16, device = dev, speed_mode = "default",
                                      backend = "video", audit = audit)
        obs["install"] = {k: (v if isinstance(v, (int, bool)) else repr(v)[:80]) for k, v in res.items()}
        obs["audit"] = audit.as_list()
    elif a.item == "qk":
        from core.inference import video_ltx25_qk_rope as Q

        obs["install"] = {"ltx2_fused_qk_rope": Q.install_ltx2_fused_qk_rope(pipe)}
    obs["rms_fast_bound"] = sum(
        getattr(m.__dict__.get("forward"), "__func__", None) is not None
        and m.__dict__["forward"].__func__.__name__ == "_video_rmsnorm_fast" for m in norms
    )

    # inputs: 768x512x121 -> latent 16 x 16 x 24 = 6144 video tokens; ~5 s of audio -> 126 audio latents
    lf, lh, lw = (a.frames - 1) // 8 + 1, a.height // 32, a.width // 32
    audio_frames = max(1, round(a.frames / 24.0 * 25))
    if a.tiny:
        lf, lh, lw, audio_frames = 2, 4, 4, 8
    nv = lf * lh * lw
    gi = torch.Generator().manual_seed(1)
    cin = int(cfg["in_channels"])
    acin = int(cfg["audio_in_channels"])
    cross = int(cfg["cross_attention_dim"])
    across = int(cfg["audio_cross_attention_dim"])
    inputs = dict(
        hidden_states = torch.randn(1, nv, cin, generator = gi).to(dev, torch.bfloat16),
        audio_hidden_states = torch.randn(1, audio_frames, acin, generator = gi).to(dev, torch.bfloat16),
        encoder_hidden_states = torch.randn(1, a.text, cross, generator = gi).to(dev, torch.bfloat16),
        audio_encoder_hidden_states = torch.randn(1, a.text, across, generator = gi).to(dev, torch.bfloat16),
        timestep = torch.full((1, nv), 600.0).to(dev),
        audio_timestep = torch.full((1,), 600.0).to(dev),
        sigma = torch.full((1,), 0.6).to(dev),
        num_frames = lf, height = lh, width = lw, fps = 24.0, audio_num_frames = audio_frames,
        return_dict = False,
    )
    obs["video_tokens"] = nv
    obs["audio_tokens"] = audio_frames

    def fwd():
        with torch.no_grad():
            out = model(**inputs)[0]
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        return out

    out = fwd()
    obs["finite"] = bool(torch.isfinite(out).all())
    if a.save is not None:
        torch.save(out.float().cpu(), a.save)
    for _ in range(max(0, a.warm - 1)):
        fwd()
    times = []
    for _ in range(a.iters):
        t = time.perf_counter()
        fwd()
        times.append(time.perf_counter() - t)
    obs["times"] = times
    obs["median_s"] = statistics.median(times)
    if a.item == "qk":
        from core.inference import video_ltx25_qk_rope as Q

        obs["qk_stats"] = Q.engagement_stats()
        obs["qk_verdicts"] = {str(k): v for k, v in Q._VERDICTS.items()}


if __name__ == "__main__":
    sys.exit(main())
