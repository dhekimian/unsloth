#!/usr/bin/env python3
"""H3-Image: share of the q/k RMSNorm + RoPE chain in one eager DiT forward on this GPU, and the Triton forms' bit-exact
check + speed at the real shape (driven by probes/r21try_probe.py, head tree).

DiT = the real MiniMaxAI/MiniMax-H3-Image transformer config at full width (56 heads x 128) with --layers of its 50
blocks, synthetic bf16 weights (seeded, no download). Studio's install_h3_image_speed runs as a resident load does (what
a gfx1151 user runs today). Share = time inside norm_q / norm_k / _apply_rotary_emb (synchronised around each call) over
the uninstrumented forward."""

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

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
for _k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
    os.environ.pop(_k, None)

CONFIG = {
    "num_attention_heads": 56, "attention_head_dim": 128, "hidden_size": 5376, "num_layers": 50,
    "num_refiner_layers": 2, "ffn_dim": 14336, "in_channels": 24, "patch_size": [1, 2, 2], "text_dim": 5120,
    "freq_dim": 256, "time_embed_hidden_dim": 5376, "time_embed_dim": 2688, "rope_freq_dim": 16,
    "rope_theta": 10000.0, "norm_eps": 1e-05, "qk_norm_eps": 1e-05, "final_norm_eps": 1e-05, "num_pdd_heads": 6,
}
TINY = dict(CONFIG, num_attention_heads = 2, attention_head_dim = 128, hidden_size = 256, ffn_dim = 512, text_dim = 64,
            time_embed_hidden_dim = 256, time_embed_dim = 128)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--layers", type = int, default = 4)
    ap.add_argument("--size", type = int, default = 1024)
    ap.add_argument("--text", type = int, default = 256)
    ap.add_argument("--iters", type = int, default = 5)
    ap.add_argument("--tiny", action = "store_true")
    ap.add_argument("--device", default = "cuda")
    a = ap.parse_args()
    obs: dict = {"layers": a.layers, "size": a.size}
    try:
        run(a, obs)
    except Exception:  # noqa: BLE001
        obs["error"] = traceback.format_exc()[-4000:]
    a.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    return 0


def run(a, obs: dict) -> None:
    sys.path.insert(0, str(a.tree / "studio" / "backend"))
    import core.inference  # noqa: F401
    import torch

    from core.inference import diffusion_minimax_h3_image as h3i
    from core.inference import diffusion_minimax_h3_image_speed as S
    from core.inference import video_minimax_h3_attn as A
    from core.inference import video_minimax_h3_qknorm as Q

    dev = torch.device(a.device)
    cfg = dict(TINY if a.tiny else CONFIG)
    cfg["num_layers"] = a.layers
    cls = h3i.transformer_class()
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device(dev):
            model = cls(**cfg).eval()
    finally:
        torch.set_default_dtype(prev)
    g = torch.Generator(device = dev).manual_seed(0)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name and name.endswith("weight"):
                p.fill_(1.0)
            else:
                p.copy_((torch.randn(p.shape, generator = g, device = dev, dtype = torch.float32) * 0.02).to(p.dtype))
    pipe = types.SimpleNamespace(transformer = model)
    obs["main_levers"] = list(S.install_h3_image_speed(pipe, types.SimpleNamespace(placement = "resident"), dev))
    mods = A._h3_attention_modules(model)
    obs["attn_modules"] = len(mods)
    obs["processor"] = sorted({type(m.processor).__name__ for m in mods})
    obs["strided_count"] = A.strided_attention_count(model)

    lh = lw = a.size // 16
    patch = tuple(model.config.patch_size)
    tags = torch.full((a.text,), h3i.H3_IMAGE_TEXT_TAG, dtype = torch.long)
    pos, tags, image_idx, text_idx, _n = h3i.build_packed_layout(tags, [], lh, lw, patch)
    seq = int(image_idx.numel() + text_idx.numel())
    unique, index = h3i.row_timestep_plan(torch.tensor([0.75]), seq, image_idx[:0])[0]
    gi = torch.Generator().manual_seed(1)
    noise = torch.randn((1, int(cfg["in_channels"]), 1, lh, lw), generator = gi)
    text_dim = int(model.context_embedder.in_features)
    inputs = dict(
        hidden_states = h3i.patchify(noise, patch)[None].to(dev, torch.bfloat16),
        encoder_hidden_states = torch.randn(1, a.text, text_dim, generator = gi).to(dev, torch.bfloat16),
        timestep = unique.to(dev), timestep_indices = index.to(dev), token_tags = tags.to(dev),
        position_ids = pos.to(dev), image_indices = image_idx.to(dev), text_indices = text_idx.to(dev),
        pdd_step_index = 0, return_dict = False,
    )
    obs["seq"] = seq

    def sync():
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

    def fwd():
        with torch.no_grad():
            out = model(**inputs)[0]
        sync()
        return out

    fwd()
    fwd()
    times = []
    for _ in range(a.iters):
        t = time.perf_counter()
        fwd()
        times.append(time.perf_counter() - t)
    obs["fwd_times"] = times
    obs["fwd_median_s"] = statistics.median(times)

    # instrumented: time spent in norm_q / norm_k / the rotary helper
    acc = {"norm": 0.0, "rope": 0.0, "calls_norm": 0, "calls_rope": 0}
    shapes: dict = {}
    procmods = {sys.modules[type(m.processor).__module__] for m in mods}
    saved = []
    for pm in procmods:
        orig = getattr(pm, "_apply_rotary_emb", None)
        if callable(orig):
            def timed(x, *rest, _orig = orig):
                sync()
                t = time.perf_counter()
                y = _orig(x, *rest)
                sync()
                acc["rope"] += time.perf_counter() - t
                acc["calls_rope"] += 1
                shapes.setdefault("x", tuple(x.shape))
                shapes.setdefault("cos", tuple(rest[0].shape) if rest else None)
                return y
            pm._apply_rotary_emb = timed
            saved.append((pm, orig))
    handles = []
    t0: dict = {}
    for m in mods:
        for nm in (m.norm_q, m.norm_k):
            def pre(mod, inp):
                sync()
                t0[id(mod)] = time.perf_counter()
            handles.append(nm.register_forward_pre_hook(pre))
            def post(mod, inp, out):
                sync()
                acc["norm"] += time.perf_counter() - t0[id(mod)]
                acc["calls_norm"] += 1
                shapes.setdefault("norm_in", tuple(inp[0].shape))
            handles.append(nm.register_forward_hook(post))
    t = time.perf_counter()
    fwd()
    obs["instrumented_fwd_s"] = time.perf_counter() - t
    for h in handles:
        h.remove()
    for pm, orig in saved:
        pm._apply_rotary_emb = orig
    obs["qk_chain"] = dict(acc)
    obs["shapes"] = {k: list(v) if v else v for k, v in shapes.items()}
    obs["share"] = (acc["norm"] + acc["rope"]) / obs["fwd_median_s"]

    # the Triton forms at the device-check shapes (bit exact vs the eager chain) and at the real shape
    x_shape = shapes.get("x")
    cos_shape = shapes.get("cos")
    if x_shape and cos_shape and len(x_shape) == 4:
        rot = int(cos_shape[-1])
        x = torch.randn(*x_shape, generator = torch.Generator().manual_seed(3)).to(dev, torch.bfloat16)
        obs["triton_ok"] = bool(Q._triton_ok(x))
        if not obs["triton_ok"] and getattr(torch.version, "hip", None):
            # H3 stays off on ROCm (inline PTX mul.rn / add.rn + libdevice *_rn): record what its check does there
            real_rocm = Q.is_rocm_torch
            Q.is_rocm_torch = lambda t = None: False
            try:
                obs["forced_rocm_verdict"] = Q._check(x.device, x.dtype, int(x_shape[-1]), int(cos_shape[-1]))
            except Exception as exc:  # noqa: BLE001
                obs["forced_rocm_verdict"] = repr(exc)[:400]
            finally:
                Q.is_rocm_torch = real_rocm
        if obs["triton_ok"]:
            obs["verdict_eager"] = Q.verdict(x, rot, Q.ROUNDING_EAGER)
            w = torch.ones(x_shape[-1], device = dev, dtype = torch.bfloat16)
            ang = torch.rand(x_shape[1], rot // 2, generator = torch.Generator().manual_seed(4)) * 60
            ang = torch.cat((ang, ang), -1).to(dev)
            real = {}
            for form in ("stock", "fused", "rope"):
                try:
                    real[form] = Q._race_ms(form, x, w, ang.cos(), ang.sin(), 1e-5, reps = 9)
                except Exception as exc:  # noqa: BLE001
                    real[form] = repr(exc)[:200]
            obs["real_shape_ms"] = real


if __name__ == "__main__":
    sys.exit(main())
